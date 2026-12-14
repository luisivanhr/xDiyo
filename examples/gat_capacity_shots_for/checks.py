"""Check active-input equivalence before freezing the 108-record matrix."""
from pathlib import Path
from dataclasses import asdict
import gc,json,os,shutil,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
from . import core,metrics
from .features import make_context
from gat_phase_form_rank.population import assert_regular
from gat_suite.fitting import setup
from compare_gat_goals import digest_state
from xdiyo_analytics.graphs import TemporalGraphSerializer
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor
from xdiyo_analytics.graphs.network import TemporalNetwork
from xdiyo_analytics.graphs.streaming import GroupPlan,prepare_group

def load_pre(run,job):
    return GraphPreprocessor.from_state(core.job_config(run,job),json.loads(core.preprocessing_path(run,job).read_text())['state'])

def checks(run):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text());setup(p)
    stores={shot:core.store_for(run,next(j for j in p['matrix'] if j['shot_condition']==shot and not j['reused'])) for shot in core.SHOTS_ROUTES}
    common=stores['S0'];receipts=[];parity=[];reuse=[];started=time.perf_counter()
    assert_regular(common.history);assert_regular(common.schedule)
    for shot,store in stores.items():
        pd.testing.assert_frame_equal(store.history[list(common.history)],common.history)
        pd.testing.assert_frame_equal(store.schedule,common.schedule)
    for fold in core.FOLDS:
        pop=core.populations(run,fold)
        for phase,frame in pop.items():
            pd.testing.assert_frame_equal(frame,core.populations(core.PARENT,fold)[phase]);assert_regular(frame)
            issue=common.issue_times(frame,core.config());common.assert_targets_unobserved(frame,issue,core.config())
            saved=common.phase_context.frame.set_index(list(core.MATCH_KEYS)).loc[core.keys(frame)]
            np.testing.assert_array_equal(pd.DatetimeIndex(saved.cutoff_at),pd.DatetimeIndex([core.config().history_cutoff(t) for t in issue]))
            receipts.append(dict(fold=fold,split=phase,count=len(frame),identity=core.frame_hash(frame),labels_orientation_cutoffs_exact=True,playoffs=0))
        for recipe in core.RECIPES:
            for width in core.WIDTHS:
                jobs={shot:next(j for j in p['matrix'] if j['fold']==fold and j['seed']==17 and j['recipe']==recipe and j['embedding_dim']==width and j['shot_condition']==shot) for shot in core.SHOTS_ROUTES}
                prep={s:load_pre(run,j) for s,j in jobs.items()};cfg={s:core.job_config(run,j) for s,j in jobs.items()}
                plans={s:GroupPlan(stores[s],cfg[s],make_context(run,j,pop['fit'],stores[s],cfg[s]),stores[s].issue_times(pop['fit'],cfg[s])) for s,j in jobs.items()}
                models={}
                for shot,j in jobs.items():
                    pre=prep[shot];model=TemporalNetwork(cfg[shot],len(pre.leagues),pre.edge_dim,pre.fixture_dim).to('cuda:0')
                    model.load_state_dict(torch.load(core.initial_path(run,j),map_location='cuda:0',weights_only=True));model.eval();models[shot]=model
                positions=sorted({0,len(plans['S0'])//2,len(plans['S0'])-1})
                for position in positions:
                    groups={s:prepare_group(plan.raw(position),prep[s],'cuda:0',stores[s]) for s,plan in plans.items()}
                    baseline=groups['S0']
                    with torch.no_grad():expected=models['S0'](*baseline[1:],return_goals=True)
                    for shot in ('E_FOR','D_FOR10'):
                        group=groups[shot]
                        for i,name in enumerate(prep['S0'].edge_encoded_columns):torch.testing.assert_close(baseline[1]['x'][:,i],group[1]['x'][:,prep[shot].edge_encoded_columns.index(name)],rtol=0,atol=0)
                        for i,name in enumerate(prep['S0'].fixture_encoded_columns):torch.testing.assert_close(baseline[-1][:,i],group[-1][:,prep[shot].fixture_encoded_columns.index(name)],rtol=0,atol=0)
                        for name in ('sender','receiver','gate','log_weight'):torch.testing.assert_close(baseline[1][name],group[1][name],rtol=0,atol=0)
                        with torch.no_grad():actual=models[shot](*group[1:],return_goals=True)
                        for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
                        parity.append(dict(fold=fold,recipe=recipe,width=width,shot=shot,group=position,
                            max_probability_difference=float((expected[0].softmax(1)-actual[0].softmax(1)).abs().max()),
                            max_goal_rate_difference=float((expected[1]-actual[1]).abs().max()),common_tensors_exact=True))
                del groups,models,plans;gc.collect();torch.cuda.empty_cache()
                print(json.dumps(dict(stage='real_initial_parity',fold=fold,recipe=recipe,width=width)),flush=True)
    # A changed inactive rank lookup must not invalidate compatible N32 models.
    protected=json.loads((core.PARENT/'FREEZE.json').read_text())
    active=('graphs/network.py','graphs/adapter.py','graphs/goals.py','graphs/temporal.py','graphs/observed_gap.py','graphs/streaming.py','graphs/store.py','graphs/execution.py','training/resume_loop.py','training/native_resume.py')
    unchanged={}
    for name in active:
        relative='src/xdiyo_analytics/'+name
        unchanged[relative]=core.digest(core.ROOT/relative)==protected['sources'][relative]
    if not all(unchanged.values()):raise ValueError(f'Active training-source differences need review: {unchanged}')
    for job in [j for j in p['matrix'] if j['reused']]:
        origin=core.artifact_folder(run,job);store=core.store_for(run,job)
        adapter=TemporalGraphSerializer(store,device='cuda:0').load(origin/'model');backend=adapter.backend_
        cfg=core.job_config(run,job);assert asdict(cfg)==asdict(backend.config)
        pre=load_pre(run,job)
        for name in ('edge_scale','fixture_scale'):assert getattr(pre,name).state()==getattr(backend.preprocessor,name).state()
        assert pre.leagues==backend.preprocessor.leagues
        initial=torch.load(core.initial_path(run,job),map_location='cpu',weights_only=True)
        old_initial=torch.load(core.PARENT/'shared/initialization'/job['fold']/f'seed_{job["seed"]}'/'time_features/N.pt',map_location='cpu',weights_only=True)
        assert digest_state(initial)==digest_state(old_initial)
        frame=core.populations(run,job['fold'])['inner']
        plans=[GroupPlan(s,cfg,make_context(run,job,frame,s,cfg),s.issue_times(frame,cfg)) for s in (store,common)]
        max_diff=0.
        for position in (0,len(plans[0])-1):
            a=prepare_group(plans[0].raw(position),backend.preprocessor,'cuda:0',store)
            b=prepare_group(plans[1].raw(position),pre,'cuda:0',common)
            for key in a[1]:torch.testing.assert_close(a[1][key],b[1][key],rtol=0,atol=0)
            torch.testing.assert_close(a[-1],b[-1],rtol=0,atol=0)
            with torch.no_grad():old=backend.model(*a[1:]).softmax(1);new=backend.model(*b[1:]).softmax(1)
            torch.testing.assert_close(old,new,rtol=1e-6,atol=1e-7);max_diff=max(max_diff,float((old-new).abs().max()))
            saved=pd.read_parquet(origin/'inner_raw.parquet').iloc[a[0]][metrics.P_COLUMNS].to_numpy()
            np.testing.assert_allclose(new.cpu().numpy(),saved,rtol=1e-6,atol=1e-7)
        record=dict(job=job,source=str(origin),source_fit_sha256=core.digest(origin/'fit.json'),
            source_weights_sha256=core.digest(origin/'model/weights.pt'),original_store_version=store.version,
            immutable_original_store_used=True,active_inputs_targets_scalers_initialization_equal=True,
            active_training_sources_unchanged=unchanged,max_selected_prediction_difference=max_diff,
            state_metadata='New schemas only label existing N coordinates; legacy serializer preserves original state/version')
        destination=run/job['path'];destination.mkdir(parents=True,exist_ok=True);core.write_json(destination/'REUSED.json',record);reuse.append(record)
        del adapter,backend,plans;gc.collect();torch.cuda.empty_cache()
    core.write_json(run/'00_preparation/reuse.json',reuse)
    core.write_json(run/'00_preparation/correctness.json',dict(status='passed',populations=receipts,real_initialization=parity,
        reused=len(reuse),seconds=time.perf_counter()-started,outer_predictions=False,cuda_allocated_peak=torch.cuda.max_memory_allocated(),cuda_reserved_peak=torch.cuda.max_memory_reserved()))

def freeze(run):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text())
    if (run/'FREEZE.json').exists():raise ValueError('Already frozen.')
    check=json.loads((run/'00_preparation/correctness.json').read_text());assert check['status']=='passed' and check['reused']==6
    log=run/'00_preparation/focused_tests_passed.log'
    for name in ('focused_tests_passed.log','new_report_tests.log','cutoff_final_test.log'):
        content=(run/'00_preparation'/name).read_text()
        if 'passed' not in content or any(x in content for x in ('FAILED','ERROR',' failed')):raise ValueError(f'Focused tests not passed: {name}')
    files=list((core.ROOT/'src/xdiyo_analytics').rglob('*.py'))+list((core.ROOT/'src/xdiyo_analytics/features/data').glob('*.csv'))
    for package in ('gat_capacity_shots_for','gat_phase_form_rank','gat_all_league','gat_cross_league','gat_suite','gat_rest_propagation'):
        files+=list((core.ROOT/'examples'/package).glob('*.py'))
    for name in ('compare_gat_temporal','compare_gat_goals','temporal_team_gat','run_gat_capacity_shots_for'):
        files.append(core.ROOT/f'examples/{name}.py')
    for name in ('test_capacity_shots','test_capacity_reporting','test_standings_available_publication','test_graph_phase_context','test_graph_goal_auxiliary','test_native_training_resume'):
        files.append(core.ROOT/f'tests/analytics/{name}.py')
    sources={f.relative_to(core.ROOT).as_posix():core.digest(f) for f in files}
    for f in files:
        target=run/'shared/source_frozen'/f.relative_to(core.ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,target)
    inputs={f.relative_to(run).as_posix():core.digest(f) for directory in ('data','populations','features','preprocessing','initialization','bootstrap','regular_native_sources') for f in (run/'shared'/directory).rglob('*') if f.is_file()}
    inputs['HANDOFF.md']=core.digest(run/'HANDOFF.md')
    for name in ('correctness.json','reuse.json','rank_correction.json','rank_correction_examples.json','shot_sources.json','focused_tests_passed.log','new_report_tests.log','cutoff_final_test.log'):
        inputs['00_preparation/'+name]=core.digest(run/'00_preparation'/name)
    reused={}
    for directory in ('data','features','baselines'):
        for f in (core.PARENT/'shared'/directory).rglob('*'):
            if f.is_file():reused[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for job in p['matrix']:
        if job['reused']:
            for f in core.artifact_folder(run,job).rglob('*'):
                if f.is_file() and 'attempt_' not in f.as_posix() and f.suffix not in ('.log',):reused[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for name in ('PROTOCOL.json','COMPLETE.json','FREEZE.json'):reused[(core.PARENT/name).relative_to(core.ROOT).as_posix()]=core.digest(core.PARENT/name)
    core.write_json(run/'FREEZE.json',dict(protocol_sha256=core.digest(run/'PROTOCOL.json'),sources=sources,inputs=inputs,reused=reused,frozen_at=pd.Timestamp.now(tz='UTC').isoformat()))
    report_sources={k:v for k,v in sources.items() if k.startswith('examples/gat_capacity_shots_for/')}
    core.write_json(run/'REPORTING_FREEZE.json',dict(protocol_sha256=core.digest(run/'PROTOCOL.json'),sources=report_sources,
        tests_passed=True,test_log=log.relative_to(run).as_posix(),test_log_sha256=core.digest(log)))
    core.write_json(run/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),deterministic=True,branch=subprocess.check_output(['git','branch','--show-current'],cwd=core.ROOT,text=True).strip()))
    ledger=pd.read_csv(run/'RUN_MANIFEST.csv');ledger.loc[ledger.reused,'status']='reused';ledger.to_csv(run/'RUN_MANIFEST.csv',index=False)
    core.status(run,stage='frozen',completed=6,new_completed=0,reused=6,worker=None)
