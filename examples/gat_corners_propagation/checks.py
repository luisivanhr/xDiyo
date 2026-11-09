"""Real input parity, 18 reference reloads, and frozen pre-fit evidence."""
from pathlib import Path
from dataclasses import asdict
import gc,json,shutil,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
from . import core,metrics
from .execution import validate_saved
from .features import make_context,reciprocal_check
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
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text());setup(p);started=time.perf_counter()
    stores={c:core.store_for(run,next(j for j in p['matrix'] if j['condition']==c)) for c in core.CONDITIONS}
    common=stores['REF'];receipts=[];parity=[];reuse=[]
    assert stores['PRIOR'].version==common.version
    for store in stores.values():
        assert_regular(store.history);assert_regular(store.schedule)
        pd.testing.assert_frame_equal(store.history[list(common.history)],common.history)
        pd.testing.assert_frame_equal(store.schedule,common.schedule)
    reciprocal_check(stores['COR_FA'].history)
    for fold in core.FOLDS:
        pop=core.populations(run,fold)
        for phase,frame in pop.items():
            pd.testing.assert_frame_equal(frame,core.populations(core.PARENT,fold)[phase]);assert_regular(frame)
            cfg=core.config();issue=common.issue_times(frame,cfg);common.assert_targets_unobserved(frame,issue,cfg)
            saved=common.phase_context.frame.set_index(list(core.MATCH_KEYS)).loc[core.keys(frame)]
            np.testing.assert_array_equal(pd.DatetimeIndex(saved.cutoff_at),pd.DatetimeIndex([cfg.history_cutoff(t) for t in issue]))
            receipts.append(dict(fold=fold,split=phase,count=len(frame),identity=core.frame_hash(frame),labels_orientation_cutoffs_exact=True,playoffs=0))
        for recipe in core.RECIPES:
            jobs={c:next(j for j in p['matrix'] if j['fold']==fold and j['seed']==17 and j['recipe']==recipe and j['condition']==c) for c in core.CONDITIONS}
            prep={c:load_pre(run,j) for c,j in jobs.items()};cfg={c:core.job_config(run,j) for c,j in jobs.items()}
            plans={c:GroupPlan(stores[c],cfg[c],make_context(run,j,pop['fit'],stores[c],cfg[c]),stores[c].issue_times(pop['fit'],cfg[c])) for c,j in jobs.items()}
            models={}
            for condition,j in jobs.items():
                pre=prep[condition];model=TemporalNetwork(cfg[condition],len(pre.leagues),pre.edge_dim,pre.fixture_dim).to('cuda:0')
                model.load_state_dict(torch.load(core.initial_path(run,j),map_location='cuda:0',weights_only=True));model.eval();models[condition]=model
            for name,value in models['REF'].state_dict().items():torch.testing.assert_close(value,models['PRIOR'].state_dict()[name],rtol=0,atol=0)
            for position in sorted({0,len(plans['REF'])//2,len(plans['REF'])-1}):
                groups={c:prepare_group(plan.raw(position),prep[c],'cuda:0',stores[c]) for c,plan in plans.items()}
                baseline=groups['REF']
                with torch.no_grad():expected=models['REF'](*baseline[1:],return_goals=True)
                for c in ('COR_FA','PRIOR'):
                    group=groups[c];np.testing.assert_array_equal(baseline[0],group[0])
                    for i,name in enumerate(prep['REF'].edge_encoded_columns):torch.testing.assert_close(baseline[1]['x'][:,i],group[1]['x'][:,prep[c].edge_encoded_columns.index(name)],rtol=0,atol=0)
                    for name in baseline[1]:
                        if name!='x':torch.testing.assert_close(baseline[1][name],group[1][name],rtol=0,atol=0)
                    for a,b in zip(baseline[2:],group[2:]):torch.testing.assert_close(a,b,rtol=0,atol=0)
                    if c=='COR_FA':
                        with torch.no_grad():actual=models[c](*group[1:],return_goals=True)
                        for a,b in zip(expected,actual):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
                        parity.append(dict(fold=fold,recipe=recipe,condition=c,group=position,
                            max_logit_difference=float((expected[0]-actual[0]).abs().max()),max_goal_rate_difference=float((expected[1]-actual[1]).abs().max()),common_tensors_exact=True))
                    else:parity.append(dict(fold=fold,recipe=recipe,condition=c,group=position,common_tensors_exact=True,full_output_parity_required=False))
            del groups,models,plans;gc.collect();torch.cuda.empty_cache()
            print(json.dumps(dict(stage='real_input_parity',fold=fold,recipe=recipe)),flush=True)
    frozen=json.loads((core.PARENT/'FREEZE.json').read_text())
    unchanged={name:core.digest(core.ROOT/name)==sha for name,sha in frozen['sources'].items()}
    if not all(unchanged.values()):raise ValueError(f'Parent frozen source changed: {[k for k,v in unchanged.items() if not v]}')
    for job in [j for j in p['matrix'] if j['reused']]:
        origin=core.artifact_folder(run,job);store=stores['REF'];cfg=core.job_config(run,job)
        adapter=TemporalGraphSerializer(store,device='cuda:0').load(origin/'model');backend=adapter.backend_
        assert asdict(cfg)==asdict(backend.config);pre=load_pre(run,job)
        assert pre.state()==backend.preprocessor.state()
        initial=torch.load(core.initial_path(run,job),map_location='cpu',weights_only=True)
        old=torch.load(core.parent_initial(job),map_location='cpu',weights_only=True)
        assert digest_state(initial)==digest_state(old)==core.read_fit(run,job)['initial_digest']
        for phase,frame in core.populations(run,job['fold']).items():
            source=origin/('outer_predictions.parquet' if phase=='outer' else f'{phase}_raw.parquet')
            validate_saved(pd.read_parquet(source),frame,job)
        frame=core.populations(run,job['fold'])['inner']
        plan=GroupPlan(store,cfg,make_context(run,job,frame,store,cfg),store.issue_times(frame,cfg));saved=pd.read_parquet(origin/'inner_raw.parquet')
        max_diff=0.;goal_diff=0.
        for position in (0,len(plan)-1):
            group=prepare_group(plan.raw(position),pre,'cuda:0',store)
            with torch.no_grad():logits,rates=backend.model(*group[1:],return_goals=True)
            actual=logits.softmax(1).cpu().numpy();expected=saved.iloc[group[0]][metrics.P_COLUMNS].to_numpy()
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7);max_diff=max(max_diff,float(np.abs(actual-expected).max()))
            if job['family']=='time_C':
                expected=saved.iloc[group[0]][['lambda_home','lambda_away']].to_numpy();actual=rates.cpu().numpy()
                np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7);goal_diff=max(goal_diff,float(np.abs(actual-expected).max()))
        record=dict(job=job,source=str(origin),source_fit_sha256=core.digest(origin/'fit.json'),source_weights_sha256=core.digest(origin/'model/weights.pt'),
            original_store_version=store.version,immutable_original_store_used=True,active_inputs_targets_scalers_initialization_equal=True,
            all_parent_frozen_sources_unchanged=True,max_selected_prediction_difference=max_diff,
            c_goal_rates_preserved=job['family']=='time_C',max_selected_goal_rate_difference=goal_diff)
        core.write_json(run/job['path']/'REUSED.json',record);reuse.append(record)
        del adapter,backend,plan;gc.collect();torch.cuda.empty_cache()
        print(json.dumps(dict(stage='reference_verified',job=job['job_id'])),flush=True)
    core.write_json(run/'00_preparation/reuse.json',reuse)
    core.write_json(run/'00_preparation/correctness.json',dict(status='passed',populations=receipts,real_initialization=parity,
        reused=len(reuse),seconds=time.perf_counter()-started,new_outer_predictions=False,
        cuda_allocated_peak=torch.cuda.max_memory_allocated(),cuda_reserved_peak=torch.cuda.max_memory_reserved()))

def freeze(run):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text())
    if (run/'FREEZE.json').exists():raise ValueError('Already frozen')
    check=json.loads((run/'00_preparation/correctness.json').read_text());assert check['status']=='passed' and check['reused']==18
    log=run/'00_preparation/focused_tests_passed.log'
    for name in ('focused_tests_passed.log','corner_cutoff_tests.log'):
        text=(run/'00_preparation'/name).read_text()
        if 'passed' not in text or any(x in text for x in ('FAILED','ERROR',' failed')):raise ValueError(f'Focused tests not passed: {name}')
    for name in ('browser_checks.json','visual_review.json'):
        assert json.loads((run/'shared/checks/visual_qa'/name).read_text())['status']=='passed'
    inherited=json.loads((core.PARENT/'FREEZE.json').read_text())
    sources=dict(inherited['sources'])
    files=list((core.ROOT/'examples/gat_corners_propagation').glob('*.py'))+[core.ROOT/'examples/run_gat_corners_propagation.py',core.ROOT/'tests/analytics/test_corners_propagation.py',core.ROOT/'tests/analytics/test_corners_reporting.py',core.ROOT/'tests/analytics/test_graph_sender_context.py']
    for f in files:sources[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for relative,sha in sources.items():
        f=core.ROOT/relative;assert core.digest(f)==sha
        dest=run/'shared/source_frozen'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
    inputs={f.relative_to(run).as_posix():core.digest(f) for directory in ('data','populations','features','preprocessing','initialization','bootstrap') for f in (run/'shared'/directory).rglob('*') if f.is_file()}
    for f in (run/'00_preparation').glob('*'):
        if f.is_file() and f.name not in ('sources.log','checks.log'):inputs[f.relative_to(run).as_posix()]=core.digest(f)
    inputs['HANDOFF.md']=core.digest(run/'HANDOFF.md');reused={}
    for name in ('browser_checks.json','visual_review.json'):
        path='shared/checks/visual_qa/'+name;inputs[path]=core.digest(run/path)
    for directory in ('data','features','preprocessing','initialization'):
        for f in (core.PARENT/'shared'/directory).rglob('*'):
            if f.is_file():reused[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for job in p['matrix']:
        if job['reused']:
            for f in core.artifact_folder(run,job).rglob('*'):
                if f.is_file() and 'attempt_' not in f.as_posix() and f.suffix!='.log':reused[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for f in (core.BASELINE_PARENT/'shared/baselines').rglob('*'):
        if f.is_file() and f.suffix=='.parquet':reused[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for name in ('PROTOCOL.json','COMPLETE.json','FREEZE.json'):reused[(core.PARENT/name).relative_to(core.ROOT).as_posix()]=core.digest(core.PARENT/name)
    core.write_json(run/'FREEZE.json',dict(protocol_sha256=core.digest(run/'PROTOCOL.json'),sources=sources,inputs=inputs,reused=reused,frozen_at=pd.Timestamp.now(tz='UTC').isoformat()))
    core.write_json(run/'REPORTING_FREEZE.json',dict(protocol_sha256=core.digest(run/'PROTOCOL.json'),sources={k:v for k,v in sources.items() if k.startswith('examples/gat_corners_propagation/')},
        tests_passed=True,test_log=log.relative_to(run).as_posix(),test_log_sha256=core.digest(log)))
    core.write_json(run/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),deterministic=True,branch=subprocess.check_output(['git','branch','--show-current'],cwd=core.ROOT,text=True).strip()))
    ledger=pd.read_csv(run/'RUN_MANIFEST.csv');ledger.loc[ledger.reused,'status']='reused';ledger.to_csv(run/'RUN_MANIFEST.csv',index=False)
    core.status(run,stage='frozen',completed=18,new_completed=0,reused=18,worker=None)
