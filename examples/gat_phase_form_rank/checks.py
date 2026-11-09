"""Focused real-input checks, disposable CUDA profile, and fitting source freeze."""
from pathlib import Path
from dataclasses import replace
import gc,json,os,sys,subprocess,shutil
import numpy as np
import pandas as pd
import torch
from . import core,metrics
from .backend import AllLeagueBackend,context_for
from .population import assert_regular,regular_mask
from .preparation import variants
from .initialization import mapped_initial
from gat_suite.fitting import setup
from compare_gat_temporal import MemoryProbe,timed
from temporal_team_gat import make_context
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor
from xdiyo_analytics.graphs.network import TemporalNetwork
from xdiyo_analytics.graphs.streaming import GroupPlan,prepare_group
from xdiyo_analytics.graphs.phase_context import KEYS,WINDOWS
from xdiyo_analytics.features import DerivedStandings
from xdiyo_analytics.ratings import build_standings


def checks(run):
    run=Path(run);p,store=core.load(run);setup(p)
    assert_regular(store.history);assert_regular(store.schedule)
    oldp,oldstore=core.accepted.load(core.PARENT)
    for name,before,after in [('history',oldstore.history,store.history),('schedule',oldstore.schedule,store.schedule)]:
        expected=before.loc[regular_mask(before)].reset_index(drop=True)
        pd.testing.assert_frame_equal(after,expected)
    lookup=store.phase_context
    if set(core.keys(lookup.frame))!=set(core.keys(store.schedule)):
        raise ValueError('Context must cover exactly the retained graph schedule.')
    receipts=[];tensor_checks=[]
    for fold in core.FOLDS:
        state=json.loads((run/'shared/preprocessing'/f'{fold}.json').read_text())['state']
        previous=json.loads((core.PARENT/'shared/preprocessing'/f'{fold}.json').read_text())['state']
        if state!=previous: raise ValueError('Accepted common preprocessing changed.')
        for phase,frame in core.populations(run,fold).items():
            before=core.populations(core.PARENT,fold)[phase]
            expected=before.loc[core.keys(before).isin(core.keys(store.schedule))].reset_index(drop=True)
            pd.testing.assert_frame_equal(frame,expected)
            cfg=core.config(); issue=store.issue_times(frame,cfg)
            np.testing.assert_array_equal(issue,oldstore.issue_times(frame,cfg))
            store.assert_targets_unobserved(frame,issue,cfg)
            cut=pd.to_datetime([cfg.history_cutoff(t) for t in issue],utc=True)
            context_rows=lookup.frame.set_index(list(KEYS)).loc[core.keys(frame)]
            np.testing.assert_array_equal(cut,context_rows.cutoff_at)
            if set(frame.competition_id)!=set(p['competitions']): raise ValueError('Missing league.')
            receipts.append(dict(fold=fold,phase=phase,fixtures=len(frame),unchanged_labels_orientation_cutoffs=True,playoffs=0))
        # Real fixture/edge tensors, including all possible sealed combined windows.
        frame=core.populations(run,fold)['inner']
        base_plan=GroupPlan(store,core.config(),make_context(frame),store.issue_times(frame,core.config()))
        for position in (0,len(base_plan)//2,len(base_plan)-1):
            for mode in ('time_features','snapshot'):
                family='time_B' if mode=='time_features' else 'snapshot_B'
                cfg=core.config(family);base_pre=GraphPreprocessor.from_state(cfg,state)
                base_plan=GroupPlan(store,cfg,make_context(frame),store.issue_times(frame,cfg))
                raw=base_plan.raw(position);assert_regular(raw[1].edges)
                baseline=prepare_group(raw,base_pre,'cpu',store)
                if raw[1].edges.event_id.isin(raw[4].event_id).any(): raise ValueError('Target edge leakage.')
                old=GraphPreprocessor.from_state(core.config(),state)
                canonical=torch.load(core.PARENT/'shared/initialization'/fold/'seed_17/time_features.pt',map_location='cpu',weights_only=True)
                model=TemporalNetwork(cfg,len(base_pre.leagues),base_pre.edge_dim,base_pre.fixture_dim)
                model.load_state_dict(mapped_initial(canonical,old,base_pre));model.eval()
                with torch.no_grad(): expected=model(*baseline[1:],return_goals=True)
                for fam,route,w,name in variants():
                    if fam!=family: continue
                    cfg=core.config(fam,route,source_id=p['context_source_id'],window=w)
                    pre=GraphPreprocessor.from_state(cfg,json.loads((run/'shared/preprocessing'/fold/fam/(name+'.json')).read_text())['state'])
                    plan=GroupPlan(store,cfg,make_context(frame),store.issue_times(frame,cfg))
                    other=prepare_group(plan.raw(position),pre,'cpu',store)
                    torch.testing.assert_close(other[1]['x'][:,:base_pre.edge_dim],baseline[1]['x'],rtol=0,atol=0)
                    torch.testing.assert_close(other[-1][:,:base_pre.fixture_dim],baseline[-1],rtol=0,atol=0)
                    for tensor in (other[1]['x'][:,base_pre.edge_dim:],other[-1][:,base_pre.fixture_dim:]):
                        assert torch.isfinite(tensor).all() and ((tensor>=0)&(tensor<=1)).all()
                        if tensor.shape[1]: assert torch.isin(tensor[:,tensor.shape[1]//2:],torch.tensor([0.,1.])).all()
                    candidate=TemporalNetwork(cfg,len(pre.leagues),pre.edge_dim,pre.fixture_dim)
                    path=run/'shared/initialization'/fold/'seed_17'/mode/(name+'.pt')
                    candidate.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));candidate.eval()
                    with torch.no_grad():actual=candidate(*other[1:],return_goals=True)
                    for a,b in zip(actual,expected): torch.testing.assert_close(a,b,rtol=1e-7,atol=1e-7)
                    tensor_checks.append(dict(fold=fold,group=position,family=fam,variant=name,old_tensors_exact=True,zero_column_forward_parity=True))
        print(json.dumps(dict(stage='real_tensors_checked',fold=fold)),flush=True)
    # Native producer recomputation, including first-round delay and reviewed awards.
    native=[]
    for stem in ('Bundesliga_23_24','Serie_A_20_21','Pro_League_22_23'):
        folder=run/'shared/regular_native_sources';history=pd.read_parquet(folder/f'{stem}_history.parquet')
        roster=pd.read_parquet(folder/f'{stem}_memberships.parquet')
        home=history.loc[history.side.eq('home')].sort_values(['kickoff_at','event_id'])
        existing=lookup.frame.set_index(list(KEYS));home=home.loc[core.keys(home).isin(existing.index)]
        # Fixed first, middle, latest kickoff probes; never select by predictive score.
        query=home.iloc[np.unique([0,len(home)//2,len(home)-1])].reset_index(drop=True)
        cuts=pd.Series(existing.loc[core.keys(query),'cutoff_at'].to_numpy(),index=query.index)
        native_run=build_standings(history,team_seasons=roster,normalized_ranks=WINDOWS,queries=query,cutoffs=cuts)
        values=native_run.features(query,DerivedStandings(WINDOWS,include_raw=False,side='both'),cutoffs=cuts)
        stored=existing.loc[core.keys(query)]
        for role,side in [('team','home'),('opponent','away')]:
            for w in WINDOWS:np.testing.assert_array_equal(values[f'{role}::form_rank_{w}'],stored[f'{side}_rank_{w}'])
        # Every outcome at/after the last probe's cutoff is changed, including its own result.
        one=query.iloc[[-1]].reset_index(drop=True);cut=cuts.iloc[-1]
        changed=history.copy();future=changed.kickoff_at.ge(cut)
        changed.loc[future,'goals_for']=np.where(changed.loc[future,'side'].eq('home'),7.,2.)
        changed.loc[future,'goals_against']=np.where(changed.loc[future,'side'].eq('home'),2.,7.)
        if 'standings_goals_for' in changed:
            approved=future&changed.standings_goals_for.notna()
            changed.loc[approved,'standings_goals_for']=changed.loc[approved,'goals_for']
            changed.loc[approved,'standings_goals_against']=changed.loc[approved,'goals_against']
        rerun=build_standings(changed,team_seasons=roster,normalized_ranks=WINDOWS,queries=one,cutoffs=pd.Series([cut]))
        got=rerun.features(one,DerivedStandings(WINDOWS,include_raw=False,side='both'),cutoffs=pd.Series([cut]))
        np.testing.assert_array_equal(got.to_numpy(),values.iloc[[-1]].to_numpy())
        native.append(dict(season=stem,native_outputs_exact=True,own_and_future_result_invariance=True))
    core.write_json(run/'shared/checks/correctness.json',dict(status='passed',populations=receipts,
        real_tensor_checks=tensor_checks,native_recomputation=native,
        scalar_preprocessing='Accepted states exact; original fitting source verified playoff-free',
        added_source_rows='Feature-only; frozen graph equals ordered regular subset',
        unsupported_coordinates='Explicit per-coordinate masks; native gate values retained',outer_predictions=False))


def profile(run):
    run=Path(run);p,store=core.load(run);setup(p)
    job=next(j for j in p['matrix'] if j['configuration']=='time_C/DE1' and j['fold']=='fold_2' and j['seed']==17)
    context,pop=context_for(run,job);backend=AllLeagueBackend(run,p,store,job)
    with MemoryProbe(p['resources']['rss_limit_gib']) as probe:
        _,preparation=timed(lambda:backend.initialize(context),'cuda:0');updates=[]
        for step in range(2):
            before=backend._validation_forward_calls
            values,seconds=timed(lambda:backend.checkpoint_metrics(core.MONITOR,backend.step()),'cuda:0')
            updates.append(seconds)
            assert backend._validation_forward_calls-before==len(backend.validation_groups)
            prob=metrics.base.normalized(backend._inner_probability);y=core.truth(pop['inner'])
            loss=-np.log(prob[np.arange(len(y)),y])
            np.testing.assert_allclose(values[core.MONITOR],loss.mean(),rtol=1e-6,atol=1e-7)
            assert all(v.grad is not None for v in backend.model.goal_head.parameters())
            print(json.dumps(dict(stage='disposable_profile',step=step+1,seconds=seconds,all13_monitor_verified=True)),flush=True)
        result=dict(disposable=True,job=job,outer_predictions=False,preparation_seconds=preparation,update_seconds=updates,
            memory=probe.result(),cuda_allocated_peak=torch.cuda.max_memory_allocated(),cuda_reserved_peak=torch.cuda.max_memory_reserved(),
            full_156_by_200_update_hours=float(updates[-1]*156*200/3600),
            validation_once_per_update=True,goal_gradients_attached=True,monitor=core.MONITOR)
    core.write_json(run/'shared/checks/profile.json',result)


def freeze(run):
    run=Path(run);p,_=core.load(run)
    if (run/'FREEZE.json').exists(): raise ValueError('Already frozen.')
    for name in ('correctness.json','profile.json'):
        if not (run/'shared/checks'/name).exists(): raise ValueError(f'Missing {name}')
    for name in ('focused_tests_retry.log','resume_tests.log','cuda_resume_tests.log','phase_resume_tests.log'):
        content=(run/'shared/checks'/name).read_text()
        if 'passed' not in content or any(v in content for v in ('FAILED','ERROR',' failed')):
            raise ValueError(f'Correctness tests did not pass: {name}')
    p['scoring']=dict(seed_reduction='Score each seed separately, then arithmetic mean; never a probability ensemble',
        micro_weights=[p['folds'][f]['outer']['count']/sum(p['folds'][v]['outer']['count'] for v in core.FOLDS) for f in core.FOLDS],
        macro='Amended within-league fold counts then equal 13-league mean',
        calibration='Own inner per-league draw intercept after sealed raw selection',
        uncertainty='75 CE/RPS contrasts and 10 draw-CE contrasts; raw and calibrated; block 4 primary, 2/8 sensitivity')
    core.write_json(run/'PROTOCOL.json',p)
    files=list((core.ROOT/'src/xdiyo_analytics').rglob('*.py'))
    files+=list((core.ROOT/'src/xdiyo_analytics/features/data').glob('*.csv'))
    files.append(core.ROOT/'src/xdiyo_analytics/ui/inventory.json')
    for package in ('gat_all_league','gat_cross_league','gat_suite','gat_rest_propagation'):
        files+=list((core.ROOT/'examples'/package).glob('*.py'))
    for name in ('core','backend','execution','initialization','selection','contrasts','population','reviews','sources','preparation','checks','baselines','orchestration','metrics'):
        files.append(core.ROOT/f'examples/gat_phase_form_rank/{name}.py')
    for name in ('compare_gat_temporal','compare_gat_goals','temporal_team_gat','run_gat_phase_form_rank'):
        files.append(core.ROOT/f'examples/{name}.py')
    for name in ('test_graph_phase_context','test_phase_experiment','test_graph_goal_auxiliary','test_native_training_resume'):
        files.append(core.ROOT/f'tests/analytics/{name}.py')
    if not (run/'shared/baselines/PREPARED.json').exists(): raise ValueError('Comparator preparation missing.')
    inputs={f.relative_to(run).as_posix():core.digest(f) for name in ('data','populations','features','preprocessing','initialization','bootstrap','regular_native_sources','baselines')
            for f in (run/'shared'/name).rglob('*') if f.is_file()}
    inputs['AMENDMENTS.md']=core.digest(run/'AMENDMENTS.md')
    inputs['HANDOFF.md']=core.digest(run/'HANDOFF.md')
    reused={}
    for root in (core.PARENT,core.BASELINES):
        for name in ('PROTOCOL.json','COMPLETE.json'): reused[(root/name).relative_to(core.ROOT).as_posix()]=core.digest(root/name)
    for item in json.loads((run/'shared/checks/baseline_reuse.json').read_text())['references']:
        reused[item['path']]=item['sha256']
    for source in files:
        dest=run/'shared/source_frozen'/source.relative_to(core.ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    core.write_json(run/'FREEZE.json',dict(protocol_sha256=core.digest(run/'PROTOCOL.json'),
        sources={f.relative_to(core.ROOT).as_posix():core.digest(f) for f in files},inputs=inputs,reused=reused,
        frozen_at=pd.Timestamp.now(tz='UTC').isoformat(),reporting_code='Audited separately before outer evaluation; does not enter fitting'))
    import sklearn,psutil
    core.write_json(run/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,torch=str(torch.__version__),
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(0),numpy=np.__version__,pandas=pd.__version__,
        sklearn=sklearn.__version__,host_ram_gib=psutil.virtual_memory().total/2**30,deterministic=True,
        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),precision='native highest',
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=core.ROOT,text=True).strip()))
    core.status(run,stage='frozen')
