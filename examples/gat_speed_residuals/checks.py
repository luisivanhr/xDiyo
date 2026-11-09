"""Correctness gate before any of the 54 declared scientific fits."""
from pathlib import Path
import gc,json,subprocess,sys,time
import numpy as np
import pandas as pd
import torch
from . import core
from .backend import ResidualBackend
from .events import SCHEMA
from .speed import SpeedBackend,Changes
from .engineering import exact,clean
from .replay import rollout
from gat_corners_propagation.backend import context_for,AllLeagueBackend
from gat_suite.fitting import setup
from xdiyo_analytics.training.native_resume import capture_backend,restore_backend,rng_state
from xdiyo_analytics.graphs.execution import deterministic_execution


def smoke(run,job):
    run=Path(run);folder=run/'checks/real_smoke'/job['job_id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'PASS.json').exists():return json.loads((folder/'PASS.json').read_text())
    store=core.store_for(job);ctx,pop=context_for(core.PARENT,core.parent_job(job),store);started=time.perf_counter()
    b=ResidualBackend(run,job,store);b.initialize(ctx);common=torch.load(core.parent_initial(job),map_location='cpu',weights_only=True)
    for name,value in common.items():assert torch.equal(value,b.model.state_dict()[name].cpu())
    extras=[p for name,p in b.model.named_parameters() if name.startswith('residual_')]
    assert sum(p.numel() for p in extras)==(768 if job['residual_condition']=='R_EDGE' else 384)
    assert all(torch.count_nonzero(p)==0 for p in extras)
    # Use the exact original network for the original channels, with the same parameters.
    from xdiyo_analytics.graphs.network import TemporalNetwork
    reference=TemporalNetwork(b.config,len(b.preprocessor.leagues),b.preprocessor.edge_dim,b.preprocessor.fixture_dim).to(b.device);reference.load_state_dict(common);reference.eval();b.model.eval()
    init_max=0.;base_hash={}
    for groups in (b.train_groups,b.validation_groups):
        for index in sorted({0,len(groups)//2,len(groups)-1}):
            with b._group_lease(groups,index) as (group,_):
                _,data,h,a,f=group;overlay=dict(data);overlay['edge_residual']=torch.ones((len(data['x']),3),device=b.device)*.2
                overlay['decoder_residual']=torch.ones((len(h),6),device=b.device)*.2
                with deterministic_execution(b.config,b.device),torch.no_grad():aa=reference(data,h,a,f,return_goals=True);bb=b.model(overlay,h,a,f,return_goals=True)
                for x,y in zip(aa,bb):torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-7);init_max=max(init_max,float((x-y).abs().max()))
                base_hash[(id(groups),index)]={k:v.detach().cpu().clone() for k,v in data.items()}
    del reference
    values=[];states=[]
    for step in (1,2):
        values.append(b.checkpoint_metrics(core.MONITOR,b.step()));states.append(capture_backend(b))
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)>0 for p in extras)
        if job['family']=='time_B':
            for name,p in b.model.named_parameters():
                if name.startswith('goal_head.'):assert p.grad is None and p not in b.optimizer.state and torch.equal(p.cpu(),common[name])
    for groups in (b.train_groups,b.validation_groups):
        for index in sorted({0,len(groups)//2,len(groups)-1}):
            with b._group_lease(groups,index) as (group,_):exact(base_hash[id(groups),index],{k:v.detach().cpu() for k,v in group[1].items()})
    before=capture_backend(b);rng=rng_state(b.device);selected=b.selected_replay('inner',retain=True)
    exact(before,capture_backend(b));exact(rng,rng_state(b.device))
    assert all((x['seen']==1).all() for x in selected['output'].values())
    torch.save(states[0],folder/'after_1.pt');torch.save(states[1],folder/'after_2.pt')
    b.close();del b;clean()
    c=ResidualBackend(run,job,store);c.initialize(ctx);restore_backend(c,torch.load(folder/'after_1.pt',weights_only=True));restored_values=c.step()
    exact(states[1],capture_backend(c))
    for name in ('validation_loss','validation_goal_loss','train_loss','train_goal_loss'):assert restored_values[name]==values[-1][{'train_loss':'pre_update_train_ce','train_goal_loss':'pre_update_train_goal_loss'}.get(name,name)]
    replay=c.selected_replay('inner')
    for phase in ('fit','inner'):
        for name in ('logits','probability','rates'):np.testing.assert_array_equal(selected['output'][phase][name],replay['output'][phase][name])
    c.close();del c;clean()
    result=dict(status='passed',job=job,full_population_updates=2,plus_resume_updates=1,initial_max_abs_difference=init_max,
        common_initial_exact=True,resume_model_optimizer_gradients_exact=True,static_inputs_unchanged=True,validation_readonly=True,
        fit_count=len(pop['fit']),inner_count=len(pop['inner']),ledger=selected['ledger'],timing=selected['timing'],seconds=time.perf_counter()-started)
    core.write_json(folder/'PASS.json',result);return result


def check(run):
    run=Path(run)
    if (run/'checks/CORRECTNESS.json').exists():return
    setup(core.protocol());started=time.perf_counter()
    from gat_phase_form_rank.population import assert_regular
    store=core.store_for();assert_regular(store._history);assert_regular(store.schedule)
    populations={}
    for fold in core.FOLDS:
        for phase,frame in core.populations(run,fold).items():
            assert_regular(frame)
            pd.testing.assert_frame_equal(pd.read_parquet(run/'shared/populations'/f'{fold}_{phase}.parquet'),frame)
            populations[f'{fold}/{phase}']=len(frame)
    core.write_json(run/'checks/data_boundaries.json',dict(status='passed',history_directed_rows=len(store._history),
        schedule_fixtures=len(store.schedule),populations=populations,no_playoffs_or_split_stages=True,unchanged_populations=True))
    del store
    with (run/'checks/focused_tests.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,'-m','pytest','tests/analytics/test_speed_residuals.py','tests/analytics/test_residual_recurrence.py',
            'tests/analytics/test_residual_reporting.py',
            'tests/analytics/test_corners_propagation.py::test_release_cache_independent_masks_scaler_union_and_future_target_invariance',
            'tests/analytics/test_corners_propagation.py::test_postponed_target_uses_original_round_and_release_roundtrip',
            '-q','--tb=short'],cwd=core.ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Focused verification failed; inspect checks/focused_tests.log')
    jobs=[j for j in core.matrix() if not j['reused'] and j['fold']=='fold_2' and j['seed']==17]
    jobs.append(next(j for j in core.matrix() if j['recipe']=='time_B/CD_DW' and j['residual_condition']=='R_EDGE' and j['fold']=='fold_1' and j['seed']==17))
    receipts=[]
    for job in jobs:
        core.status(run,stage='residual_correctness_real_population',engineering_job=job['job_id']);receipts.append(smoke(run,job))
    core.write_json(run/'checks/CORRECTNESS.json',dict(status='passed',real_population_jobs=len(receipts),receipts=receipts,
        schema=SCHEMA,unit_test_log_sha256=core.digest(run/'checks/focused_tests.log'),seconds=time.perf_counter()-started,
        scientific_fits_started=False,outer_predictions_produced=False))
