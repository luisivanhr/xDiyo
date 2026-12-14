"""Causal innovations and semi-gradients against a separate full-history oracle."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples'))
from gat_example_fixtures import synthetic_parent_protocol
from gat_speed_residuals.events import Schedule,Ledger,SlowLedger,innovations,ewma,RHO,ONE_MINUS_RHO
from gat_speed_residuals.backend import ResidualBackend
from gat_speed_residuals.replay import ReplayPlan,rollout
from gat_speed_residuals.network import install_residual
from gat_speed_residuals import core
from test_speed_residuals import backend,exact
from test_corners_propagation import corner_store,config
from xdiyo_analytics.training.native_resume import capture_backend,restore_backend
from xdiyo_analytics.graphs.goal_network import optimizer_groups

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def tiny_schedule():
    keys=((1,1,10),(1,1,20),(2,2,30))
    frame=pd.DataFrame(dict(competition_id=[1,1,2],season_id=[1,1,2],event_id=[10,20,30],home_id=[7,7,7],away_id=[8,9,10],kickoff_at=pd.to_datetime([10,20,30],unit='ns',utc=True)))
    return Schedule(frame,keys,{k:i for i,k in enumerate(keys)},np.array([1,2,3]),np.array([0,0,0]),np.array([10,20,30]),
        np.array([25,21,31]),np.ones(3,bool),frame[['home_id','away_id']].to_numpy(),np.array([0,1,2]),np.arange(6).reshape(3,2),6)


def test_perspectives_round_freezing_late_result_and_manual_ewma():
    for outcome in (0,1,2):
        a,b=innovations([.6,.1,.3],outcome)
        np.testing.assert_array_equal(a,np.array([np.float32(outcome==0)-np.float32(.6),np.float32(outcome==1)-np.float32(.1)]))
        np.testing.assert_array_equal(b,np.array([np.float32(outcome==2)-np.float32(.3),np.float32(outcome==1)-np.float32(.1)]))
        assert not np.array_equal(a,-b)
    schedule=tiny_schedule();ledger=Ledger(schedule,model_id='fixed',pass_id='one');oracle=SlowLedger(schedule,model_id='fixed',pass_id='one')
    probability=np.array([[.6,.1,.3],[.2,.3,.5],[.25,.5,.25]],np.float32)
    for obj in (ledger,oracle):obj.advance(0);obj.forecast([0,1,2],probability,0)
    saved=ledger.probability.copy()
    ledger.advance(20);assert not ledger.consumed.any()
    ledger.advance(21);assert ledger.consumed.tolist()==[False,True,False]
    last=ledger.decoder([[7,9]],'R_LAST')[0].copy()
    ledger.advance(25);oracle.advance(25)
    np.testing.assert_array_equal(last[:,:2],ledger.decoder([[7,9]],'R_LAST')[0][:,:2])
    r0,r1=[innovations(probability[i],schedule.outcomes[i])[0] for i in (0,1)]
    expected=np.float32(RHO*np.float32(ONE_MINUS_RHO*r0)+ONE_MINUS_RHO*r1)
    np.testing.assert_array_equal(ledger.decoder([[7,9]],'R_EWMA5')[0][0,:2],expected)
    np.testing.assert_array_equal(ledger.decoder([[7,9]],'R_EWMA5')[0],oracle.decoder([[7,9]],'R_EWMA5')[0])
    assert ledger.delayed_inserts==1
    ledger.advance(100);oracle.advance(100)
    np.testing.assert_array_equal(ledger.residual,oracle.residual);np.testing.assert_array_equal(ledger.probability,saved)
    assert ledger.decoder([[7,10]],'R_LAST')[1][0,0]==3  # stable identity crosses league/season
    with pytest.raises(ValueError,match='repeated'):ledger.forecast([0],probability[:1],0)
    with pytest.raises(ValueError,match='twice'):ledger.consume(0,100)
    with pytest.raises(ValueError,match='backwards'):ledger.advance(99)
    observed=Ledger(schedule,model_id='fixed',pass_id='zero');observed.forecast([0],[[1.,0.,0.]],0);observed.advance(25)
    np.testing.assert_array_equal(observed.residual[0],[0.,0.,1.]);np.testing.assert_array_equal(observed.residual[4],[0.,0.,0.])


def recurrent(condition,recipe='time_C/E1',device='cpu'):
    s=corner_store();b=backend(s,config(s,recipe,'COR_FA'),device,True);b.__class__=ResidualBackend
    b.research_job=dict(residual_condition=condition,recipe=recipe);b.parameter_generation=0;b.pass_counter=0;b.replay=None
    install_residual(b.model,condition);b.optimizer=torch.optim.AdamW(optimizer_groups(b.model,b.config),lr=b.config.learning_rate,weight_decay=b.config.weight_decay)
    b.refresh_version();frames=dict(fit=b.train_groups.plan.metadata.copy(),inner=b.validation_groups.plan.metadata.copy())
    b.replay=ReplayPlan(b,frames)
    return b


def compare_path(a,b):
    exact(a['output'],b['output'])
    pd.testing.assert_frame_equal(a['forecast_ledger'].drop(columns=['pass_id']),b['forecast_ledger'].drop(columns=['pass_id']))
    pd.testing.assert_frame_equal(a['state_audit'],b['state_audit'])


@pytest.mark.parametrize('condition',core.CONDITIONS)
@pytest.mark.parametrize('recipe',core.RECIPES)
def test_reference_optimized_semigradients_resume_and_population(condition,recipe):
    a=recurrent(condition,recipe);b=recurrent(condition,recipe)
    for model in (a,b):
        # Nonzero feedback weights make a detached-reference comparison meaningful.
        with torch.no_grad():
            for name,p in model.model.named_parameters():
                if name.startswith('residual_'):p.fill_(.03)
        model.refresh_version();model.model.train();model.optimizer.zero_grad(set_to_none=True)
    x=rollout(a,'fit',backward=True,retain=True);y=rollout(b,'fit',backward=True,retain=True,reference=True)
    compare_path(x,y);exact(capture_backend(a),capture_backend(b))
    assert x['weighted_ce']==y['weighted_ce'] and x['weighted_goal']==y['weighted_goal']
    assert x['ledger']['issued']>len(a.train_targets)  # warmup/bridge has forecasts, never extra loss rows
    assert x['output']['fit']['seen'].tolist()==[1]*len(a.train_targets)
    if not recipe.startswith('time_C'):
        assert all(p.grad is None for n,p in a.model.named_parameters() if n.startswith('goal_head.'))
    assert all(not t.requires_grad for entry in a.replay.metadata.values() for value in entry.values() for t in value if isinstance(t,torch.Tensor))
    # Only prior once + AdamW; diagnostics and validation do not touch parameters or gradients.
    before=capture_backend(a);v=a.selected_replay('inner');exact(before,capture_backend(a))
    compare_path(v,a.selected_replay('inner',reference=True))
    a.step();state=capture_backend(a);c=recurrent(condition,recipe);restore_backend(c,state)
    ga=a.parameter_generation;gc=c.parameter_generation
    va=a.step();vc=c.step();exact(va,vc);exact(capture_backend(a),capture_backend(c))
    assert a.parameter_generation>ga and c.parameter_generation>gc
    compare_path(a.selected_replay(),c.selected_replay())
    with pytest.raises(ValueError):a.selected_replay('inner',public=True)
    for model in (a,b,c):model.close()


@pytest.mark.parametrize('condition',['R_EDGE','R_LAST','R_EWMA5'])
def test_fixed_parameters_unavailable_result_and_current_target_invariance(condition):
    b=recurrent(condition)
    with torch.no_grad():
        for name,p in b.model.named_parameters():
            if name.startswith('residual_'):p.fill_(.2)
    before=b.selected_replay('fit');schedule=b.replay.schedule
    final_cut=max(b.config.history_cutoff(t).value for t,_ in b.train_groups.plan.descriptors)
    future=schedule.kick_ns>=final_cut
    schedule.outcomes[future]=(schedule.outcomes[future]+1)%3
    after=b.selected_replay('fit');compare_path(before,after)
    # A released old result can affect later forecasts, while the original issued forecast stays frozen.
    b.close()


def test_disabled_route_matches_existing_logits_and_full_population_gradients():
    a=recurrent('R_NONE','time_B/N');s=corner_store();b=backend(s,config(s,'time_B/N','COR_FA'),'cpu',True)
    a.model.train();b.model.train();a.optimizer.zero_grad(set_to_none=True);b.optimizer.zero_grad(set_to_none=True)
    x=rollout(a,'fit',backward=True);loss=b._loss(b.train_groups,b.train_targets,b.train_weights,True)
    assert x['weighted_ce']==loss
    exact(capture_backend(a),capture_backend(b))
    # Extra warmup no-grad calls neither change shared gradients nor consume RNG.
    a.close();b.close()


@pytest.mark.parametrize('condition',['R_EDGE','R_LAST','R_EWMA5'])
def test_rejected_transfer_optimization_keeps_same_recurrence_and_updates(condition):
    from dataclasses import replace
    a=recurrent(condition);b=recurrent(condition);b.changes=replace(b.changes,pack_validation=False)
    compare_path(a.selected_replay(),b.selected_replay())
    exact(a.step(),b.step());exact(capture_backend(a),capture_backend(b))
    compare_path(a.selected_replay(),b.selected_replay())
    a.close();b.close()
