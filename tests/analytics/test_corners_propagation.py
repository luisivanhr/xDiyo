"""Corner semantics, inherited boundaries, initialization and sender mechanism."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples'))
from gat_example_fixtures import synthetic_parent_protocol
from gat_corners_propagation import core,features,selection,metrics
from gat_corners_propagation.sources import select_statistics,used_observations
from gat_corners_propagation.initialization import mapped_initial
from gat_corners_propagation.contrasts import declared
from gat_corners_propagation.execution import validate_saved
from gat_capacity_shots_for.preparation import extend
from gat_cross_league.components import ComponentStore
from xdiyo_analytics.data import SeasonData
from xdiyo_analytics.graphs import TemporalGraphAdapter,TemporalGraphSerializer
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor,MaskedScale
from xdiyo_analytics.graphs.execution import prepare_determinism,deterministic_execution
from xdiyo_analytics.graphs.goals import poisson_goal_loss
from xdiyo_analytics.training import TrainingControl
from xdiyo_analytics.training.native_resume import capture_backend,restore_backend
from test_capacity_shots import shots_store,initialize,ctx
from test_graph_sender_context import models

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

def corner_store():
    original=shots_store();h=original.history
    for j,(field,team) in enumerate(zip(features.CORNERS,('team_id','opponent_id'))):
        h[field]=((h.event_id+h[team])%8).astype(float)
        h.loc[h.event_id.eq(1)|((h.event_id==3)&(h[team]==h.team_id.min())),field]=np.nan
    features.reciprocal_check(h)
    return ComponentStore(h,original.team_seasons,schedule=original.schedule,phase_context=original.phase_context)

def config(store,recipe='time_B/N',condition='REF'):
    return replace(core.config(recipe,condition,source_id=store.phase_context.source_id),round_keys=('competition_id','season_id','round'))

def test_matrix_ties_signs_and_incomplete_seed_rejection():
    jobs=core.matrix();assert len(jobs)==54 and sum(j['reused'] for j in jobs)==18
    assert len({(j['recipe'],j['condition'],j['fold'],j['seed']) for j in jobs})==54
    assert all(j['embedding_dim']==32 and j['shot_condition']=='E_FOR' for j in jobs)
    assert {j['condition'] for j in jobs}=={'REF','COR_FA','PRIOR'}
    records=[dict(job=j,selection_score=1.) for j in jobs]
    assert selection.choose(records,'fold_1')[0]=='time_B/N/d32/E_FOR/REF'
    with pytest.raises(ValueError):selection.choose(records[:-1],'fold_2')
    pairs=declared();assert len(pairs)==6
    for pair in pairs:
        first,second=pair['terms']
        assert pair['terms']=={first:1,second:-1}
        if pair['kind']=='corners_added':assert first.endswith('/COR_FA') and second.endswith('/REF')
        else:assert first.endswith('/REF') and second.endswith('/PRIOR')

def test_native_asymmetric_orientation_full_period_and_invalid():
    matches=pd.DataFrame([dict(event_id=1,competition_id=17,season_id=9,home_id=100,away_id=200,kickoff_utc=1577836800,status='finished',home_score_current=2,away_score_current=1)])
    rows=[]
    for side,team,value in [('home',100,6),('away',200,4)]:
        for period,group,v in [('ALL','Match overview',value),('1ST','Match overview',999),('ALL','Other',888)]:
            rows.append(dict(event_id=1,side=side,team_id=team,period=period,group_name=group,key='cornerKicks',name='Corner kicks',value=v))
    got=select_statistics(SeasonData(dict(matches=matches,statistics=pd.DataFrame(rows)),{})).sort_values('team_id')
    np.testing.assert_array_equal(got[['goals_for','goals_against',*features.CORNERS]],[[2,1,6,4],[1,2,4,6]])
    features.reciprocal_check(got)
    got.loc[got.side.eq('home'),features.CORNERS[0]]=np.nan
    with pytest.raises(ValueError,match='Reciprocal'):features.reciprocal_check(got)
    rows.append(rows[0])
    with pytest.raises(ValueError,match='Duplicate'):select_statistics(SeasonData(dict(matches=matches,statistics=pd.DataFrame(rows)),{}))
    frame=pd.DataFrame({features.CORNERS[0]:[0.,np.nan,6.],features.CORNERS[1]:[4.,2.,np.nan]})
    values=features.available_values(frame,pd.Timestamp('2020-01-01',tz='UTC'))
    np.testing.assert_array_equal(values,[[0,4],[np.nan,2],[6,np.nan]])
    for invalid in (-1.,np.inf,2.3):
        bad=frame.copy();bad.iloc[0,0]=invalid
        bad['available_at::'+features.CORNERS[0]]=pd.Timestamp('2040-01-01',tz='UTC')
        with pytest.raises(ValueError,match='nonnegative'):features.available_values(bad,pd.Timestamp('2020-01-01',tz='UTC'))

def test_release_cache_independent_masks_scaler_union_and_future_target_invariance():
    original=corner_store();h=original.history;own,other=features.CORNERS
    h['available_at::'+own]=pd.Timestamp('2020-01-18',tz='UTC')
    # The same physical count has the same release in the reverse perspective.
    h['available_at::'+other]=pd.Timestamp('2020-01-18',tz='UTC')
    h['result_available_at']=h.kickoff_at
    h.loc[h.event_id.eq(2),'result_available_at']=pd.Timestamp('2020-02-01',tz='UTC')
    features.reciprocal_check(h)
    store=ComponentStore(h,original.team_seasons,schedule=original.schedule,phase_context=original.phase_context)
    cfg=config(store,condition='COR_FA');backend=initialize(store,cfg)
    early=store.snapshot(pd.Timestamp('2020-01-15',tz='UTC'),cfg);late=store.snapshot(pd.Timestamp('2020-01-25',tz='UTC'),cfg)
    assert 2 not in early.edges.event_id.to_numpy()
    a=backend.preprocessor.cached_edges(early,store).copy();backend.preprocessor.cached_edges(late,store)
    np.testing.assert_array_equal(a,backend.preprocessor.cached_edges(early,store))
    np.testing.assert_array_equal(a,backend.preprocessor.edges(early).astype(np.float32))
    for field in features.CORNERS:
        assert (a[:,backend.preprocessor.edge_encoded_columns.index(field+'__standardized')]==0).all()
        assert (a[:,backend.preprocessor.edge_encoded_columns.index(field+'__missing')]==1).all()
    changed=h.copy();future=changed.kickoff_at.ge(early.cutoff)
    changed.loc[future,list(features.CORNERS)]=999
    altered=ComponentStore(changed,store.team_seasons,schedule=store.schedule,phase_context=store.phase_context)
    b=backend.preprocessor.cached_edges(altered.snapshot(early.issuance,cfg),altered);np.testing.assert_array_equal(a,b)
    used,v=used_observations(store,store.schedule.iloc[:5],cfg)
    used2,v2=used_observations(altered,altered.schedule.iloc[:5],cfg)
    assert np.isnan(v[used]).all();np.testing.assert_array_equal(used,used2);np.testing.assert_array_equal(v,v2)
    # Both control routes ignore corners and their release metadata altogether.
    for condition in ('REF','PRIOR'):
        c=config(store,condition=condition);control=initialize(store,c)
        changed=h.copy();changed[list(features.CORNERS)]=123.
        for field in features.CORNERS:changed['available_at::'+field]=pd.Timestamp('2040-01-01',tz='UTC')
        alternate=ComponentStore(changed,store.team_seasons,schedule=store.schedule,phase_context=store.phase_context)
        aa=control.preprocessor.native_tensors(store.snapshot(early.issuance,c),'cpu',store)
        bb=control.preprocessor.native_tensors(alternate.snapshot(early.issuance,c),'cpu',alternate)
        for key in aa:torch.testing.assert_close(aa[key],bb[key],rtol=0,atol=0)
    # One coordinate's missingness cannot mask the other, and a true zero is observed.
    tiny=pd.DataFrame({own:[0.,np.nan,2.],other:[np.nan,4.,0.]})
    scale=MaskedScale().fit(tiny.to_numpy());encoded=scale.transform(tiny.to_numpy())
    np.testing.assert_array_equal(encoded[:,2:],[[0,1],[1,0],[0,0]])
    assert encoded[0,0]!=encoded[1,0]  # observed zero is standardized; missing is filled zero

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('recipe',core.RECIPES)
@pytest.mark.parametrize('condition',['COR_FA','PRIOR'])
def test_mapping_learning_routing_resume_and_persistence(device,recipe,condition,tmp_path):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    store=corner_store();base_cfg=config(store,recipe);prepare_determinism(base_cfg,device)
    baseline=initialize(store,base_cfg,device);cfg=config(store,recipe,condition)
    pre=GraphPreprocessor(cfg);pre.leagues=deepcopy(baseline.preprocessor.leagues)
    pre.edge_scale=deepcopy(baseline.preprocessor.edge_scale);pre.fixture_scale=deepcopy(baseline.preprocessor.fixture_scale)
    if condition=='COR_FA':pre.edge_scale=extend(pre.edge_scale,MaskedScale().fit(features.available_values(store.history,pd.Timestamp.max.tz_localize('UTC'))))
    candidate=initialize(store,cfg,device,pre)
    initial=mapped_initial(baseline.model.state_dict(),baseline.preprocessor,pre);candidate.model.load_state_dict(initial)
    delta=sum(v.numel() for v in candidate.model.parameters())-sum(v.numel() for v in baseline.model.parameters())
    assert delta==(1024 if condition=='COR_FA' else 0)
    for position in range(len(baseline.train_groups)):
        a=baseline.train_groups[position];b=candidate.train_groups[position]
        for key in a[1]:
            if key!='x':torch.testing.assert_close(a[1][key],b[1][key],rtol=0,atol=0)
        for i,name in enumerate(baseline.preprocessor.edge_encoded_columns):torch.testing.assert_close(a[1]['x'][:,i],b[1]['x'][:,pre.edge_encoded_columns.index(name)],rtol=0,atol=0)
        torch.testing.assert_close(a[-1],b[-1],rtol=0,atol=0)
        if condition=='COR_FA':
            expected=baseline.model(*a[1:],return_goals=True);actual=candidate.model(*b[1:],return_goals=True)
            for x,y in zip(actual,expected):torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-6)
            (actual[0].square().sum()+actual[1].sum()).backward()
    if condition=='COR_FA':
        columns=[i for i,n in enumerate(pre.edge_encoded_columns) if n not in baseline.preprocessor.edge_encoded_columns]
        for layer in candidate.model.layers:
            for parameter in (layer.e.weight,layer.u.weight):
                assert torch.isfinite(parameter.grad).all()
                assert (parameter.grad[:,columns].abs().sum(0)>0).all()
        # A corner-only optimizer step must make the new block influence outputs.
        group=candidate.train_groups[-1];before=candidate.model(*group[1:]).detach().clone()
        with torch.no_grad():
            for layer in candidate.model.layers:
                for parameter in (layer.e.weight,layer.u.weight):parameter[:,columns]-=.05*parameter.grad[:,columns]
        after=candidate.model(*group[1:]).detach();assert not torch.equal(before,after)
        candidate.model.load_state_dict(initial)
    if recipe=='time_C/E1':
        group=candidate.train_groups[-1];candidate.model.zero_grad(set_to_none=True)
        logits,rates=candidate.model(*group[1:],return_goals=True)
        poisson_goal_loss(rates,torch.tensor([[3.,1.]],device=device).expand(len(rates),2)).mean().backward()
        assert candidate.model.global_prior.grad.abs().sum()>0
        assert candidate.model.goal_head.weight.grad.abs().sum()>0
        assert all(p.grad is None for p in candidate.model.head.parameters())
        candidate.model.zero_grad(set_to_none=True)
        candidate.model(*group[1:]).square().sum().backward()
        assert all(p.grad is None for p in candidate.model.goal_head.parameters())
    candidate.step()
    if recipe.startswith('time_B'):
        assert all(p.grad is None and p not in candidate.optimizer.state for p in candidate.model.goal_head.parameters())
    saved=capture_backend(candidate);expected=candidate.step()
    restored=initialize(store,cfg,device,pre);restore_backend(restored,saved);actual=restored.step()
    assert expected==actual
    for name,value in candidate.model.state_dict().items():torch.testing.assert_close(value,restored.model.state_dict()[name],rtol=0,atol=0)
    adapter=TemporalGraphAdapter(cfg,store,control=TrainingControl(max_steps=2),device=device)
    adapter.backend_=candidate;adapter.training_history_=pd.DataFrame();adapter.training_summary_={}
    serializer=TemporalGraphSerializer(store,device=device);serializer.save(adapter,tmp_path);loaded=serializer.load(tmp_path)
    assert loaded.backend_.config.sender_state_mode==cfg.sender_state_mode
    assert loaded.backend_.preprocessor.state()==pre.state()
    query=ctx(store,cfg,[8],fit=False)
    for key,value in adapter.predict(query).items():pd.testing.assert_frame_equal(value,loaded.predict(query)[key],check_exact=True)
    pd.testing.assert_frame_equal(adapter.predict_goals(query),loaded.predict_goals(query),check_exact=True)
    with pytest.raises(ValueError):loaded.predict(ctx(store,cfg,[2],fit=False))

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('route',['key_only','value_only'])
def test_two_hop_intervention_isolates_both_sender_paths(device,route):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    cfg,full,prior,data,inputs=models(device)
    with torch.no_grad():
        layer=full.layers[1]
        layer.q.weight.zero_();layer.e.weight.zero_()
        if route=='key_only':
            layer.v.weight.zero_();layer.k.weight.fill_(.3);layer.attention.fill_(.5)
            layer.u.weight.zero_();layer.u.weight[:,0]=.4
            data['x'][0,0]=.2;data['x'][1,0]=2.
        else:
            layer.k.weight.zero_();layer.attention.zero_();layer.u.weight.zero_()
            layer.v.weight.fill_(.3)
        prior.load_state_dict(full.state_dict())
    changed=dict(data,x=data['x'].clone());changed['x'][3,:2]+=torch.tensor([5.,-3.],device=device);changed['x'][4,:2]+=torch.tensor([-3.,5.],device=device)
    with deterministic_execution(cfg,device):
        a,attention=full.encode(data,return_attention=True);b,altered=full.encode(changed,return_attention=True)
        assert (a[0]-b[0]).abs().max()>1e-6
        assert (full(data,*inputs)-full(changed,*inputs)).abs().max()>1e-7
        torch.testing.assert_close(prior(data,*inputs),prior(changed,*inputs),rtol=0,atol=0)
        if route=='key_only':assert (attention[1][:2]-altered[1][:2]).abs().max()>1e-6
        else:torch.testing.assert_close(attention[1],altered[1],rtol=0,atol=0)

def test_unknown_semantic_addition_rejected_and_reused_goal_orientation():
    store=corner_store();base=initialize(store,config(store))
    pre=GraphPreprocessor(replace(base.config,statistics=(*features.SHOTS,'unexpected')))
    pre.leagues=deepcopy(base.preprocessor.leagues)
    with pytest.raises(ValueError):mapped_initial(base.model.state_dict(),base.preprocessor,pre)
    frame=store.history.loc[store.history.side.eq('home')].copy()
    frame['home_id']=frame.team_id;frame['away_id']=frame.opponent_id;frame['round_stage']='regular';frame['round_issue_at']=frame.kickoff_at
    saved=frame.copy();saved['y']=core.truth(frame)
    saved[['goals_home','goals_away']]=frame[['goals_for','goals_against']].to_numpy();saved[['lambda_home','lambda_away']]=[1.5,.8]
    validate_saved(saved,frame,dict(family='time_C'))
    wrong=saved.copy();wrong['goals_home']+=1
    with pytest.raises(AssertionError):validate_saved(wrong,frame,dict(family='time_C'))

def test_postponed_target_uses_original_round_and_release_roundtrip(tmp_path):
    from xdiyo_analytics.graphs.streaming import GroupPlan,prepare_group
    store=corner_store();cfg=config(store,condition='COR_FA');h=store.history
    for field in features.CORNERS:h['available_at::'+field]=pd.Timestamp('2020-01-18',tz='UTC')
    schedule=store.schedule;schedule['round_issue_at']=schedule.kickoff_at
    store=ComponentStore(h,store.team_seasons,schedule=schedule,phase_context=store.phase_context)
    backend=initialize(store,cfg);query=ctx(store,cfg,[4],fit=False)
    postponed=deepcopy(query);postponed.metadata['kickoff_at']+=pd.Timedelta(days=30)
    for field in ('goals_for','goals_against'):postponed.metadata[field]=99
    original_issue=store.issue_times(query.metadata,cfg)
    np.testing.assert_array_equal(original_issue,store.issue_times(postponed.metadata,cfg))
    groups=[GroupPlan(store,cfg,q,store.issue_times(q.metadata,cfg)) for q in (query,postponed)]
    a,b=[prepare_group(g.raw(0),backend.preprocessor,'cpu',store) for g in groups]
    for name in a[1]:torch.testing.assert_close(a[1][name],b[1][name],rtol=0,atol=0)
    torch.testing.assert_close(a[-1],b[-1],rtol=0,atol=0)
    adapter=TemporalGraphAdapter(cfg,store,control=TrainingControl(max_steps=1),device='cpu')
    adapter.backend_=backend;adapter.training_history_=pd.DataFrame();adapter.training_summary_={}
    serializer=TemporalGraphSerializer(store,device='cpu');serializer.save(adapter,tmp_path);loaded=serializer.load(tmp_path)
    for when in ('2020-01-25','2020-01-15','2020-01-25'):
        snap=store.snapshot(pd.Timestamp(when,tz='UTC'),cfg)
        expected=backend.preprocessor.native_tensors(snap,'cpu',store)
        actual=loaded.backend_.preprocessor.native_tensors(snap,'cpu',store)
        for key in expected:torch.testing.assert_close(expected[key],actual[key],rtol=0,atol=0)
