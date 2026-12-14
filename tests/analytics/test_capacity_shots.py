"""Shots semantics, causal windows, semantic mapping and native continuation."""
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
from gat_capacity_shots_for import core,features,selection,metrics
from gat_capacity_shots_for.sources import select_statistics,used_observations
from gat_capacity_shots_for.initialization import mapped_initial
from gat_capacity_shots_for.preparation import extend
from gat_capacity_shots_for.contrasts import declared
from gat_cross_league.components import ComponentStore
from xdiyo_analytics.data import SeasonData
from xdiyo_analytics.graphs import TemporalEventStore,TemporalGraphAdapter,TemporalGraphSerializer,GoalAuxiliary
from xdiyo_analytics.graphs.adapter import _Backend
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor,MaskedScale
from xdiyo_analytics.graphs.phase_context import PhaseRankLookup,CORRECTED_POLICY
from xdiyo_analytics.graphs.execution import prepare_determinism
from xdiyo_analytics.graphs.streaming import GroupPlan,prepare_group
from xdiyo_analytics.training import TrainingControl
from xdiyo_analytics.training.native_resume import capture_backend,restore_backend
from test_temporal_graph import sample,history,context
from test_graph_phase_context import source

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

def shots_store():
    original=source();h=original.history
    for j,column in enumerate(features.SHOTS):
        own=(h.event_id.to_numpy()+2*h.team_id.to_numpy()+j).astype(float)
        other=(h.event_id.to_numpy()+2*h.opponent_id.to_numpy()+j).astype(float)
        own[h.event_id.isin([1,3+j])]=np.nan;other[h.event_id.isin([1,3+j])]=np.nan
        h[column]=own;h[column.replace('team::','opponent::',1)]=other
    lookup=PhaseRankLookup(original.phase_context.frame,provenance={'synthetic':'corrected'},policy=CORRECTED_POLICY)
    return ComponentStore(h,original.team_seasons,schedule=original.schedule,phase_context=lookup)

def cfg(store,width,route,shot):
    return replace(core.config(route,width,shot,source_id=store.phase_context.source_id),round_keys=('competition_id','season_id','round'))

def ctx(store,config,positions,fit=True):
    result=context(store,positions,fit=fit)
    if config.fixture_features:
        features.join_context(result,features.rolling_table(store,result.metadata,config),store,config)
    return result

def initialize(store,config,device='cpu',pre=None):
    fitting=ctx(store,config,[2,3,4]);fitting.validation=ctx(store,config,[6,7])
    model=_Backend(config,store,17,device,preprocessor_state=pre.state() if pre is not None else None)
    model.initialize(fitting);return model

def test_matrix_tie_order_and_all_contrasts():
    jobs=core.matrix();assert len(jobs)==108 and sum(j['reused'] for j in jobs)==6
    assert {stage:sum(j['stage']==stage for j in jobs) for stage in (1,2,3)}=={1:36,2:36,3:36}
    assert len({(j['recipe'],j['embedding_dim'],j['shot_condition'],j['fold'],j['seed']) for j in jobs})==108
    assert all(j['rank_window']==core.WINDOWS[j['fold']] for j in jobs if j['route']=='CD_DW')
    rows=[dict(job=j,selection_score=1.) for j in jobs]
    assert selection.choose(rows,'fold_1')[0]=='time_B/N/d16/S0'
    assert len(declared())==33 and all(sum(c['terms'].values())==0 for c in declared())
    with pytest.raises(ValueError):selection.choose(rows[:-1],'fold_2')

def test_native_mapping_full_period_and_asymmetric_orientation():
    matches=pd.DataFrame([dict(event_id=1,competition_id=17,season_id=9,home_id=100,away_id=200,kickoff_utc=1577836800,status='finished',home_score_current=3,away_score_current=1)])
    rows=[]
    for side,team,total,off in [('home',100,13,5),('away',200,7,2)]:
        for period,group,key,name,value in [('ALL','Match overview','totalShotsOnGoal','Total shots',total),('ALL','Shots','shotsOffGoal','Shots off target',off),('1ST','Shots','shotsOffGoal','Shots off target',999),('ALL','Shots','shotsOnGoal','Shots on target',999),('ALL','Shots','totalShotsOnGoal','Total shots',999)]:
            rows.append(dict(event_id=1,side=side,team_id=team,period=period,group_name=group,key=key,name=name,value=value))
    got=select_statistics(SeasonData({'matches':matches,'statistics':pd.DataFrame(rows)},{})).sort_values('team_id')
    np.testing.assert_array_equal(got[list(features.SHOTS)],[[13,5],[7,2]])
    np.testing.assert_array_equal(got[[c.replace('team::','opponent::',1) for c in features.SHOTS]],[[7,2],[13,5]])
    rows.append(rows[0])
    with pytest.raises(ValueError,match='Duplicate'):select_statistics(SeasonData({'matches':matches,'statistics':pd.DataFrame(rows)},{}))

def long_store():
    events=[(i,f'2020-01-{i:02}',1 if i%2 else 2,2 if i%2 else 1,1,0,10,900 if i<8 else 901,i) for i in range(1,15)]
    events.append((99,'2020-01-13',1,3,2,0,11,902,1))
    h=history(events);m=sample().team_seasons
    extra=m.copy();extra.season_id=901;extra.entry_at=pd.Timestamp('2020-01-08',tz='UTC')
    other=m.copy();other.competition_id=11;other.season_id=902;other.entry_at=pd.Timestamp('2020-01-01',tz='UTC')
    for j,column in enumerate(features.SHOTS):
        h[column]=h.event_id.astype(float)*(j+1)
        h.loc[h.event_id.isin([4,7] if j==0 else [5,6,8]),column]=np.nan
        h[column.replace('team::','opponent::',1)]=h[column]
    return ComponentStore(h,pd.concat([m,extra,other],ignore_index=True))

def test_last_ten_missing_zero_history_cross_season_and_competition():
    store=long_store();config=replace(core.config(),round_keys=('competition_id','season_id','round'))
    target=store.schedule.loc[store.schedule.event_id.isin([1,14])]
    got=features.rolling_table(store,target,config).set_index('event_id')
    last=got.loc[14]
    # Native midnight cutoff admits events 1..13; choose 4..13, then remove NaNs.
    assert last.home_window_count==10 and last.home_cross_season_count==4
    assert last.home_total_shots_for_observed_count_10==8
    assert last.home_total_shots_for_mean_10==np.mean([5,6,8,9,10,11,12,13])
    assert last.home_shots_off_target_for_mean_10==2*np.mean([4,7,9,10,11,12,13])
    assert last.home_shots_off_target_for_observed_fraction_10==.7
    assert '99' not in last.home_window_ids.split(';') and '11/902/99' not in last.home_window_ids
    first=got.loc[1];assert first.home_window_count==0 and np.isnan(first.home_total_shots_for_mean_10)
    assert first.home_total_shots_for_observed_fraction_10==0

def test_cutoff_stat_release_result_delay_cache_and_future_invariance():
    store=shots_store();h=store.history;column=features.SHOTS[0]
    h['available_at::'+column]=pd.Timestamp('2020-01-18',tz='UTC')
    h['result_available_at']=h.kickoff_at
    h.loc[h.event_id.eq(2),'result_available_at']=pd.Timestamp('2020-02-01',tz='UTC')
    store=ComponentStore(h,store.team_seasons,schedule=store.schedule,phase_context=store.phase_context)
    config=cfg(store,16,'time_B/N','E_FOR');base=initialize(store,config)
    early=store.snapshot(pd.Timestamp('2020-01-15',tz='UTC'),config)
    late=store.snapshot(pd.Timestamp('2020-01-25',tz='UTC'),config)
    assert 2 not in early.edges.event_id.to_numpy()
    a=base.preprocessor.cached_edges(early,store).copy()
    base.preprocessor.cached_edges(late,store)
    np.testing.assert_array_equal(a,base.preprocessor.cached_edges(early,store))
    np.testing.assert_array_equal(a,base.preprocessor.edges(early).astype(np.float32))
    index=base.preprocessor.edge_encoded_columns.index(column+'__standardized')
    mask=base.preprocessor.edge_encoded_columns.index(column+'__missing')
    assert (a[:,index]==0).all() and (a[:,mask]==1).all()
    changed=h.copy();future=changed.kickoff_at.ge(early.cutoff)
    for name in (*features.SHOTS,*(c.replace('team::','opponent::',1) for c in features.SHOTS)):changed.loc[future,name]=999
    altered=ComponentStore(changed,store.team_seasons,schedule=store.schedule,phase_context=store.phase_context)
    b=base.preprocessor.cached_edges(altered.snapshot(early.issuance,config),altered)
    np.testing.assert_array_equal(a,b)
    target=store.schedule.loc[store.schedule.event_id.eq(5)]
    pd.testing.assert_frame_equal(features.rolling_table(store,target,config),features.rolling_table(altered,target,config))
    # Final export values unavailable to all fitting cutoffs must not fit scales.
    used,values=used_observations(store,store.schedule.iloc[:5],config)
    assert np.isnan(values[used,0]).all()
    used2,values2=used_observations(altered,altered.schedule.iloc[:5],config)
    np.testing.assert_array_equal(used,used2);np.testing.assert_array_equal(values,values2)
    s0=cfg(store,16,'time_B/N','S0');control=initialize(store,s0)
    changed=h.copy()
    for name in (*features.SHOTS,*(c.replace('team::','opponent::',1) for c in features.SHOTS)):changed[name]=123.
    changed['available_at::'+column]=pd.Timestamp('2040-01-01',tz='UTC')
    independent=ComponentStore(changed,store.team_seasons,schedule=store.schedule,phase_context=store.phase_context)
    original=control.preprocessor.native_tensors(store.snapshot(early.issuance,s0),'cpu',store)
    alternate=control.preprocessor.native_tensors(independent.snapshot(early.issuance,s0),'cpu',independent)
    for key in original:torch.testing.assert_close(original[key],alternate[key],rtol=0,atol=0)

def test_context_shuffle_alignment_and_cutoff_rejection():
    store=shots_store();config=cfg(store,16,'time_B/N','D_FOR10');base=context(store,[5,2,8])
    table=features.rolling_table(store,base.metadata,config)
    a=features.join_context(deepcopy(base),table,store,config)
    b=features.join_context(deepcopy(base),table.sample(frac=1,random_state=2),store,config)
    pd.testing.assert_frame_equal(a.X,b.X);assert a.X.index.equals(base.X.index)
    wrong=table.copy();wrong.cutoff_at+=pd.Timedelta(hours=1)
    with pytest.raises(ValueError,match='cutoff'):features.join_context(deepcopy(base),wrong,store,config)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('width',[16,32])
@pytest.mark.parametrize('recipe',core.RECIPES)
@pytest.mark.parametrize('shot',['E_FOR','D_FOR10'])
def test_named_mapping_initial_forward_gradients_resume_and_reload(device,width,recipe,shot,tmp_path):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    store=shots_store();s0=cfg(store,width,recipe,'S0');prepare_determinism(s0,device)
    baseline=initialize(store,s0,device);config=cfg(store,width,recipe,shot)
    pre=GraphPreprocessor(config);pre.leagues=deepcopy(baseline.preprocessor.leagues)
    pre.edge_scale=deepcopy(baseline.preprocessor.edge_scale);pre.fixture_scale=deepcopy(baseline.preprocessor.fixture_scale)
    if shot=='E_FOR':pre.edge_scale=extend(pre.edge_scale,MaskedScale().fit(features.available_values(store.history,pd.Timestamp.max.tz_localize('UTC'))))
    else:pre.fixture_scale=extend(pre.fixture_scale,MaskedScale().fit(features.rolling_table(store,store.schedule.iloc[[2,3,4]],config)[list(features.FIXTURE_COLUMNS)]))
    candidate=initialize(store,config,device,pre)
    initial=mapped_initial(baseline.model.state_dict(),baseline.preprocessor,candidate.preprocessor)
    candidate.model.load_state_dict(initial)
    assert len(set(pre.edge_encoded_columns))==pre.edge_dim
    assert len(set(pre.fixture_encoded_columns))==pre.fixture_dim
    assert not any('opponent::' in c for c in pre.edge_encoded_columns if 'Shots' in c or 'shots' in c)
    for position in range(len(baseline.train_groups)):
        a=baseline.train_groups[position];b=candidate.train_groups[position]
        for key in ('receiver','sender','log_weight','gate'):torch.testing.assert_close(a[1][key],b[1][key],atol=0,rtol=0)
        for i,name in enumerate(baseline.preprocessor.edge_encoded_columns):torch.testing.assert_close(a[1]['x'][:,i],b[1]['x'][:,pre.edge_encoded_columns.index(name)],atol=0,rtol=0)
        for i,name in enumerate(baseline.preprocessor.fixture_encoded_columns):torch.testing.assert_close(a[-1][:,i],b[-1][:,pre.fixture_encoded_columns.index(name)],atol=0,rtol=0)
        actual=candidate.model(*b[1:],return_goals=True);expected=baseline.model(*a[1:],return_goals=True)
        for x,y in zip(actual,expected):torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-6)
        loss=actual[0].square().sum()+actual[1].sum();loss.backward()
    if shot=='E_FOR':
        columns=[i for i,name in enumerate(pre.edge_encoded_columns) if name not in baseline.preprocessor.edge_encoded_columns]
        for layer in candidate.model.layers:
            for parameter in (layer.e.weight,layer.u.weight):assert torch.isfinite(parameter.grad).all() and parameter.grad[:,columns].abs().sum()>0
    else:
        columns=[4*width+i for i,name in enumerate(pre.fixture_encoded_columns) if name not in baseline.preprocessor.fixture_encoded_columns]
        for parameter in (candidate.model.head[0].weight,candidate.model.goal_head.weight):assert torch.isfinite(parameter.grad).all() and parameter.grad[:,columns].abs().sum()>0
    before=candidate.model(*candidate.train_groups[-1][1:]).detach().clone();candidate.step()
    after=candidate.model(*candidate.train_groups[-1][1:]).detach();assert not torch.equal(before,after)
    if recipe.startswith('time_B'):
        assert all(p.grad is None and p not in candidate.optimizer.state for p in candidate.model.goal_head.parameters())
    saved=capture_backend(candidate);expected=candidate.step()
    restored=initialize(store,config,device,pre);restore_backend(restored,saved);actual=restored.step()
    assert expected==actual
    for name,value in candidate.model.state_dict().items():torch.testing.assert_close(value,restored.model.state_dict()[name],atol=0,rtol=0)
    adapter=TemporalGraphAdapter(config,store,control=TrainingControl(max_steps=2),device=device)
    adapter.backend_=candidate;adapter.training_history_=pd.DataFrame();adapter.training_summary_={}
    serializer=TemporalGraphSerializer(store,device=device);serializer.save(adapter,tmp_path)
    loaded=serializer.load(tmp_path);query=ctx(store,config,[8],fit=False)
    for key,expected in adapter.predict(query).items():pd.testing.assert_frame_equal(expected,loaded.predict(query)[key],check_exact=True)
    pd.testing.assert_frame_equal(adapter.predict_goals(query),loaded.predict_goals(query),check_exact=True)
    with pytest.raises(ValueError):loaded.predict(ctx(store,config,[2],fit=False))

def test_metric_orientation_and_paired_interaction():
    p=np.array([[.7,.2,.1],[.2,.5,.3],[.1,.3,.6]]);y=np.arange(3)
    expected=.5*np.array([.3**2+.1**2,.2**2+.3**2,.1**2+.4**2])
    np.testing.assert_allclose(metrics.rps(p,y),expected,atol=1e-15)
    losses=metrics.base.outcome_rows(p,y)
    np.testing.assert_allclose(losses['log_loss'],losses['draw_log_loss']+losses['winner_contribution'],atol=1e-15)
    np.testing.assert_allclose(losses['draw_log_loss'],-np.log([.8,.5,.7]))
    pair=next(c for c in declared() if c['kind']=='width_shots_interaction')
    values=dict(zip(pair['terms'],[1.,1.2,.9,1.0]))
    assert sum(pair['terms'][k]*v for k,v in values.items())==pytest.approx(-.1)

def test_score_seeds_separately_and_pool_folds_before_macro(monkeypatch):
    from gat_capacity_shots_for import analysis
    monkeypatch.setattr(analysis,'MODELS',('test',))
    models={};probabilities=[[.7,.2,.1],[.5,.3,.2],[.3,.4,.3]]
    for fold,repeats in [('fold_1',1),('fold_2',2)]:
        models[fold,'test']=[]
        for seed,p in enumerate(probabilities):
            frame=pd.DataFrame({'competition_id':np.repeat(np.arange(13),3*repeats),'y':np.tile(np.arange(3),13*repeats)})
            frame[metrics.P_COLUMNS]=np.tile(p,(len(frame),1));frame[metrics.C_COLUMNS]=frame[metrics.P_COLUMNS].to_numpy()
            models[fold,'test'].append(frame)
    scored=analysis.score_models(models,'outer')
    result=scored.query("fold=='combined' and aggregation=='micro' and view=='raw'")
    expected=np.mean([-np.log(np.asarray(p)).mean() for p in probabilities])
    assert result.log_loss.mean()==pytest.approx(expected)
    ensemble=-np.log(np.mean(probabilities,axis=0)).mean()
    assert not np.isclose(result.log_loss.mean(),ensemble)
    assert result['count'].eq(117).all()

def test_paired_learning_curves_stop_at_common_observed_updates():
    from gat_capacity_shots_for.reporting import paired_curves
    curves=[]
    for job in core.matrix():
        n=3 if job['embedding_dim']==16 else 5
        frame=pd.DataFrame({'step':np.arange(1,n+1),'train_loss':1.,core.MONITOR:1.1,'all13_inner_raw_rps_micro':.2})
        curves.append((job,frame))
    result=paired_curves(curves)
    assert result[result.contrast.str.contains('d16')].step.max()==3
    assert (result[['train_ce','inner_ce','inner_rps']]==0).all().all()

def test_reporting_goal_rmse_is_curiosity_and_not_selection():
    from gat_capacity_shots_for import reporting
    content=Path(reporting.__file__).read_text()
    assert 'Goal RMSE is a curiosity only' in content
    assert 'used_for_model_evaluation=False,used_for_selection=False' in content
    assert 'rmse' not in Path(selection.__file__).read_text().lower()
