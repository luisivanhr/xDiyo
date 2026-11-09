"""Exercise the complete new report on synthetic data before outer access."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples'))
from gat_corners_propagation import core,metrics,analysis,reporting

def test_complete_corners_report_with_all_six_paired_contrasts(tmp_path,monkeypatch):
    models={};contexts=[];jobs=core.matrix();competitions=list(range(1,14))
    parent=tmp_path/'reference';monkeypatch.setattr(core,'BASELINE_PARENT',parent)
    for f,fold in enumerate(core.FOLDS):
        league=np.repeat(competitions,3*(f+1));y=np.tile(np.arange(3),13*(f+1))
        for m,name in enumerate(analysis.MODELS):
            entries=[]
            for seed in range(3):
                shift=.001*m+.003*seed+.002*f;prob=np.tile([.4+shift,.25,.35-shift],(len(y),1))
                frame=pd.DataFrame(dict(competition_id=league,season_id=100+f,event_id=np.arange(len(y)),home_id=1,away_id=2,
                    round_stage='regular',round=np.tile(np.arange(3),13*(f+1)),issuance_at=pd.Timestamp('2024-01-01',tz='UTC'),
                    y=y,fold=fold,goals_for=np.where(y==0,3,1),goals_against=np.where(y==2,3,1)))
                frame[metrics.P_COLUMNS]=prob;frame[metrics.C_COLUMNS]=prob
                for view in ('raw','calibrated'):
                    for key,value in metrics.base.outcome_rows(prob,y).items():frame[f'{view}_{key}']=value
                metrics.add_rps(frame)
                if name.startswith('time_C/'):
                    frame['lambda_home']=1.5+shift;frame['lambda_away']=1.2+shift;frame['goals_home']=frame.goals_for;frame['goals_away']=frame.goals_against
                entries.append(frame)
            models[fold,name]=entries
        frame=models[fold,core.CELL_TIES[0]][0]
        feature=frame[list(core.MATCH_KEYS)].copy();feature['countdown']=np.linspace(1,0,len(frame))
        feature['home_rank_1']=.5;feature['away_rank_1']=.5;contexts.append(feature)
        folder=tmp_path/'shared/bootstrap'/fold;folder.mkdir(parents=True)
        np.save(folder/'fixture_week.npy',np.tile(np.arange(3),len(frame)//3))
        for length in (2,4,8):np.save(folder/f'blocks_{length}.npy',np.array([[1,1,1],[2,1,1],[1,2,1],[1,1,2]]))
        for league,part in frame.groupby('competition_id'):
            folder=parent/'shared/baselines'/fold/f'goal_mean_{league}';folder.mkdir(parents=True)
            part=part.copy();part['lambda_home']=1.5;part['lambda_away']=1.2;part['goals_home']=part.goals_for;part['goals_away']=part.goals_against
            for split in ('fit','inner','outer'):part.to_parquet(folder/f'{split}_predictions.parquet')
    folder=tmp_path/'shared/features';folder.mkdir();pd.concat(contexts).to_parquet(folder/'phase_context.parquet')
    folder=tmp_path/'00_preparation';folder.mkdir();(folder/'rank_correction.json').write_text(json.dumps(dict(changed_rows=745)))
    for stage in core.STAGES.values():(tmp_path/stage).mkdir()
    protocol=dict(competitions=competitions,matrix=jobs);(tmp_path/'PROTOCOL.json').write_text(json.dumps(protocol))
    decision=dict(selected={f:core.CELL_TIES[0] for f in core.FOLDS},scores={f:{c:1. for c in core.CELL_TIES} for f in core.FOLDS},working_recommendation=core.CELL_TIES[0],restricted={f:{r:f'{r}/d32/E_FOR/REF' for r in core.RECIPES} for f in core.FOLDS})
    (tmp_path/'SELECTION.json').write_text(json.dumps(decision));curves=[];resources=[]
    for job in jobs:
        curve=pd.DataFrame({'step':[1,2,3],'train_loss':[1.1,1.05,1.],core.MONITOR:[1.09,1.04,1.03],
            'all13_inner_raw_rps_micro':[.22,.21,.2],'train_goal_loss':[2.2,2.1,2.],'validation_goal_loss':[2.3,2.2,2.1],
            'train_regularization':[.02,.019,.018],'validation_regularization':[.02,.019,.018]})
        curves.append((job,curve));resources.append(dict(**job,cap_hit=False,reserved_gib=1.2,selected_update=2,completed_updates=3,parameters=35000,raw_inner_ce=1.,fit_seconds=10.,new_fit_seconds=0. if job['reused'] else 10.,warm_update_seconds=1.,rss_gib=1.,allocated_gib=1.))
    monkeypatch.setattr(reporting,'collect',lambda run:(protocol,decision,pd.DataFrame(resources),curves))
    monkeypatch.setattr(analysis,'load_models',lambda run,phase:models)
    reporting.report(tmp_path)
    result=json.loads((tmp_path/'REPORT.json').read_text());assert result['new_fits']==36 and result['reused']==18
    assert result['goal_rmse']['purpose']=='curiosity_only' and not result['goal_rmse']['used_for_selection']
    assert (tmp_path/'REPORT.html').stat().st_size>10000
    for stage in (*core.STAGES.values(),'04_comparisons'):assert (tmp_path/stage/'REPORT.html').stat().st_size>1000
    intervals=pd.read_csv(tmp_path/'04_comparisons/paired_intervals.csv');assert len(intervals)==648 and intervals.contrast.nunique()==6
    seeds=pd.read_csv(tmp_path/'04_comparisons/paired_seed_differences.csv').groupby(['contrast','fold','view','aggregation']).mean(numeric_only=True)
    for row in intervals.itertuples():np.testing.assert_allclose(row.difference,seeds.loc[(row.contrast,row.fold,row.view,row.aggregation),row.metric],atol=1e-13)
    goal=pd.read_csv(tmp_path/'04_comparisons/goal_scores_mean.csv')
    assert set(goal.model)=={c for c in core.CELL_TIES if c.startswith('time_C/')}|{'fitting_goal_mean'}
    for name in [c for c in core.CELL_TIES if c.startswith('time_C/')]:
        expected=[]
        for seed in range(3):
            errors=np.concatenate([(models[f,name][seed].lambda_home-models[f,name][seed].goals_home)**2 for f in core.FOLDS])
            expected.append(np.sqrt(errors.mean()))
        rows=goal[(goal.model==name)&(goal.fold=='combined')&(goal.aggregation=='micro')]
        np.testing.assert_allclose(rows.home_rmse,np.mean(expected),atol=1e-13)

    html=(tmp_path/'REPORT.html').read_text(encoding='utf-8')
    assert 'data:image/svg+xml;base64,' in html
    assert 'REF − PRIOR' in html and 'COR_FA − REF' in html
    assert 'Goal RMSE is a curiosity only' in html
    assert 'Retrospective outer leaders' in html and 'inner choice' in html
    assert '<details>' in html
    assert len(list((tmp_path/'04_comparisons/plots').glob('*.svg')))==19


def test_metric_order_seed_reduction_and_common_curves(monkeypatch):
    from gat_corners_propagation.contrasts import declared
    p=np.array([[.7,.2,.1],[.2,.5,.3],[.1,.3,.6]]);y=np.arange(3)
    np.testing.assert_allclose(metrics.rps(p,y),.5*np.array([.3**2+.1**2,.2**2+.3**2,.1**2+.4**2]))
    loss=metrics.base.outcome_rows(p,y)
    np.testing.assert_allclose(loss.log_loss,loss.draw_log_loss+loss.winner_contribution)
    curves=[]
    for job in core.matrix():
        n=3 if job['condition']=='COR_FA' else 5
        curves.append((job,pd.DataFrame({'step':np.arange(1,n+1),'train_loss':1.,core.MONITOR:1.1,'all13_inner_raw_rps_micro':.2})))
    result=reporting.paired_curves(curves)
    assert result[result.contrast.str.contains('corners_added')].step.max()==3
    assert result[result.contrast.str.contains('updated_sender_added')].step.max()==5
    assert (result[['train_ce','inner_ce','inner_rps']]==0).all().all()
    monkeypatch.setattr(analysis,'MODELS',('toy',));models={};probabilities=[[.7,.2,.1],[.5,.3,.2],[.3,.4,.3]]
    for fold,repeats in [('fold_1',1),('fold_2',2)]:
        models[fold,'toy']=[]
        for probability in probabilities:
            frame=pd.DataFrame({'competition_id':np.repeat(np.arange(13),3*repeats),'y':np.tile(np.arange(3),13*repeats)})
            frame[metrics.P_COLUMNS]=np.tile(probability,(len(frame),1));frame[metrics.C_COLUMNS]=frame[metrics.P_COLUMNS].to_numpy()
            models[fold,'toy'].append(frame)
    got=analysis.score_models(models,'outer').query("fold=='combined' and view=='raw' and aggregation=='micro'")
    np.testing.assert_allclose(got.log_loss.mean(),np.mean([-np.log(p).mean() for p in probabilities]))
    assert not np.isclose(got.log_loss.mean(),-np.log(np.mean(probabilities,axis=0)).mean())
    assert got['count'].eq(117).all()
