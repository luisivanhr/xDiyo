"""Independent scoring/mixture checks before the outer reporting gate opens."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson
from examples.gat_phase_form_rank import analysis,core,metrics,diagnostics,reporting
from examples.gat_phase_form_rank.contrasts import declared


def toy_models():
    models={}
    for fold_index,fold in enumerate(core.FOLDS):
        # Each league contains every class, with unequal fold sizes.
        league=np.repeat(np.arange(1,14),3*(fold_index+1));y=np.tile(np.arange(3),13*(fold_index+1))
        for model_index,name in enumerate(analysis.MODELS):
            entries=[]
            for seed_index in range(1 if name.endswith('logistic') or name=='league_frequency' else 3):
                shift=.001*model_index+.003*seed_index+.002*fold_index
                prob=np.tile([.4+shift,.25,.35-shift],(len(y),1))
                frame=pd.DataFrame(dict(competition_id=league,season_id=fold_index+100,event_id=np.arange(len(y)),
                    home_id=1,away_id=2,round_stage='regular',round=np.tile(np.arange(3),13*(fold_index+1)),
                    issuance_at=pd.Timestamp('2024-01-01',tz='UTC'),y=y,fold=fold,
                    goals_for=np.where(y==0,3,1),goals_against=np.where(y==2,3,1)))
                frame[metrics.P_COLUMNS]=prob;frame[metrics.C_COLUMNS]=prob
                for view in ('raw','calibrated'):
                    for key,value in metrics.base.outcome_rows(prob,y).items():frame[f'{view}_{key}']=value
                metrics.add_rps(frame);entries.append(frame)
                if '_C/' in name:
                    frame['lambda_home']=1.5+shift;frame['lambda_away']=1.2+shift
                    frame['goals_home']=frame.goals_for;frame['goals_away']=frame.goals_against
            models[fold,name]=entries
    return models


def test_seed_scoring_and_fixed_mixture_are_not_ensembling():
    models=toy_models();scored=analysis.score_models(models,'outer')
    row=scored[(scored.model=='time_B/N')&(scored.fold=='combined')&(scored.aggregation=='micro')&(scored.view=='raw')]
    expected=[]
    for seed in range(3):
        frames=[models[fold,'time_B/N'][seed] for fold in core.FOLDS]
        expected.append(np.concatenate([f.raw_log_loss for f in frames]).mean())
    np.testing.assert_allclose(row.log_loss,expected,rtol=1e-14,atol=1e-14)
    assert not np.isclose(np.mean(expected),metrics.scores(pd.concat([models[f,'time_B/N'][0] for f in core.FOLDS]))['log_loss'],atol=1e-9)
    for r in row.itertuples():
        assert r.count==117
        np.testing.assert_allclose(r.log_loss,r.draw_log_loss+r.winner_contribution,atol=1e-14)
        np.testing.assert_allclose(r.winner_contribution,r.non_draw_fraction*r.conditional_winner_log_loss,atol=1e-14)


def test_calendar_resample_matches_explicit_fixture_multiplicities():
    losses=np.array([1.,2.,4.,8.,3.,5.,7.]);leagues=np.array([1,1,2,2,1,2,2]);week=np.array([0,1,0,1,2,2,2])
    weights=np.array([[1,2,1],[3,1,2],[2,2,2]])
    point,sample,count=analysis.stratum_samples(losses,leagues,week,weights,[1,2])
    assert count.tolist()==[3,4]
    for j,league in enumerate((1,2)):
        keep=leagues==league
        assert point[j]==losses[keep].mean()
        for i,multiplicity in enumerate(weights):
            oracle=np.repeat(losses[keep],multiplicity[week[keep]]).mean()
            np.testing.assert_allclose(sample[i,j],oracle,atol=1e-14)
    second=(point+1,sample+1,count*2)
    p,s,c=analysis.combine_strata((point,second[0]),(sample,second[1]),(count,second[2]))
    np.testing.assert_allclose(p,point+2/3);np.testing.assert_allclose(s,sample+2/3)
    np.testing.assert_array_equal(c,count*3)


def test_all_predeclared_intervals_reconcile_scored_seed_differences(tmp_path):
    models=toy_models();(tmp_path/'05_comparisons').mkdir()
    (tmp_path/'PROTOCOL.json').write_text(json.dumps(dict(competitions=list(range(1,14)))))
    for fold in core.FOLDS:
        folder=tmp_path/'shared/bootstrap'/fold;folder.mkdir(parents=True)
        frame=models[fold,'time_B/N'][0]
        # Keep every league in every synthetic resample; varied multiplicities.
        week=np.tile(np.arange(3),len(frame)//3);np.save(folder/'fixture_week.npy',week)
        for size in (2,4,8):np.save(folder/f'blocks_{size}.npy',np.array([[1,1,1],[2,1,1],[1,2,1],[1,1,2]]))
    result=analysis.paired_intervals(tmp_path,models)
    assert len(result)==5760 and len(result.contrast.unique())==75
    assert set(result.loc[result.metric.eq('draw_log_loss'),'contrast'])=={v['label'] for v in declared() if 'draw_log_loss' in v['metrics']}
    scores=analysis.score_models(models,'outer')
    paired=analysis.paired_details(tmp_path,models,scores)
    means=paired.groupby(['contrast','fold','view','aggregation']).mean(numeric_only=True)
    for row in result.itertuples():
        np.testing.assert_allclose(row.difference,means.loc[(row.contrast,row.fold,row.view,row.aggregation),row.metric],atol=1e-13)
    fixture=pd.read_parquet(tmp_path/'05_comparisons/per_fixture_differences.parquet')
    assert len(fixture)==75*117*2


def test_phase_boundary_and_full_marginal_goal_oracle():
    assert diagnostics.phase_groups([1,2/3,1/3,0,np.nan]).tolist()==['early','middle','late','late','unsupported']
    rates=np.array([[.2,1.5],[3.,.7],[2.,1.]])
    counts=np.array([[0,1],[3,1],[4,0]])
    frame=pd.DataFrame(np.column_stack((rates,counts)),columns=['lambda_home','lambda_away','goals_home','goals_away'])
    score=diagnostics.goal_score(frame)
    np.testing.assert_allclose(score['full_marginal_poisson_nll'],-poisson.logpmf(counts,rates).sum(1).mean(),atol=1e-14)
    np.testing.assert_allclose(score['home_mae'],np.abs(rates[:,0]-counts[:,0]).mean(),atol=1e-14)
    np.testing.assert_allclose(score['home_rmse'],math.sqrt((.2**2+0.+(-2.)**2)/3),atol=1e-14)
    np.testing.assert_allclose(score['away_rmse'],math.sqrt((.5**2+(-.3)**2+1.)/3),atol=1e-14)
    assert score['home_rate_q100']==3 and score['away_rate_q00']==.7
    _,cal=diagnostics.calibration_rows(frame,{'model':'C'})
    assert sum(r['count'] for r in cal if r['side']=='home')==3


def test_paired_curves_stop_at_actual_common_updates():
    curves=[]
    for job in core.matrix():
        n=3 if job['family'].endswith('_B') else 2
        curve=pd.DataFrame(dict(step=np.arange(1,n+1),train_loss=np.arange(n)/10+1,
            all13_inner_raw_hda_ce_micro=np.arange(n)/20+1,all13_inner_raw_rps_micro=np.arange(n)/100+.2))
        curves.append((job,curve))
    result=reporting.paired_curves(curves)
    pair=result.loc[result.contrast.eq('time_C/N - time_B/N')]
    assert len(pair)==12 and pair.step.max()==2
    assert (pair[['train_ce','inner_ce','inner_rps']]==0).all().all()


def test_reporting_gate_rejects_unverified_or_changed_sources(tmp_path,monkeypatch):
    monkeypatch.setattr(core,'ROOT',tmp_path)
    with pytest.raises(FileNotFoundError):core.verify_reporting_gate(tmp_path)
    (tmp_path/'PROTOCOL.json').write_text('{}');(tmp_path/'code.py').write_text('x=1')
    (tmp_path/'tests.log').write_text('6 passed')
    gate=dict(protocol_sha256=core.digest(tmp_path/'PROTOCOL.json'),sources={'code.py':core.digest(tmp_path/'code.py')},
        tests_passed=True,test_log='tests.log',test_log_sha256=core.digest(tmp_path/'tests.log'))
    (tmp_path/'REPORTING_FREEZE.json').write_text(json.dumps(gate))
    assert core.verify_reporting_gate(tmp_path)==gate
    (tmp_path/'code.py').write_text('x=2')
    with pytest.raises(ValueError,match='source changed'):core.verify_reporting_gate(tmp_path)


def test_complete_report_on_synthetic_predictions(tmp_path,monkeypatch):
    """Exercise every stage renderer and diagnostic without real outer predictions."""
    models=toy_models();competitions=list(range(1,14));jobs=core.matrix()
    protocol=dict(competitions=competitions,matrix=jobs)
    (tmp_path/'PROTOCOL.json').write_text(json.dumps(protocol))
    features=[];native=[]
    for fold_index,fold in enumerate(core.FOLDS):
        frame=models[fold,'time_B/N'][0]
        folder=tmp_path/'shared/populations';folder.mkdir(parents=True,exist_ok=True)
        for split in ('fit','inner','outer'):frame.to_parquet(folder/f'{fold}_{split}.parquet')
        feature=frame[list(core.MATCH_KEYS)].copy();feature['countdown']=np.linspace(1,0,len(frame))
        for w in (1,5,10,20):
            for side in ('home','away'):feature[f'{side}_rank_{w}']=np.linspace(0,1,len(frame))
        features.append(feature)
        for row in frame.itertuples():
            for side in ('home','away'):
                for w in (1,5,10,20):native.append(dict(competition_id=row.competition_id,season_id=row.season_id,event_id=row.event_id,
                    side=side,window=w,cutoff_at=row.issuance_at,effective_count=1,gate_open=True,
                    source_league=str(row.competition_id),source_season=str(row.season_id)))
        base=tmp_path/'shared/bootstrap'/fold;base.mkdir(parents=True)
        np.save(base/'fixture_week.npy',np.tile(np.arange(3),len(frame)//3))
        for length in (2,4,8):np.save(base/f'blocks_{length}.npy',np.ones((4,3)))
        for league,part in frame.groupby('competition_id'):
            dest=tmp_path/f'shared/baselines/{fold}/goal_mean_{league}';dest.mkdir(parents=True)
            part=part.copy();part['lambda_home']=1.5;part['lambda_away']=1.2
            part['goals_home']=part.goals_for;part['goals_away']=part.goals_against
            for split in ('fit','inner','outer'):part.to_parquet(dest/f'{split}_predictions.parquet')
    folder=tmp_path/'shared/features';folder.mkdir()
    pd.concat(features).to_parquet(folder/'phase_context.parquet')
    pd.DataFrame(native).to_parquet(folder/'rank_diagnostics.parquet')
    chosen=dict(selected=dict(fold_1='time_C/DE1',fold_2='time_B/N'),working_recommendation='time_B/N',
        scores={f:{c:1+i/1000 for i,c in enumerate(core.CELL_TIES)} for f in core.FOLDS},
        restricted={f:dict(B_only='time_B/N',C_only='time_C/N',time='time_B/N',snapshot='snapshot_B/N') for f in core.FOLDS})
    (tmp_path/'SELECTION.json').write_text(json.dumps(chosen))
    resources=[];curves=[]
    for job in jobs:
        curve=pd.DataFrame(dict(step=[1,2,3],train_loss=[1.1,1.05,1.0],all13_inner_raw_hda_ce_micro=[1.09,1.04,1.03],
            all13_inner_raw_rps_micro=[.22,.21,.20],train_goal_loss=[2.2,2.1,2.0],validation_goal_loss=[2.3,2.2,2.1]))
        curves.append((job,curve));resources.append(dict(**job,selected_update=2,completed_updates=3,parameters=35000,
            raw_inner_ce=1.,fit_seconds=10.,rss_gib=1.,allocated_gib=1.,attempts=1))
    monkeypatch.setattr(reporting,'collect',lambda run:(protocol,chosen,pd.DataFrame(resources),curves,[{'job':j} for j in jobs]))
    monkeypatch.setattr(analysis,'load_models',lambda run,phase:models)
    monkeypatch.setattr(reporting.selection,'verify_window_gate',lambda run:dict(selected=dict(fold_1=1,fold_2=10)))
    reporting.report(tmp_path)
    assert (tmp_path/'summary.html').stat().st_size>10000
    report=json.loads((tmp_path/'REPORT.json').read_text())
    assert report['fits']==156
    assert report['goal_rmse']['purpose']=='curiosity_only'
    assert report['goal_rmse']['used_for_model_evaluation'] is False
    assert report['goal_rmse']['used_for_selection'] is False
    for extension in ('md','html'):
        rendered=(tmp_path/f'summary.{extension}').read_text(encoding='utf-8')
        assert 'Side note: goal RMSE (curiosity only)' in rendered
        assert 'do not contribute to model evaluation, checkpoint selection, model rankings or success criteria' in rendered
        assert 'home_rmse' in rendered and 'away_rmse' in rendered
    for stage in ('00_controls','01_countdown','02_rank_windows','03_rank_placement','04_combined','05_comparisons'):
        assert (tmp_path/stage/'report.html').is_file()
    goal=pd.read_csv(tmp_path/'05_comparisons/goal_scores_mean.csv')
    assert set(goal.model)=={c for c in core.CELL_TIES if '_C/' in c}|{'fitting_goal_mean'}
    by_seed=pd.read_csv(tmp_path/'05_comparisons/goal_scores_by_seed.csv')
    # Independent scalar oracle covers unequal fold sizes and separately scored seeds.
    for name in [c for c in core.CELL_TIES if '_C/' in c]+['fitting_goal_mean']:
        for side,target in [('home','goals_for'),('away','goals_against')]:
            expected=[]
            for index,seed in enumerate(core.SEEDS if name!='fitting_goal_mean' else [0]):
                errors=[]
                for fold in core.FOLDS:
                    frame=models[fold,name if name!='fitting_goal_mean' else 'time_B/N'][index]
                    rate=frame[f'lambda_{side}'] if name!='fitting_goal_mean' else [1.5 if side=='home' else 1.2]*len(frame)
                    errors.extend((float(a)-float(b))**2 for a,b in zip(rate,frame[target]))
                value=math.sqrt(math.fsum(errors)/len(errors));expected.append(value)
                rows=by_seed[(by_seed.model==name)&(by_seed.fold=='combined')&(by_seed.aggregation=='micro')&(by_seed.seed==seed)]
                assert set(rows.split)=={'fit','inner','outer'}
                np.testing.assert_allclose(rows[f'{side}_rmse'],value,rtol=1e-13,atol=1e-14)
            rows=goal[(goal.model==name)&(goal.fold=='combined')&(goal.aggregation=='micro')]
            np.testing.assert_allclose(rows[f'{side}_rmse'],math.fsum(expected)/len(expected),rtol=1e-13,atol=1e-14)
    assert pd.read_csv(tmp_path/'05_comparisons/paired_intervals.csv').shape[0]==5760
