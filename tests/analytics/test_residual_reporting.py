"""Synthetic end-to-end report rehearsal; never reads new outer predictions."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples'))
from gat_speed_residuals import core,metrics,analysis,reporting,diagnostics,selection
from gat_speed_residuals.contrasts import declared


def test_matrix_ties_and_complete_seed_requirement():
    jobs=core.matrix();assert len(jobs)==72 and sum(j['reused'] for j in jobs)==18
    assert len({(j['recipe'],j['condition'],j['fold'],j['seed']) for j in jobs})==72
    records=[dict(job=j,selection_score=1.) for j in jobs]
    assert selection.choose(records,'fold_1')[0]=='time_B/N/R_NONE'
    assert selection.choose(records,'fold_1',[f'time_C/E1/{c}' for c in ('R_LAST','R_EWMA5','R_EDGE')])[0]=='time_C/E1/R_LAST'
    with pytest.raises(ValueError):selection.choose(records[:-1],'fold_2')
    assert len(declared())==18 and sum(p['kind']=='primary' for p in declared())==9


def test_complete_synthetic_report_seed_means_pooled_rmse_and_all_intervals(tmp_path,monkeypatch):
    original_save=reporting.visuals.save
    def synthetic_save(root,name,fig):
        fig.text(.5,.005,'SYNTHETIC REPORT REHEARSAL — not experiment results',ha='center',color='#9a2541',fontsize=9)
        return original_save(root,name,fig)
    monkeypatch.setattr(reporting.visuals,'save',synthetic_save)
    models={};jobs=core.matrix();competitions=list(range(1,14));monkeypatch.setattr(core,'PARENT',tmp_path)
    for f,fold in enumerate(core.FOLDS):
        leagues=np.repeat(competitions,3*(f+1));y=np.tile(np.arange(3),13*(f+1))
        for m,name in enumerate(analysis.MODELS):
            entries=[]
            for seed in range(3):
                shift=.001*m+.003*seed+.002*f;prob=np.tile([.4+shift,.25,.35-shift],(len(y),1))
                frame=pd.DataFrame(dict(competition_id=leagues,season_id=100+f,event_id=np.arange(len(y)),home_id=1,away_id=2,
                    round_stage='regular',round=np.tile(np.arange(3),13*(f+1)),issuance_at=pd.Timestamp('2024-01-01',tz='UTC'),
                    y=y,fold=fold,goals_for=np.where(y==0,3,1),goals_against=np.where(y==2,3,1)))
                frame[metrics.P_COLUMNS]=prob
                for k,value in metrics.base.outcome_rows(prob,y).items():frame[f'raw_{k}']=value
                metrics.add_rps(frame)
                if name.startswith('time_C/'):
                    frame['lambda_home']=1.5+shift;frame['lambda_away']=1.2+shift;frame['goals_home']=frame.goals_for;frame['goals_away']=frame.goals_against
                entries.append(frame)
            models[fold,name]=entries
        folder=tmp_path/'shared/bootstrap'/fold;folder.mkdir(parents=True)
        np.save(folder/'fixture_week.npy',np.tile(np.arange(3),len(y)//3))
        for length in (2,4,8):np.save(folder/f'blocks_{length}.npy',np.array([[1,1,1],[2,1,1],[1,2,1],[1,1,2]]))
    protocol=dict(competitions=competitions,matrix=jobs);(tmp_path/'PROTOCOL.json').write_text(json.dumps(protocol))
    decision=dict(selected={f:core.CELL_TIES[0] for f in core.FOLDS},restricted={f:{r:f'{r}/R_NONE' for r in core.RECIPES} for f in core.FOLDS})
    curves=[];resources=[];coverage=[];distributions=[];latencies=[];projections=[]
    for job in jobs:
        curve=pd.DataFrame({'step':[1,2,3],'train_loss':[1.1,1.05,1.],'post_update_train_ce':[1.1,1.05,1.],core.MONITOR:[1.09,1.04,1.03],
            'all13_inner_raw_rps_micro':[.22,.21,.2],'train_goal_loss':[2.2,2.1,2.],'post_update_train_goal_loss':[2.2,2.1,2.]})
        curves.append((job,curve));resources.append(dict(**job,selected_update=2,completed_updates=3,parameters=35000,raw_inner_ce=1.,fit_seconds=10.,
            warm_update_seconds=1.,rss_gib=1.,allocated_gib=1.,preparation_seconds=.2,reserved_gib=1.,reload_and_cold_prefix_seconds=.3,
            gradient_pass_seconds=.5,required_post_update_filter_seconds=.2,inner_scoring_seconds=.1))
        if job['reused']:continue
        coverage.append(dict(**job,phase='outer',home_cold=0,away_cold=0,mean_home_support=20.,mean_away_support=20.,median_home_gap_days=7.,median_away_gap_days=7.,delayed_insertions=1))
        for coordinate in ('home_win_residual','home_draw_residual','away_win_residual','away_draw_residual'):
            distributions.append(dict(**job,coordinate=coordinate,q01=-.8,q25=-.3,q50=.1,q75=.4,q99=.9))
        latencies.append(dict(**job,phase='outer',component='initialized_state_forecast_seconds',median=.01))
    monkeypatch.setattr(reporting,'collect',lambda run:(protocol,decision,pd.DataFrame(resources),curves))
    monkeypatch.setattr(analysis,'load_models',lambda run,phase:models)
    monkeypatch.setattr(diagnostics,'residual_rows',lambda run,jobs:[pd.DataFrame(x) for x in (coverage,distributions,latencies,projections)])
    monkeypatch.setattr(core,'populations',lambda run,fold:{phase:models[fold,core.CELL_TIES[0]][0] for phase in ('fit','inner','outer')})
    monkeypatch.setattr(reporting,'speed_report',lambda run:None)
    (tmp_path/'00_speedup').mkdir();(tmp_path/'00_speedup/accepted_changes.json').write_text(json.dumps(dict(measured_speedup=1.2)))
    (tmp_path/'checks').mkdir();(tmp_path/'checks/CORRECTNESS.json').write_text(json.dumps(dict(real_population_jobs=10)))
    reporting.report(tmp_path)
    for file in tmp_path.rglob('REPORT.html'):
        text=file.read_text(encoding='utf-8');file.write_text(text.replace('<main>','<main><p><strong>SYNTHETIC REPORT REHEARSAL — not experiment results</strong></p>',1),encoding='utf-8')
    intervals=pd.read_csv(tmp_path/'05_comparisons/paired_intervals.csv');assert len(intervals)==972 and intervals.contrast.nunique()==18
    seeds=pd.read_csv(tmp_path/'05_comparisons/paired_seed_differences.csv').groupby(['contrast','fold','view','aggregation']).mean(numeric_only=True)
    for row in intervals.itertuples():np.testing.assert_allclose(row.difference,seeds.loc[(row.contrast,row.fold,row.view,row.aggregation),row.metric],atol=1e-13)
    goals=pd.read_csv(tmp_path/'05_comparisons/goal_metrics_side_note.csv')
    for name in [c for c in core.CELL_TIES if c.startswith('time_C/')]:
        for index,seed in enumerate(core.SEEDS):
            errors=np.concatenate([(models[f,name][index].lambda_home-models[f,name][index].goals_home)**2 for f in core.FOLDS])
            rows=goals[(goals.model==name)&goals.fold.eq('combined')&goals.seed.eq(seed)]
            np.testing.assert_allclose(rows.home_rmse,np.sqrt(errors.mean()),atol=1e-13)
    for stage in (*core.STAGES.values(),'05_comparisons','checks'):assert (tmp_path/stage/'REPORT.html').stat().st_size>1000
    html=(tmp_path/'REPORT.html').read_text(encoding='utf-8');assert 'data:image/svg+xml;base64,' in html and 'Goal RMSE is included only as a curiosity' in html
    assert 'fold-dependent' in html and 'semi-gradient' in html and '18 reused' in html
    assert len(list((tmp_path/'05_comparisons/figures').glob('*.svg')))>=14


def test_exact_metric_decomposition_nonensemble_seeds_and_common_curve_support(monkeypatch):
    probabilities=[[.7,.2,.1],[.5,.3,.2],[.3,.4,.3]];models={};monkeypatch.setattr(analysis,'MODELS',('toy',))
    for fold,repeats in [('fold_1',1),('fold_2',2)]:
        models[fold,'toy']=[]
        for probability in probabilities:
            frame=pd.DataFrame(dict(competition_id=np.repeat(np.arange(13),3*repeats),y=np.tile(np.arange(3),13*repeats)))
            frame[metrics.P_COLUMNS]=np.tile(probability,(len(frame),1));models[fold,'toy'].append(frame)
    scores=analysis.score_models(models,'outer').query("fold=='combined' and aggregation=='micro'")
    np.testing.assert_allclose(scores.log_loss.mean(),np.mean([-np.log(p).mean() for p in probabilities]))
    assert not np.isclose(scores.log_loss.mean(),-np.log(np.mean(probabilities,axis=0)).mean())
    assert scores['count'].eq(117).all()
    np.testing.assert_allclose(scores.log_loss,scores.draw_log_loss+scores.winner_contribution,atol=1e-13)
    p=np.array([[.7,.2,.1],[.2,.5,.3],[.1,.3,.6]]);np.testing.assert_allclose(metrics.rps(p,np.arange(3)),.5*np.array([.3**2+.1**2,.2**2+.3**2,.1**2+.4**2]))
    curves=[]
    for job in core.matrix():
        n=3 if job['residual_condition']=='R_EDGE' else 5
        curves.append((job,pd.DataFrame(dict(step=np.arange(1,n+1),train_loss=1.,post_update_train_ce=1.,**{core.MONITOR:1.1,'all13_inner_raw_rps_micro':.2}))))
    paired=diagnostics.paired_curves(curves)
    assert paired.loc[paired.contrast.str.contains('R_EDGE'),'step'].max()==3
    assert paired.loc[~paired.contrast.str.contains('R_EDGE'),'step'].max()==5
    assert (paired[['inner_ce','inner_rps','post_update_fit_ce']]==0).all().all()


def test_speed_report_and_failed_engineering_cost_are_explicit(tmp_path):
    root=tmp_path/'00_speedup';full=root/'parity/full_C_E1_fold_2_seed_17/reference';full.mkdir(parents=True)
    proof=dict(summary=dict(best_step=88,attempts=[dict(steps=103)]),seconds_including_verification=120.,training_update_seconds=100.,
        memory=dict(sampled_peak_rss_bytes=2**30),cuda_peak_allocated=2**29,cuda_peak_reserved=2**30)
    (full/'PASS.json').write_text(json.dumps(proof));(full/'001.pt').write_bytes(b'counted trace; not loaded')
    failed=root/'parity/failed_check/partial';failed.mkdir(parents=True);(failed/'001.pt').write_bytes(b'preserved evidence')
    (root/'benchmarks').mkdir();rows=[]
    for arm,seconds in [('reference',2.),('candidate',1.)]:
        for update in (1,2,3):rows.append(dict(arm=arm,trial=0,task='complete_update',update=update,cold=update==1,seconds=seconds,
            initialization_seconds=.2,cuda_peak_allocated=2**29,cuda_peak_reserved=2**30))
        for cold in (True,False):rows.append(dict(arm=arm,trial=0,task='inference',update=0,cold=cold,seconds=seconds/10))
    pd.DataFrame(rows).to_csv(root/'benchmarks/timing.csv',index=False)
    (root/'accepted_changes.json').write_text(json.dumps(dict(accepted=True,median_warm_update_seconds=dict(reference=2.,candidate=1.),measured_speedup=2.,caveat='Diagnostic replay detection is omitted.')))
    reporting.speed_report(tmp_path)
    work=json.loads((root/'engineering_work.json').read_text());assert work['recorded_optimizer_updates']==8
    failed_row=next(r for r in work['records'] if r['path'].endswith('failed_check/partial'))
    assert failed_row['measured_seconds'] is None and 'failed' in failed_row['status']
    text=(root/'REPORT.md').read_text();assert 'additional' in text.lower() and 'clears GPU group-input residency' in text
    assert 'process high-water marks' in text and '54 scientific fits' in text
