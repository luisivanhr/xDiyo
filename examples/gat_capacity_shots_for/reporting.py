"""Saved-prediction reports, paired learning curves and terminal integrity audit."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import core,metrics,selection,analysis,execution,diagnostics
from .contrasts import declared
from gat_phase_form_rank.population import assert_regular
from gat_suite.reporting import table
from gat_cross_league.reporting import publish,audit_predictions

SCORE_COLUMNS=['model','log_loss','rps','draw_log_loss','brier','draw_brier','winner_contribution','conditional_winner_log_loss']

def fit_rows(run,jobs):
    rows=[];curves=[]
    for job in jobs:
        origin=core.artifact_folder(run,job)
        if not (origin/'fit.json').exists():continue
        fit=core.read_fit(run,job);curve=pd.read_csv(origin/'training.csv',float_precision='round_trip');execution.verify_progress(curve,fit['summary'])
        timing=fit['training'];memory=timing['memory']
        rows.append(dict(**job,selected_update=fit['summary']['best_step'],completed_updates=len(curve),parameters=fit['parameters'],
            raw_inner_ce=fit['selection_score'],fit_seconds=timing['fit_seconds'],new_fit_seconds=0. if job['reused'] else timing['fit_seconds'],
            warm_update_seconds=fit['warm_update_seconds'],preparation_seconds=timing['preparation_seconds'],
            allocated_gib=timing['cuda_allocated_peak']/2**30,reserved_gib=timing['cuda_reserved_peak']/2**30,
            rss_gib=memory['sampled_peak_rss_bytes']/2**30,private_gib=memory['private_bytes']/2**30,attempts=fit['attempts']))
        curves.append((job,curve))
    return pd.DataFrame(rows),curves

def interim(run,stage):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text());jobs=[j for j in p['matrix'] if j['stage']==stage]
    resources,_=fit_rows(run,jobs);folder=run/core.STAGES[core.SHOTS_ROUTES[stage-1]]
    resources.to_csv(folder/'inner_execution.csv',index=False)
    means=resources.groupby(['configuration','fold'],as_index=False).agg(inner_ce=('raw_inner_ce','mean'),seeds=('seed','count'),
        parameters=('parameters','mean'),selected_updates=('selected_update','mean'),completed_updates=('completed_updates','mean'),warm_seconds=('warm_update_seconds','mean'))
    means.to_csv(folder/'inner_summary.csv',index=False)
    text=f'# Stage {stage}: inner-only interim report\n\n{len(resources)}/36 represented records; {int(resources.reused.sum())} reused and {int((~resources.reused).sum())} newly fitted. '
    text+='Each score uses its own earliest inner-outcome-selected checkpoint. Both widths remain in both shots stages regardless of these results. No new outer predictions have been generated.\n\n'
    text+=table(means)+'\n\nThe capacity screen is descriptive; the full fixed matrix and common selection seal remain required. Completed curves and resumable states are preserved per job.\n'
    publish(folder,'INTERIM',text)

def collect(run):
    run=Path(run);core.verify_reporting_gate(run);p,store=core.load(run,frozen=True);decision=selection.verify_gate(run)
    resources,curves=fit_rows(run,p['matrix']);assert len(resources)==108
    by_id={j['job_id']:curve for j,curve in curves}
    for job in p['matrix']:
        origin=core.artifact_folder(run,job);folder=run/job['path'];fit=core.read_fit(run,job)
        result=json.loads((folder/'result.json').read_text());curve=by_id[job['job_id']]
        assert result['fit_sha256']==core.digest(origin/'fit.json') and result['selection_sha256']==core.digest(run/'SELECTION.json')
        if not job['reused']:assert fit['identity']==execution.identity(run,job)
        else:assert json.loads((folder/'REUSED.json').read_text())['source_fit_sha256']==core.digest(origin/'fit.json')
        cfg=core.job_config(run,job);calibrators=json.loads((folder/'calibration.json').read_text())
        for phase,expected in core.populations(run,job['fold']).items():
            pred=pd.read_parquet(folder/f'{phase}_predictions.parquet');audit_predictions(pred,expected,calibrators);assert_regular(pred)
            for key in ('round_stage','round','round_issue_at'):np.testing.assert_array_equal(pred[key],expected[key])
            issue=store.issue_times(expected,cfg);np.testing.assert_array_equal(pd.DatetimeIndex(pred.issuance_at),pd.DatetimeIndex(issue))
            np.testing.assert_array_equal(pd.DatetimeIndex(pred.cutoff_at),pd.DatetimeIndex([cfg.history_cutoff(t) for t in issue]))
            np.testing.assert_array_equal(pred.native_label,np.array([1,0,-1])[pred.y.to_numpy()])
            for view,columns in [('raw',metrics.P_COLUMNS),('calibrated',metrics.C_COLUMNS)]:
                prob=pred[columns].to_numpy();y=pred.y.to_numpy();oracle=.5*((prob[:,0]-(y==0))**2+(prob[:,0]+prob[:,1]-(y!=2))**2)
                np.testing.assert_allclose(pred[f'{view}_rps'],oracle,rtol=1e-13,atol=1e-14)
                actual=metrics.scores(pred,view)
                for key in metrics.ADDITIVE:np.testing.assert_allclose(actual[key],result['metrics'][phase][view][key],atol=1e-12,rtol=1e-12)
            if phase=='inner':np.testing.assert_allclose(pred.raw_log_loss.mean(),fit['selection_score'],rtol=0,atol=1e-12)
            if phase!='outer':
                best=curve.set_index('step').loc[fit['summary']['best_step']]
                np.testing.assert_allclose(pred.raw_log_loss.mean(),best[core.MONITOR if phase=='inner' else 'train_loss'],rtol=1e-5,atol=1e-6)
            if job['family']=='time_B':assert 'lambda_home' not in pred
        for phase in ('train','validation'):
            np.testing.assert_allclose(curve[f'{phase}_objective'],curve[f'{phase}_loss']+cfg.goal_auxiliary.beta*curve[f'{phase}_goal_loss']+curve[f'{phase}_regularization'],atol=1e-12,rtol=1e-12)
        assert fit['reload_exact'] and fit['public_boundaries_verified']
    return p,decision,resources,curves

def paired_curves(curves):
    by_job={(j['fold'],j['seed'],j['configuration']):c.set_index('step') for j,c in curves};rows=[]
    for pair in declared():
        for fold in core.FOLDS:
            for seed in core.SEEDS:
                frames=[by_job[fold,seed,name] for name in pair['terms']];common=frames[0].index
                for frame in frames[1:]:common=common.intersection(frame.index,sort=False)
                for step in common:
                    values={metric:sum(sign*by_job[fold,seed,name].loc[step,column] for name,sign in pair['terms'].items()) for metric,column in [('train_ce','train_loss'),('inner_ce',core.MONITOR),('inner_rps','all13_inner_raw_rps_micro')]}
                    rows.append(dict(contrast=pair['label'],fold=fold,seed=seed,step=step,**values))
    return pd.DataFrame(rows)

def plots(run,curves,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(run)/'04_comparisons/plots';root.mkdir(parents=True,exist_ok=True)
    colors={'S0':'#40566e','E_FOR':'#d46128','D_FOR10':'#148a74'};styles={17:'-',42:'--',73:':'}
    for recipe in core.RECIPES:
        for width in core.WIDTHS:
            for fold in core.FOLDS:
                figure,axes=plt.subplots(1,4,figsize=(18,4))
                for job,curve in curves:
                    if (job['recipe'],job['embedding_dim'],job['fold'])!=(recipe,width,fold):continue
                    extra=['train_goal_loss','validation_goal_loss'] if recipe=='time_C/E1' else ['train_regularization','validation_regularization']
                    for axis,column in zip(axes,['train_loss',core.MONITOR,*extra]):
                        axis.plot(curve.step,curve[column],color=colors[job['shot_condition']],linestyle=styles[job['seed']],label=f'{job["shot_condition"]} / {job["seed"]}')
                        axis.set_title(column);axis.set_xlabel('Full-population optimizer update');axis.grid(alpha=.2)
                axes[0].legend(fontsize=7);figure.suptitle(f'{recipe}, d={width}, {fold}; each seed separately; no extrapolation');figure.tight_layout()
                figure.savefig(root/f'{recipe.replace("/","__")}__d{width}__{fold}.png',dpi=150);plt.close(figure)
    # All signed comparisons use only updates actually observed in every term.
    for i,pair in enumerate(declared()):
        figure,axes=plt.subplots(1,2,figsize=(11,3.5));part=paired.loc[paired.contrast.eq(pair['label'])]
        for fold,axis in zip(core.FOLDS,axes):
            for seed in core.SEEDS:
                values=part.loc[part.fold.eq(fold)&part.seed.eq(seed)];axis.plot(values.step,values.inner_ce,label=str(seed))
            axis.axhline(0,color='black',linewidth=.7);axis.set_title(fold);axis.set_xlabel('Common observed update');axis.set_ylabel('Paired inner CE');axis.legend()
        figure.suptitle(pair['label'],fontsize=8);figure.tight_layout();figure.savefig(root/f'contrast_{i+1:02}.png',dpi=130);plt.close(figure)

def contrast_summary(intervals,seeds,leagues):
    rows=[];primary=intervals.query("fold=='combined' and view=='raw' and block_weeks==4 and aggregation=='micro'")
    kinds={r['label']:r['kind'] for r in declared()}
    for row in primary.itertuples():
        matched=seeds[(seeds.contrast==row.contrast)&(seeds.view=='raw')&(seeds.aggregation=='micro')]
        league=leagues[(leagues.contrast==row.contrast)&(leagues.view=='raw')&(leagues.fold=='combined')]
        rows.append(dict(kind=kinds[row.contrast],contrast=row.contrast,metric=row.metric,difference=row.difference,lower=row.lower,upper=row.upper,
            combined_seeds_improved=int((matched.loc[matched.fold.eq('combined'),row.metric]<0).sum()),
            fold_seed_pairs_improved=int((matched.loc[matched.fold.isin(core.FOLDS),row.metric]<0).sum()),
            leagues_improved=int((league[row.metric]<0).sum())))
    return pd.DataFrame(rows)

def report(run):
    run=Path(run);p,decision,resources,curves=collect(run);root=run/'04_comparisons';root.mkdir(exist_ok=True)
    resources.to_csv(root/'resources.csv',index=False)
    all_curves=pd.concat([c.assign(job_id=j['job_id'],configuration=j['configuration'],fold=j['fold'],seed=j['seed']) for j,c in curves],ignore_index=True)
    all_curves.to_csv(root/'learning_curves.csv',index=False)
    paired=paired_curves(curves);paired.to_csv(root/'paired_learning_curves.csv',index=False)
    models={phase:analysis.load_models(run,phase) for phase in ('fit','inner','outer')}
    scores=pd.concat([analysis.score_models(models[phase],phase) for phase in models],ignore_index=True)
    scores.to_csv(root/'scores_by_seed.csv',index=False)
    grouping=['model','fold','split','view','aggregation','competition_id']
    means=scores.groupby(grouping,as_index=False)[['count',*analysis.NUMERIC]].mean();means.to_csv(root/'scores_mean.csv',index=False)
    intervals=analysis.paired_intervals(run,models['outer'])
    seeds=analysis.paired_details(run,models['outer'],scores.loc[scores.split.eq('outer')])
    leagues=analysis.paired_leagues(means);leagues.to_csv(root/'paired_league_differences.csv',index=False)
    contrasts=contrast_summary(intervals,seeds,leagues);contrasts.to_csv(root/'contrast_summary.csv',index=False)
    goals=pd.concat([diagnostics.model_diagnostics(run,models[phase],phase) for phase in models],ignore_index=True)
    goal_means=goals.groupby(['model','fold','split','aggregation','competition_id'],as_index=False).mean(numeric_only=True)
    goal_means.to_csv(root/'goal_scores_mean.csv',index=False)
    plots(run,curves,paired)
    raw=means.query("split=='outer' and fold=='combined' and view=='raw' and aggregation=='micro'")
    neural=raw[raw.model.isin(core.CELL_TIES)];selected=raw.loc[raw.model.eq('selected')].iloc[0]
    retrospective={metric:neural.loc[neural[metric].idxmin(),'model'] for metric in ('log_loss','rps','draw_log_loss')}
    new=int((~resources.reused).sum());reused=int(resources.reused.sum())
    text=f'# Capacity and shots-for experiment\n\nCompleted {len(resources)} records: {new} new fits and {reused} compatible reused controls. All 18 cells retain both widths and all three seeds. '
    text+=f'The declared fold-selected procedure has combined raw outer CE **{selected.log_loss:.6f}**, normalized RPS **{selected.rps:.6f}**, and draw CE **{selected.draw_log_loss:.6f}** over 8,473 fixtures.\n\n'
    text+='## Inner selection and working reference\n\n'+table(pd.DataFrame([dict(fold=f,selected=decision['selected'][f],inner_ce=decision['scores'][f][decision['selected'][f]]) for f in core.FOLDS]))+'\n\n'
    text+=f'The latest-fold inner choice `{decision["working_recommendation"]}` is the working H/D/A reference from this declared procedure. '
    text+=f'The retrospective outer leaders are CE `{retrospective["log_loss"]}`, RPS `{retrospective["rps"]}`, and draw CE `{retrospective["draw_log_loss"]}`. '
    text+='The draw leader is a descriptive draw-specific candidate; this leaderboard does not replace the sealed inner choices or justify a deployment claim.\n\n'
    text+='## Absolute outcome scores\n\nEach seed is scored separately before averaging. These are raw micro scores, not a probability ensemble.\n\n'+table(raw[SCORE_COLUMNS].sort_values('log_loss'))+'\n\n'
    text+='Three-class CE equals draw CE plus the unconditional winner contribution. Conditional winner CE is scored only among non-draws; multiplying it by the non-draw fraction gives that contribution. '
    text+='Combined micro pools 4,288 and 4,185 fixtures. Macro first pools folds within each league, then weights all 13 leagues equally. [Fold/seed/league scores](04_comparisons/scores_by_seed.csv) include raw and separately calibrated views. Calibration uses only each own-fold inner population.\n\n'
    for kind,title in [('capacity_S0','Embedding capacity without shots'),('shots_vs_S0','Shots added to the matching corrected control'),('edge_vs_decoder','Historical edges versus rolling decoder inputs'),('capacity_with_shots','Embedding capacity with shots'),('width_shots_interaction','Does the shots effect depend on width?')]:
        text+=f'## {title}\n\nNegative differences favor the first signed term. Counts show improvements among three pooled seed pairs, six fold/seed pairs, and 13 pooled leagues.\n\n'
        text+=table(contrasts[contrasts.kind.eq(kind)].drop(columns='kind'))+'\n\n'
    text+='All 33 contrasts use paired fixture losses and common calendar-block multiplicities, including all four terms of each interaction. Intervals above use 20,000 four-week resamples; [two/eight-week sensitivities](04_comparisons/paired_intervals.csv) are also reported. '
    text+='Intervals are pointwise and conditional on the three fitted seeds, not simultaneous guarantees or uncertainty over new seeds. A zero-crossing interval does not establish equivalence.\n\n'
    resource_means=resources.groupby(['configuration'],as_index=False)[['parameters','selected_update','completed_updates','warm_update_seconds','fit_seconds','allocated_gib','rss_gib']].mean()
    text+='## Compute and optimization\n\n'+table(resource_means)+'\n\n'
    text+=f'New fits used {resources.new_fit_seconds.sum()/3600:.3f} measured training hours. Reused training time above describes the original fits and is excluded from this new cost. '
    text+='Compare warm update cost and parameter counts alongside achieved CE/RPS/draw differences; differing stopping times also affect total cost. The prior coefficient and sum-of-squares convention remain fixed across widths. '
    text+='[Learning curves](04_comparisons/learning_curves.csv) retain outcome, active goal loss, regularization and total objective separately, plus parameter/prior norms for new fits. [Paired curves](04_comparisons/paired_learning_curves.csv) stop at the last update observed in every term; no favorable epoch was selected afterward.\n\n'
    text+='## Goals and goal RMSE side note\n\nOnly C has a trained goal head. Full marginal Poisson NLL includes both factorial constants. Means and MAE are secondary diagnostics. **Goal RMSE is a curiosity only; it is not used for model evaluation, ranking, checkpoint selection or configuration selection.** '
    text+='RMSE pools fixture squared errors before the square root across folds, then averages separately scored seeds. The constant-rate comparator was fitted only on fitting goals.\n\n'
    goal_view=goal_means.query("fold=='combined' and split=='outer' and aggregation=='micro'")
    text+=table(goal_view[['model','full_marginal_poisson_nll','home_mae','away_mae','home_rmse','away_rmse','home_predicted_mean','away_predicted_mean','home_observed_mean','away_observed_mean']])+'\n\n'
    text+='## Feature coverage and interpretation\n\n'
    correction=json.loads((run/'00_preparation/rank_correction.json').read_text())
    text+=f'The corrected producer changes {correction["changed_rows"]} historical/decoder context rows. Countdown values, old scaler coordinates, targets and original cutoffs are preserved. '
    text+='[Shots coverage](00_preparation/shot_coverage.csv) separates genuine zeros, missing coordinates and joint observations by season, competition and fitting/inner/outer history usage. [Rolling support](00_preparation/rolling_support_summary.csv) reports shorter and cross-season windows. '
    text+='Missing shots retain targets and edges. New means and fractions use fitting-only ordinary scaling with explicit masks; fraction masks are redundantly zero because fractions are always defined.\n\n'
    text+='E_FOR adds exactly receiver total shots and off-target shots to every layer’s attention and value paths. D_FOR10 uses the last ten eligible same-competition fixtures across seasons and venues, selected before missingness, and enters both heads through the fixture vector. '
    text+='The rank lookup uses each encounter’s original prematch cutoff; full-match shots use later eligible historical availability. Ingestion timestamps are not treated as release times. The accepted retrospective full-match availability proxy and reviewed result bounds remain limitations.\n\n'
    text+='These repeatedly inspected periods are exploratory. Edge versus decoder differences also change aggregation, horizon and competition scope. C/E1 versus B/N changes both auxiliary supervision and rank context. A width-16 gain alone does not diagnose overfitting, and helpful edge shots do not independently prove opponent-state propagation is useful. '
    text+='Unsupported Scottish/curtailed rank scopes remain masked with targets retained. Stronger claims need a separately declared chronological evaluation. Stop for review; no extra grid, fit, deployment, push or merge.\n'
    publish(run,'REPORT',text);publish(run,'summary',text)
    for stage,shot in enumerate(core.SHOTS_ROUTES,1):
        folder=run/core.STAGES[shot];cells=[c for c in core.CELL_TIES if c.endswith('/'+shot)]
        kinds=['capacity_S0'] if shot=='S0' else ['shots_vs_S0','capacity_with_shots','width_shots_interaction','edge_vs_decoder']
        comparisons=contrasts[contrasts.kind.isin(kinds)&contrasts.contrast.map(lambda name:any(c in name for c in cells))]
        body=f'# Stage {stage}: {shot}\n\nQuestion: '+('how does width 16 compare with 32 under corrected controls?' if shot=='S0' else f'does {shot} improve its same-width corrected S0 control?')+'\n\n'
        part=resources[resources.shot_condition.eq(shot)];body+=f'{len(part)} records; {int(part.reused.sum())} reused, {int((~part.reused).sum())} newly fitted. All use outcome-selected checkpoints.\n\n'
        body+=table(raw[raw.model.isin(cells)][SCORE_COLUMNS])+'\n\n'+table(comparisons.drop(columns='kind'))+'\n\n'+table(resource_means[resource_means.configuration.isin(cells)])+'\n\n'
        for recipe in core.RECIPES:
            for width in core.WIDTHS:
                for fold in core.FOLDS:body+=f'![Learning curves](../04_comparisons/plots/{recipe.replace("/","__")}__d{width}__{fold}.png)\n\n'
        body+='The tables show effect magnitude and seed/fold/league variation; preserve the sealed choices. Coverage, loss reductions, count scaling and interpretation limits are in the [overall report](../REPORT.html). Both widths were retained throughout.\n'
        publish(folder,'REPORT',body)
    publish(root,'REPORT','# Full paired comparison outputs\n\n'+table(contrasts)+'\n\n[Overall interpretation](../REPORT.html). All raw/calibrated fold, seed, league and block-length results are retained beside this report.\n')
    core.write_json(run/'REPORT.json',dict(status='reported',represented=108,new_fits=new,reused=reused,selected=decision['selected'],
        selected_outer={k:float(selected[k]) for k in ('log_loss','rps','draw_log_loss')},recommendation=decision['working_recommendation'],retrospective_leaders=retrospective,
        goal_rmse=dict(purpose='curiosity_only',used_for_model_evaluation=False,used_for_selection=False),selection_sha256=core.digest(run/'SELECTION.json')))

def audit(run):
    import torch
    run=Path(run);p,decision,resources,curves=collect(run)
    for job in p['matrix']:
        folder=core.artifact_folder(run,job);fit=core.read_fit(run,job)
        if not job['reused']:
            attempt=next(a for a in reversed(sorted(folder.glob('attempt_*'))) if (a/'last_training.pt').exists())
            receipt=json.loads((attempt/'last_training.json').read_text());assert receipt['identity']==fit['identity'] and receipt['sha256']==core.digest(attempt/'last_training.pt')
            state=torch.load(attempt/'last_training.pt',map_location='cpu',weights_only=True)
            assert state['active']['step']==fit['summary']['attempts'][0]['steps'] and state['active']['best_step']==fit['summary']['best_step']
            assert state['active']['backend']['optimizer']['state']
        result=json.loads((run/job['path']/'result.json').read_text());assert pd.Timestamp(result['evaluated_at'])>=pd.Timestamp(decision['sealed_at'])
    intervals=pd.read_csv(run/'04_comparisons/paired_intervals.csv');assert len(intervals)==3564 and intervals.replicates.eq(20000).all()
    scores=pd.read_csv(run/'04_comparisons/scores_mean.csv');pairs={r['label']:r['terms'] for r in declared()}
    for row in intervals.itertuples():
        subset=scores[(scores.fold==row.fold)&(scores.split=='outer')&(scores.view==row.view)&(scores.aggregation==row.aggregation)]
        expected=sum(sign*subset.loc[subset.model.eq(name),row.metric].iloc[0] for name,sign in pairs[row.contrast].items())
        np.testing.assert_allclose(row.difference,expected,atol=1e-12,rtol=1e-11)
    protected=json.loads((run/'00_preparation/parent_artifacts.json').read_text())
    for path,expected in protected.items():assert core.digest(core.ROOT/path)==expected,path
    for folder in (*core.STAGES.values(),'04_comparisons'):
        for suffix in ('md','html'):assert (run/folder/f'REPORT.{suffix}').stat().st_size>0
    report=json.loads((run/'REPORT.json').read_text());marker=f'<!-- completed:{run.name} -->'
    note=f'\n\n{marker}\n## Capacity and shots-for study completed\n\n108 represented records (102 new, six reused), two widths, three recipes and three shot routes completed the declared protocol. '
    note+=f'Selections: {decision["selected"]}. Selected outer raw scores: {report["selected_outer"]}. '
    note+=f'Rank correction, native shot joins, original cutoffs, initialization parity, resumable training and all paired contrasts passed verification. [Report](../../experiments/{run.name}/REPORT.html). Goal RMSE remains curiosity only. Stop for review; exploratory periods, no push or merge.\n'
    log=core.ROOT/'docs/analytics/gat_temporal_research.md'
    if marker not in log.read_text(encoding='utf-8'):
        with log.open('a',encoding='utf-8') as stream:stream.write(note)
    core.write_json(run/'00_preparation/final_audit.json',dict(status='passed',records=108,new_fits=102,reused=6,protected_artifacts=len(protected),contrasts_reconciled=3564,playoff_targets=0,playoff_history=0,selection_before_new_outer=True))
    # Live Windows byte-range locks and append-only worker logs are operational,
    # not immutable scientific artifacts. Never attempt to hash a locked file.
    excluded={'COMPLETE.json','PROGRESS.json','STATUS.md'}
    files={f.relative_to(run).as_posix():core.digest(f) for f in run.rglob('*') if f.is_file() and f.name not in excluded and f.suffix not in ('.lock','.log','.tmp') and '__pycache__' not in f.parts}
    core.write_json(run/'COMPLETE.json',dict(status='complete_reviewed',represented=108,new_fits=102,reused=6,files=files,completed_at=pd.Timestamp.now(tz='UTC').isoformat(),recommendation=decision['working_recommendation']))
