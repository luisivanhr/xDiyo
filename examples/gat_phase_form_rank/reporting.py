"""Saved-prediction verification and reports for the fixed 156-fit study."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import core,metrics,selection,analysis,execution,diagnostics
from .contrasts import declared
from .population import assert_regular
from gat_suite.reporting import table
from gat_cross_league.reporting import publish,audit_predictions


def collect(run):
    run=Path(run);core.verify_reporting_gate(run)
    p,store=core.load(run,frozen=True);decision=selection.verify_gate(run)
    resources=[];curves=[];fits=[]
    for job in p['matrix']:
        folder=run/job['path'];fit=json.loads((folder/'fit.json').read_text());result=json.loads((folder/'result.json').read_text())
        assert fit['identity']==execution.identity(run,job) and result['fit_sha256']==core.digest(folder/'fit.json')
        assert result['selection_sha256']==core.digest(run/'SELECTION.json')
        curve=pd.read_csv(folder/'training.csv',float_precision='round_trip');execution.verify_progress(curve,fit['summary'])
        calibrators=json.loads((folder/'calibration.json').read_text());population=core.populations(run,job['fold'])
        cfg=core.job_config(run,job)
        for phase,expected in population.items():
            pred=pd.read_parquet(folder/f'{phase}_predictions.parquet');audit_predictions(pred,expected,calibrators)
            assert_regular(pred)
            for key in ('round_stage','round_issue_at'):np.testing.assert_array_equal(pred[key].to_numpy(),expected[key].to_numpy())
            issue=store.issue_times(expected,cfg)
            np.testing.assert_array_equal(pd.to_datetime(pred.issuance_at,utc=True).array,issue.array)
            for view,columns in [('raw',metrics.P_COLUMNS),('calibrated',metrics.C_COLUMNS)]:
                prob=pred[columns].to_numpy();y=pred.y.to_numpy()
                oracle=.5*((prob[:,0]-(y==0))**2+(prob[:,0]+prob[:,1]-(y!=2))**2)
                np.testing.assert_allclose(pred[f'{view}_rps'],oracle,atol=1e-14,rtol=1e-13)
                actual=metrics.scores(pred,view)
                for key in metrics.ADDITIVE:np.testing.assert_allclose(actual[key],result['metrics'][phase][view][key],atol=1e-12,rtol=1e-12)
            if phase=='inner':
                np.testing.assert_allclose(pred.raw_log_loss.mean(),fit['selection_score'],atol=1e-12,rtol=0)
                for league,part in pred.groupby('competition_id'):
                    fitted=metrics.base.draw_calibration(part[metrics.P_COLUMNS],part.y)
                    np.testing.assert_allclose(fitted['intercept'],calibrators[str(league)]['intercept'],rtol=1e-12,atol=1e-12)
            if phase!='outer':
                best=curve.set_index('step').loc[fit['summary']['best_step']]
                monitor=core.MONITOR if phase=='inner' else 'train_loss'
                np.testing.assert_allclose(pred.raw_log_loss.mean(),best[monitor],rtol=1e-5,atol=1e-6)
            if job['family'].endswith('_B'):assert 'lambda_home' not in pred
        beta=cfg.goal_auxiliary.beta
        for phase in ('train','validation'):
            np.testing.assert_allclose(curve[f'{phase}_objective'],curve[f'{phase}_loss']+beta*curve[f'{phase}_goal_loss']+curve[f'{phase}_regularization'],atol=1e-12,rtol=1e-12)
        assert fit['reload_exact'] and fit['public_boundaries_verified']
        timing=fit['training'];memory=timing['memory'];fits.append(fit)
        resources.append(dict(**job,selected_update=fit['summary']['best_step'],completed_updates=len(curve),parameters=fit['parameters'],
            raw_inner_ce=fit['selection_score'],fit_seconds=timing['fit_seconds'],preparation_seconds=timing['preparation_seconds'],
            warm_update_seconds=fit['warm_update_seconds'],outer_seconds=result['outer_seconds'],
            allocated_gib=timing['cuda_allocated_peak']/2**30,reserved_gib=timing['cuda_reserved_peak']/2**30,
            rss_gib=memory['sampled_peak_rss_bytes']/2**30,private_gib=memory['private_bytes']/2**30,attempts=fit['attempts']))
        curves.append((job,curve))
    return p,decision,pd.DataFrame(resources),curves,fits


def paired_curves(curves):
    """All declared GAT contrasts, restricted to the common observed updates."""
    by_job={(j['fold'],j['seed'],j['configuration']):c.set_index('step') for j,c in curves};rows=[]
    for pair in declared():
        if not set(pair['terms'])<=set(core.CELL_TIES):continue
        for fold in core.FOLDS:
            for seed in core.SEEDS:
                frames=[by_job[fold,seed,name] for name in pair['terms']]
                common=frames[0].index
                for frame in frames[1:]:common=common.intersection(frame.index,sort=False)
                for step in common:
                    values={metric:sum(sign*by_job[fold,seed,name].loc[step,column] for name,sign in pair['terms'].items())
                        for metric,column in [('train_ce','train_loss'),('inner_ce',core.MONITOR),('inner_rps','all13_inner_raw_rps_micro')]}
                    rows.append(dict(contrast=pair['label'],fold=fold,seed=seed,step=step,**values))
    return pd.DataFrame(rows)


def plots(run,curves,resources,intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(run)/'05_comparisons';plot_root=root/'plots';plot_root.mkdir(exist_ok=True)
    by_job={(j['fold'],j['seed'],j['configuration']):c for j,c in curves}
    common=paired_curves(curves);common.to_csv(root/'paired_learning_curves.csv',index=False)
    for cell in [c for c in core.CELL_TIES if '_B/' in c]:
        mode,route=cell.split('/');stem=mode.removesuffix('_B')+'__'+route
        fig,axes=plt.subplots(2,4,figsize=(18,8))
        for i,fold in enumerate(core.FOLDS):
            for q,color in [('B','#12699a'),('C','#c06a2c')]:
                for seed,style in [(17,'-'),(42,'--'),(73,':')]:
                    curve=by_job[fold,seed,cell.replace('_B/','_'+q+'/')]
                    for j,column in enumerate(('train_loss',core.MONITOR,'train_goal_loss','validation_goal_loss')):
                        if q=='B' and j>=2:continue
                        axes[i,j].plot(curve.step,curve[column],color=color,linestyle=style,label=f'{q} seed {seed}')
                        axes[i,j].set(title=f'{fold}: {column}',xlabel='Full-population updates',ylabel='CE' if j<2 else 'Goal loss without constants')
        for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.suptitle(stem.replace('__',' / '));fig.tight_layout();fig.savefig(plot_root/f'{stem}_learning.png',dpi=130);plt.close(fig)
        label=cell.replace('_B/','_C/')+' - '+cell
        pair=common[common.contrast==label]
        fig,axes=plt.subplots(2,2,figsize=(12,7))
        for i,fold in enumerate(core.FOLDS):
            for seed in core.SEEDS:
                part=pair[(pair.fold==fold)&(pair.seed==seed)]
                for j,column in enumerate(('inner_ce','inner_rps')):
                    axes[i,j].plot(part.step,part[column],label=f'Seed {seed}')
                    axes[i,j].set(title=f'{fold}: C minus B {column}',xlabel='Updates observed in both runs',ylabel='Difference')
        for ax in axes.flat:ax.axhline(0,color='gray',linewidth=.7);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(plot_root/f'{stem}_paired.png',dpi=130);plt.close(fig)
    primary=intervals[(intervals.fold=='combined')&(intervals.view=='raw')&(intervals.block_weeks==4)&(intervals.aggregation=='micro')]
    labels=[c.replace('_B/','_C/')+' - '+c for c in core.CELL_TIES if '_B/' in c]
    fig,axes=plt.subplots(1,2,figsize=(16,9),sharey=True)
    for ax,metric in zip(axes,('log_loss','rps')):
        for i,label in enumerate(labels):
            row=primary[(primary.metric==metric)&(primary.contrast==label)].iloc[0]
            ax.hlines(i,row.lower,row.upper,color='#12699a');ax.plot(row.difference,i,'o',color='#12699a')
        ax.axvline(0,color='gray');ax.set_yticks(range(len(labels)),labels);ax.set_xlabel(f'C minus B {metric}; 95% four-week interval');ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(plot_root/'auxiliary_ce_rps.png',dpi=140);plt.close(fig)
    cost=resources.groupby('configuration').agg(fit_minutes=('fit_seconds',lambda x:x.mean()/60),parameters=('parameters','mean'),rss_gib=('rss_gib','max'),cuda_gib=('allocated_gib','max')).reindex(core.CELL_TIES)
    fig,axes=plt.subplots(1,3,figsize=(18,10),sharey=True)
    for ax,column in zip(axes,('fit_minutes','parameters','cuda_gib')):
        ax.barh(np.arange(len(cost)),cost[column]);ax.set_yticks(range(len(cost)),cost.index);ax.set_xlabel(column);ax.grid(axis='x',alpha=.2)
    fig.tight_layout();fig.savefig(plot_root/'resources.png',dpi=130);plt.close(fig)


def contrast_text(intervals,paired,label,metric='log_loss'):
    row=intervals[(intervals.contrast==label)&(intervals.fold=='combined')&(intervals.view=='raw')&
        (intervals.block_weeks==4)&(intervals.aggregation=='micro')&(intervals.metric==metric)].iloc[0]
    seeds=paired[(paired.contrast==label)&(paired.fold=='combined')&(paired.view=='raw')&(paired.aggregation=='micro')][metric]
    uncertainty='The interval crosses zero; this does not establish equivalence.' if row.lower<=0<=row.upper else 'The conditional interval excludes zero.'
    metric_name='CE' if metric=='log_loss' else 'RPS' if metric=='rps' else 'draw CE'
    return f'**{label}**: {metric_name} {row.difference:+.6f}, 95% interval [{row.lower:+.6f}, {row.upper:+.6f}]; {int((seeds<0).sum())}/3 matched seeds favor the first term. {uncertainty}'


def report(run):
    run=Path(run);root=run/'05_comparisons';root.mkdir(exist_ok=True)
    p,decision,resources,curves,fits=collect(run);all_scores=[];all_goals=[]
    resources.to_csv(root/'resources.csv',index=False)
    pd.concat([curve.assign(**{k:job[k] for k in ('job_id','configuration','fold','seed')}) for job,curve in curves],ignore_index=True).to_csv(root/'training_curves.csv',index=False)
    for split in ('fit','inner','outer'):
        models=analysis.load_models(run,split);scores=analysis.score_models(models,split);all_scores.append(scores)
        all_goals.append(diagnostics.model_diagnostics(run,models,split))
        if split=='outer':
            intervals=analysis.paired_intervals(run,models);paired=analysis.paired_details(run,models,scores)
        del models
    scores=pd.concat(all_scores,ignore_index=True);scores.to_csv(root/'scores_by_seed.csv',index=False)
    means=scores.groupby(['model','fold','split','view','aggregation','competition_id'],as_index=False)[['count',*analysis.NUMERIC]].mean()
    means.to_csv(root/'scores_mean.csv',index=False)
    leagues=analysis.paired_leagues(means);leagues.to_csv(root/'paired_league_differences.csv',index=False)
    goals=pd.concat(all_goals,ignore_index=True);goals.to_csv(root/'goal_scores_by_seed.csv',index=False)
    goal_means=goals.groupby(['model','fold','split','competition_id','aggregation'],as_index=False).mean(numeric_only=True).drop(columns='seed')
    goal_means.to_csv(root/'goal_scores_mean.csv',index=False)
    coverage,windows,gates=diagnostics.native_coverage(run)
    plots(run,curves,resources,intervals)
    choices=pd.DataFrame([dict(fold=fold,configuration=cell,mean_inner_ce=value,selected=cell==decision['selected'][fold])
        for fold,values in decision['scores'].items() for cell,value in values.items()])
    choices.to_csv(root/'configuration_selection.csv',index=False)
    window_choice=selection.verify_window_gate(run)
    raw=means[(means.fold=='combined')&(means.split=='outer')&(means.view=='raw')&(means.aggregation.isin(['micro','macro']))]
    primary=intervals[(intervals.fold=='combined')&(intervals.view=='raw')&(intervals.block_weeks==4)]
    outer_goal=goal_means[(goal_means.fold=='combined')&(goal_means.split=='outer')&(goal_means.aggregation=='micro')]
    cost=resources.groupby('configuration',as_index=False).agg(mean_selected=('selected_update','mean'),mean_completed=('completed_updates','mean'),
        mean_fit_minutes=('fit_seconds',lambda x:x.mean()/60),parameters=('parameters','first'),max_rss_gib=('rss_gib','max'),max_cuda_gib=('allocated_gib','max'))
    resumed=sum(bool(json.loads(path.read_text())['resumed']) for path in run.glob('**/attempt_*/attempt.json'))
    failed=len(list(run.glob('**/attempt_*/failure.txt')))
    bc_labels=[c.replace('_B/','_C/')+' - '+c for c in core.CELL_TIES if '_B/' in c]
    main_labels=[f'time_{q}/DE1 - time_{q}/D1' for q in ('B','C')]
    combined_labels=[f'{family}/CD_DW - {family}/N' for family in core.FAMILIES]
    text='# Native season phase, form ranks and auxiliary goals\n\n'
    text+=f'The amended regular-season experiment completed **156 fresh fits**, zero reused GAT fits, {resumed} resumed attempts and {failed} failed fitting attempts. '
    text+=f'The latest fold selects **{decision["working_recommendation"]}** as the next working configuration using only its own inner raw three-class CE. This is a development recommendation; the observed periods have already been inspected repeatedly.\n\n'
    text+='## Population and sources\n\n'
    text+='Every playoff is excluded from fit/inner/outer targets, encoder history and native feature schedules/results. This includes Belgian playoffs and the Scottish championship/relegation split. '
    text+='The graph loses 278 unique fixtures and 556 directed observations. Original chronological boundaries, target orientation and issuance cutoffs are preserved for retained rows; all controls are refitted. '
    text+='The fitting/inner/outer counts are 9,095/4,548/4,288 in fold 1 and 13,837/4,288/4,185 in fold 2. No removed fixture was replaced. '
    text+='[Amendments](AMENDMENTS.md) · [Population audit](shared/checks/regular_population_audit.json).\n\n'
    text+='Native producers were adopted from revision `e765ae80c8b480969373522c90618c26c85a0554`; the complete fitting sources, configuration and immutable inputs are hashed in [FREEZE.json](FREEZE.json). '
    text+='Seven awarded results and eight missing fixtures were reviewed and repaired only in the feature source. Their scores, conservative ruling-release cutoffs and source links are in [targeted source reviews](shared/checks/targeted_source_reviews.json). They do not create supervised targets or encoder observations.\n\n'
    text+='Countdown uses assigned season-round ordinals and each round\'s largest scheduled cluster spanning at most 96 hours, with earliest-cluster ties. A fixture inside its own main interval keeps its assigned round. Otherwise the nearest interval is used, later-round ties, never below its assigned round. The value is `(total_rounds-effective_round)/(total_rounds-1)`. Scheduled future dates participate; results and played status do not. Revised historical schedule dates remain a limitation. Scottish countdown retains its native 38-round denominator, with every split fixture removed.\n\n'
    text+='Ranks use each team\'s own last 1/5/10/20 eligible current-season matches across both venues, native 3/1/0 points, points/GD/GF/GA ordering and shared competition ties. They are normalized as `(team_count-rank)/(team_count-1)`. Native opening-gate values of 1 remain observed values. Unsupported ranks retain neutral 0.5 plus one missingness mask per coordinate; native short histories are valid expanding windows. '
    text+='All six Scottish three-round-robin scopes and four curtailed 2019–20 scopes (Eredivisie, Ligue 1, Ligue 2, Belgian Pro League) are unsupported by the unchanged complete-table producer. Their targets remain included. Countdown covers every retained fixture. [Coverage](05_comparisons/coverage.csv) · [Gate durations](05_comparisons/opening_gates.csv) · [Effective counts](05_comparisons/window_counts.csv) · [Window coincidence](05_comparisons/window_coincidence.csv).\n\n'
    text+='## Routes and matched supervision\n\n'
    text+='N adds no feature; CD appends countdown; D1/D5/D10/D20 append current home/away ranks to the shared fixture representation. E1 appends each historical match\'s prematch receiver/opponent rank1 to both attention and message paths at every layer, at that match\'s own original cutoff; reciprocal perspectives swap the values. DE1 combines current and historical rank1. CD_DW combines countdown and current ranks at the shared fold-selected window. All added values have one ordinary mask each. Existing temporal coordinates and scalers remain unchanged.\n\n'
    text+='B and C have identical initial parameters and architecture within each encoder/route/fold/seed. B has beta=0 and no goal-head gradient or optimizer state; C uses beta=0.1 with attached gradients. Both retain the independent outcome decoder. The two positive goal rates enter only the summed marginal Poisson supervision, averaged over fixtures. Goals never replace outcome probabilities. New fixture columns also directly enter the goal head, so a better goal forecast alone does not demonstrate better encoder representations.\n\n'
    text+='## Sealed selection\n\n'
    text+=table(pd.DataFrame([dict(fold=f,window=window_choice['selected'][f],configuration=decision['selected'][f],**decision['restricted'][f]) for f in core.FOLDS]))+'\n\n'
    text+='Window choice uses mean independently scored inner CE over seeds 17, 42 and 73 from time-B D1/D5/D10/D20 only; exact ties prefer 10,5,20,1. The same window is used by all four combined families in that fold. All 26 cells compete for the final fold-local inner choice under the declared tie order. Every selection was sealed before new outer scoring. '
    text+='Fold 2 inner overlaps fold 1 outer; these folds do not create an untouched confirmation period. [Every inner score](05_comparisons/configuration_selection.csv) · [Window seal](WINDOW_SELECTION.json) · [Final seal](SELECTION.json).\n\n'
    text+='## Historical context beyond current rank\n\n'
    for label in main_labels:
        for metric in ('log_loss','rps','draw_log_loss'):text+=contrast_text(intervals,paired,label,metric)+'\n\n'
    text+='The DE1-minus-D1 contrast tests the incremental historical input with current rank held present. E1-minus-D1 changes information timing, input count and parameter pathways, so a poor edge-only result cannot establish a failure of aggregation. '
    text+='Snapshot/time and route interaction estimates are retained in the complete contrast table.\n\n'
    text+='## Countdown and form together\n\n'
    for label in combined_labels:
        for metric in ('log_loss','rps'):text+=contrast_text(intervals,paired,label,metric)+'\n\n'
    text+='The combined window was chosen from standalone time-B ranks, not optimized jointly or separately for C/snapshot. Phase and supported-scope subgroup results are descriptive and did not choose a model. Any gains may reflect league-relative summaries, missingness patterns or season-dependent reliability; they do not establish pressure or causal motivation.\n\n'
    text+='## Auxiliary outcome effects across all 13 cells\n\n'
    text+=table(primary[(primary.contrast.isin(bc_labels))&(primary.aggregation=='micro')][['contrast','metric','difference','lower','upper']])+'\n\n'
    text+='![Paired auxiliary CE/RPS effects](05_comparisons/plots/auxiliary_ce_rps.png)\n\n'
    for label in bc_labels:text+=contrast_text(intervals,paired,label)+'\n\n'
    text+='Matched feature-by-goal interactions are reported alongside the main contrasts. Lower goal NLL alone is not outcome success. Three-class CE or RPS improvement alone does not establish improved draw prediction; draw CE and conditional winner contributions are retained separately.\n\n'
    text+='## Goal quality at outcome-selected checkpoints\n\n'
    text+=table(outer_goal[['model','full_marginal_poisson_nll','home_mae','away_mae','home_predicted_mean','home_observed_mean','away_predicted_mean','away_observed_mean','home_rate_q00','home_rate_q99','home_rate_q100','away_rate_q00','away_rate_q99','away_rate_q100']])+'\n\n'
    text+='Full NLL restores both exact factorial constants. The comparator uses fitting-only home/away sample means per league. Dormant B goal outputs are not a forecasting baseline. The objective is a sum of marginal losses; it makes no joint-distribution or independence claim. '
    text+='[Every goal score and rate distribution](05_comparisons/goal_scores_by_seed.csv) · [Goal calibration](05_comparisons/outer_goal_calibration.csv).\n\n'
    text+='### Side note: goal RMSE (curiosity only)\n\n'
    text+='Home and away goal RMSE are included solely out of curiosity. They do not contribute to model evaluation, checkpoint selection, model rankings or success criteria. '
    text+='For each side, RMSE is `sqrt(mean((predicted rate - observed goals)^2))`, in goals. Combined-fold values pool fixture squared errors before taking the square root. Each seed is scored separately, then its RMSE is averaged across seeds; probabilities and rates are never ensembled. '
    text+='The fitting-only goal-mean comparator is included, while dormant B goal heads remain excluded.\n\n'
    text+=table(outer_goal[['model','home_rmse','away_rmse']])+'\n\n'
    text+='## All outcomes, learning dynamics and cost\n\n'
    text+=table(raw[['model','aggregation','log_loss','rps','brier','draw_log_loss','draw_brier','winner_contribution','conditional_winner_log_loss','draw_auc','draw_ap']])+'\n\n'
    text+=table(cost)+'\n\n'
    text+=f'Total measured fitting time: {resources.fit_seconds.sum()/3600:.3f} hours; {int(resources.completed_updates.sum())} full-population updates. '
    text+='All runs used maximum 200 updates, patience 15, min_delta zero, earliest-best restoration and the unchanged AdamW/prior settings. Each arm uses its own inner-outcome-selected checkpoint. Training and validation outcome/goal/prior/total curves are saved separately; total objectives across beta values are not performance comparisons. Paired learning curves retain only updates observed in both runs, with no extrapolation or chosen favorable epoch.\n\n'
    text+='![Runtime, size and CUDA memory](05_comparisons/plots/resources.png)\n\n'
    text+='[Selected/completed updates and memory](05_comparisons/resources.csv) · [Common-update curve differences](05_comparisons/paired_learning_curves.csv). The stage reports link matched B/C outcome and goal curves. The resource evidence should be weighed against the paired outcome magnitudes above; a faster early curve is distinct from a lower selected validation minimum.\n\n'
    text+='## Scoring and uncertainty\n\n'
    text+='Seeds are scored separately and then averaged; probabilities are never ensembled and seeds are not treated as 3N independent fixtures. Outer micro uses amended fold weights 4,288/8,473 and 4,185/8,473. Macro combines folds by their original retained counts within each league, then weights 13 leagues equally. Brier is summed across three classes. Normalized RPS uses H/D/A order and factor 1/2: `0.5*((pH-I[H])^2+(pH+pD-I[H or D])^2)`. CE equals draw CE plus the non-draw-weighted conditional winner CE. Micro AUC/AP use concatenated fold fixtures within each seed; macro averages the per-league ranking scores.\n\n'
    text+='The paired calendar bootstrap uses 20,000 resamples, seed 20261027, Monday Europe/Berlin weeks, separate fold draws, common multiplicities across models/seeds and fixed original league/fold mixtures. Four-week blocks are primary; two/eight-week results are sensitivities. Weights were regenerated for the playoff-free cohort before fitting. Mean seed fixture losses enter resampling. All 75 declared CE/RPS contrasts and ten draw-CE contrasts are retained, with raw and secondary calibrated results. Intervals condition on fitted models/seeds, not the full adaptive research history. A small favorable RPS difference remains relevant evidence; a zero-crossing interval does not prove equivalence.\n\n'
    text+='Each per-league draw intercept uses only its model\'s own inner predictions after raw selection. Calibration never changes selection. Forty-four population-compatible outcome baselines were reused, six logistic models refitted and four frequency references recomputed; 26 per-league goal means use the amended fitting targets. No new baseline family was introduced.\n\n'
    text+='[All scores](05_comparisons/scores_by_seed.csv) · [All intervals](05_comparisons/paired_intervals.csv) · [Seed differences](05_comparisons/paired_seed_differences.csv) · [League differences](05_comparisons/paired_league_differences.csv) · [Fixture differences](05_comparisons/per_fixture_differences.parquet) · [Round differences](05_comparisons/per_round_differences.csv) · [Phase/support subgroups](05_comparisons/outer_subgroup_scores.csv).\n\n'
    text+='The authorized matrix is complete. Keep all additions optional and stop for review. No extra windows, seeds, beta values, later holdout training, deployment, merge or push was added.\n'
    publish(run,'summary',text)
    stages=('00_controls','01_countdown','02_rank_windows','03_rank_placement','04_combined','05_comparisons')
    for stage in stages:
        folder=run/stage;folder.mkdir(exist_ok=True)
        cells=core.CELL_TIES if stage=='05_comparisons' else tuple(c for c in core.CELL_TIES if core.stage_folder(*c.split('/'))==stage)
        data=raw[(raw.model.isin(cells))&(raw.aggregation=='micro')]
        body=f'# {stage.replace("_"," ")}\n\n'+table(data[['model','log_loss','rps','draw_log_loss','winner_contribution','conditional_winner_log_loss']])+'\n\n'
        selected_labels=[r['label'] for r in declared() if any(name in cells for name in r['terms'])]
        body+=table(primary[(primary.contrast.isin(selected_labels))&(primary.aggregation=='micro')][['contrast','metric','difference','lower','upper']])+'\n\n'
        body+=table(resources[resources.configuration.isin(cells)][['configuration','fold','seed','selected_update','completed_updates','raw_inner_ce','fit_seconds','parameters']])+'\n\n'
        if stage!='05_comparisons':
            for cell in cells:
                if '_B/' not in cell:continue
                mode,route=cell.split('/');stem=mode.removesuffix('_B')+'__'+route
                body+=f'## {mode.removesuffix("_B")} / {route}: matched B/C\n\n![Outcome and goal curves](../05_comparisons/plots/{stem}_learning.png)\n\n![Common-update paired curves](../05_comparisons/plots/{stem}_paired.png)\n\n'
        body+='All figures use the regular-season cohort. Every arm is assessed at its own inner-outcome-selected checkpoint. See the [complete report](../summary.html) for native semantics, shared-window choices, full goal diagnostics, unsupported coverage, costs and interpretation limits.\n'
        publish(folder,'report',body)
    core.write_json(run/'REPORT.json',dict(status='reported',fits=156,resumed=resumed,failed_attempts=failed,
        recommendation=decision['working_recommendation'],scored_seeds=True,probability_ensemble=False,
        goal_rmse=dict(purpose='curiosity_only',used_for_model_evaluation=False,used_for_selection=False,
            fold_aggregation='pool_fixture_squared_errors_before_square_root',seed_aggregation='mean_of_separately_scored_seeds'),
        selection_sha256=core.digest(run/'SELECTION.json'),completed_at=pd.Timestamp.now(tz='UTC').isoformat()))


def audit(run):
    import torch
    run=Path(run);p,decision,resources,curves,fits=collect(run)
    assert len(fits)==156 and len(resources)==156
    for fit in fits:
        folder=run/fit['job']['path'];found=next(a for a in reversed(sorted(folder.glob('attempt_*'))) if (a/'last_training.pt').exists())
        receipt=json.loads((found/'last_training.json').read_text());assert receipt['identity']==fit['identity']
        assert receipt['sha256']==core.digest(found/'last_training.pt')
        state=torch.load(found/'last_training.pt',map_location='cpu',weights_only=True)
        assert state['active']['step']==fit['summary']['attempts'][0]['steps']
        assert state['active']['best_step']==fit['summary']['best_step']
        assert state['active']['backend']['optimizer']['state']
        semantics=state['active']['backend']['graph_semantics'];cfg=core.job_config(run,fit['job'])
        assert semantics['goal_auxiliary']['beta']==cfg.goal_auxiliary.beta
        assert semantics['sender_state_mode']=='updated'
    for fold in core.FOLDS:
        for seed in core.SEEDS:
            for cell in [c for c in core.CELL_TIES if '_B/' in c]:
                pair=[f for f in fits if f['job']['fold']==fold and f['job']['seed']==seed and f['job']['configuration'] in (cell,cell.replace('_B/','_C/'))]
                assert len(pair)==2 and pair[0]['initial_digest']==pair[1]['initial_digest'] and pair[0]['parameters']==pair[1]['parameters']
    protected=json.loads((run/'shared/checks/protected_artifacts.json').read_text())
    for path,expected in protected.items():assert core.digest(core.ROOT/path)==expected,path
    intervals=pd.read_csv(run/'05_comparisons/paired_intervals.csv');assert len(intervals)==5760
    assert intervals.replicates.eq(20000).all() and intervals.undefined_replicates.eq(0).all()
    scores=pd.read_csv(run/'05_comparisons/scores_mean.csv')
    pairs={r['label']:r['terms'] for r in declared()}
    for row in intervals.itertuples():
        subset=scores[(scores.fold==row.fold)&(scores.split=='outer')&(scores.view==row.view)&(scores.aggregation==row.aggregation)]
        expected=sum(sign*subset.loc[subset.model.eq(name),row.metric].iloc[0] for name,sign in pairs[row.contrast].items())
        np.testing.assert_allclose(row.difference,expected,rtol=1e-11,atol=1e-12)
    for job in p['matrix']:
        result=json.loads((run/job['path']/'result.json').read_text())
        assert pd.Timestamp(result['evaluated_at'])>=pd.Timestamp(decision['sealed_at'])
        if job['route']=='CD_DW':
            started=json.loads((run/job['path']/'attempt_01/attempt.json').read_text())
            assert started['identity']['initial']==core.digest(core.initial_path(run,job))
    for folder in ('00_controls','01_countdown','02_rank_windows','03_rank_placement','04_combined','05_comparisons'):
        for ext in ('md','html'):assert (run/folder/f'report.{ext}').stat().st_size>0
    core.write_json(run/'shared/checks/final_audit.json',dict(status='passed',fits=156,protected_files=len(protected),
        playoff_targets=0,playoff_history=0,probability_and_independent_rps_audits=True,
        continuations_and_paired_initialization_verified=True,raw_selection_before_outer=True,all_5760_contrast_points_reconciled=True))
    update_research_log(run,decision,resources,scores)
    excluded={'COMPLETE.json','PROGRESS.json','STATUS.md','runner.log','runner_attached.log','runner_error.log','audit.log','execution.lock'}
    files={path.relative_to(run).as_posix():core.digest(path) for path in run.rglob('*')
        if path.is_file() and path.name not in excluded and not path.name.endswith('.tmp')}
    core.write_json(run/'COMPLETE.json',dict(status='complete_reviewed',fits=156,files=files,
        completed_at=pd.Timestamp.now(tz='UTC').isoformat(),recommendation=decision['working_recommendation']))
    print(json.dumps(dict(status='audited',fits=156,protected_files=len(protected))),flush=True)


def update_research_log(run,decision,resources,scores):
    """Publish a completion entry only after the saved-prediction audit succeeds."""
    run=Path(run);marker=f'<!-- completed:{run.name} -->'
    micro=scores[(scores.model=='selected')&(scores.fold=='combined')&(scores.split=='outer')&
        (scores.view=='raw')&(scores.aggregation=='micro')].iloc[0]
    windows=json.loads((run/'WINDOW_SELECTION.json').read_text())['selected']
    note=f'\n\n{marker}\n## Season phase and form-rank study completed\n\n'
    note+=f'All 156 regular-season fits completed and passed the saved-prediction, continuation, cutoff and prior-artifact audits. '
    note+=f'The common B-selected windows are {windows}; latest-fold inner selection recommends `{decision["working_recommendation"]}`. '
    note+=f'The fold-local selected procedure scores combined raw outer micro CE {micro.log_loss:.6f} and normalized RPS {micro.rps:.6f} over 8,473 retained fixtures, averaging separately scored seeds. '
    note+=f'Measured fitting time was {resources.fit_seconds.sum()/3600:.3f} hours over {int(resources.completed_updates.sum())} full-population updates.\n\n'
    note+='All 75 CE/RPS contrasts, ten draw-loss contrasts, 13 matched auxiliary effects, goal-rate diagnostics, native coverage and phase diagnostics are in the '
    note+=f'[complete report](../../experiments/{run.name}/summary.html). No playoff enters targets or history. '
    note+='Ranks remain explicitly unsupported in the declared Scottish/curtailed scopes. Goal improvement alone is not outcome success; these repeatedly inspected periods remain exploratory. Stop for review; no push, merge or extra experiment.\n'
    path=core.ROOT/'docs/analytics/gat_temporal_research.md'
    if marker not in path.read_text(encoding='utf-8'):
        with path.open('a',encoding='utf-8') as stream:stream.write(note)
    local=core.ROOT/'docs/analytics/gat_phase_form_rank_20261027.md'
    if marker not in local.read_text(encoding='utf-8'):
        with local.open('a',encoding='utf-8') as stream:stream.write(note)
