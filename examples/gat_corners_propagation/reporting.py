"""Frozen result collection with compact, self-contained visual reports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import core,metrics,selection,analysis,execution,diagnostics
from .contrasts import declared
from gat_phase_form_rank.population import assert_regular
from gat_suite.reporting import table
from gat_cross_league.reporting import audit_predictions
from . import visuals
from .visuals import publish

SCORE_COLUMNS=['model','log_loss','rps','draw_log_loss','brier','draw_brier','winner_contribution','conditional_winner_log_loss','predicted_draw','observed_draw']

LIMITS='''COR_FA measures the paired corners-for/against block; it does not separate those two coordinates. PRIOR retains direct historical aggregation, trainable opponent priors and direct opponent covariates. It is a layer-zero sender control, not a no-history model. There is no combined corners × PRIOR arm, so their interaction is untested. The retained two-layer time_features encoder uses updated opponent states in REF/COR_FA; this is not a test of the separate historical-state encoder.

C/E1 versus B/N changes both auxiliary supervision and rank context. A three-way CE gain does not establish a draw gain. Fixed budgets and cap hits do not establish optimally tuned performance. The full-match statistic availability proxy and repeated inspection of these development periods limit generalization claims. Fold 2 inner includes the previously observed fold 1 outer period. Intervals are pointwise, conditional on fitted models and periods; an interval crossing zero is not proof of equivalence. Stronger claims require a separately declared chronological evaluation.'''

def details(title,body):return f'<details><summary>{title}</summary>\n\n{body}\n\n</details>\n\n'

def preparation_report(run):
    run=Path(run);root=run/'00_preparation';coverage=pd.read_csv(root/'corner_coverage.csv')
    visuals.diagram(root);visuals.coverage(root,coverage)
    checks=json.loads((root/'correctness.json').read_text());source=json.loads((root/'corner_sources.json').read_text())
    support=coverage.query("split=='allowed_history'").groupby('field',as_index=False)[['rows','observed','zero','missing','joint_observed']].sum()
    text='# Preparation: two controlled questions\n\n'
    text+='**Ready for the declared matrix:** 18 compatible references, 18 corner additions and 18 layer-zero sender controls. All 54 keep width 32, two graph layers, the parent populations and original issuance cutoffs. No playoff or split-stage fixtures enter the graphs or targets.\n\n'
    text+='![Experiment design](design.svg)\n\n'
    text+='## Does the corner source preserve the accepted experiment?\n\nThe join appends only full-match corners for and against, with independent missing masks. All existing columns, dtypes, row order, target labels, shots, goals, corrected ranks and countdown remain exact. No missing corner values remove observations.\n\n'
    text+='![Corner coverage](corner_coverage.svg)\n\n'+table(support)+'\n\n'
    text+=f'Native sources cover {len(source["sources"])} league-seasons. '+source['availability']+'\n\n'
    text+='## What is preserved and what changes?\n\n'
    text+='| Condition | Input change | Sender in K and V | New parameters | Records |\n|---|---|---|---:|---:|\n| REF | None | Updated | 0 | 18 reused |\n| COR_FA | Corners for/against and masks in every E/U | Updated | 1,024 | 18 new |\n| PRIOR | None | Trainable layer-zero prior | 0 | 18 new |\n\n'
    text+='REF and PRIOR retain the exact parent store identity. COR_FA uses a separate enriched store. Common scales and all canonical untrained parameters are copied from each matching parent recipe/fold/seed. Only new corner columns start at zero, with exact semantic column mapping. New scales use deduplicated actual fitting history and its release bounds.\n\n'
    text+=f'All {checks["reused"]} archived models reload against their original store. Selected outcome probabilities match saved records; C/E1 goal rates and target orientation are also checked. Real initial corner-model logits and rates match REF within rtol 1e-6 / atol 1e-7. PRIOR intentionally need not match the two-layer REF output.\n\n'
    text+='Focused CPU/CUDA tests cover asymmetric 6–4 corners and 2–1 goals, zeros and partial missingness, delayed releases and cache reuse, future/target exclusion, semantic initialization, new-column learning, independent sender-key and sender-value interventions, prior gradients, one-layer parity, goal routing, resumption and persistence. [Focused checks](focused_tests_passed.log).\n\n'
    text+=details('Exact populations and preservation evidence',table(pd.DataFrame(checks['populations']))+'\n\n[Compatibility records](reuse.json) · [Scalers](scaler_union.json) · [Coverage by league/season/split](corner_coverage.csv) · [Parent artifact hashes](parent_artifacts.json)')
    text+='The predeclared training rule is AdamW, maximum 200 full-population updates, patience 15, min_delta 0, earliest best restored, raw all-13-league inner outcome CE only. Selection and all checkpoint receipts must be sealed before any new outer predictions. No stage can eliminate the next.\n'
    publish(root,'REPORT',text)

def interim(run,stage):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text());jobs=[j for j in p['matrix'] if j['stage']==stage]
    resources,_=fit_rows(run,jobs);folder=run/core.STAGES[core.CONDITIONS[stage-1]]
    if resources.empty:return
    resources.to_csv(folder/'inner_execution.csv',index=False)
    means=resources.groupby(['configuration','fold'],as_index=False).agg(inner_ce=('raw_inner_ce','mean'),seeds=('seed','count'),parameters=('parameters','mean'),selected_updates=('selected_update','mean'),completed_updates=('completed_updates','mean'),warm_seconds=('warm_update_seconds','mean'))
    means.to_csv(folder/'inner_summary.csv',index=False);visuals.inner_chart(folder,means)
    text=f'# Stage {stage}: {core.CONDITIONS[stage-1]} inner results\n\n{len(resources)}/18 records available: {int(resources.reused.sum())} reused and {int((~resources.reused).sum())} new. The fixed matrix continues regardless of this ranking.\n\n'
    text+='![Inner outcome CE](inner_scores.svg)\n\n'+table(means)+'\n\nOnly complete three-seed cells can enter final selection. All new outer predictions wait for the common checkpoint/selection seal.\n'
    publish(folder,'INTERIM',text)

def effect_sentence(row):
    return (f'{row.difference:+.6f} (95% interval {row.lower:+.6f} to {row.upper:+.6f}); '
        f'negative in {row.fold_seed_pairs_improved}/6 fold–seed pairs, {row.combined_seeds_improved}/3 pooled seeds and {row.leagues_improved}/13 leagues')

def report(run):
    run=Path(run);p,decision,resources,curves=collect(run);root=run/'04_comparisons';root.mkdir(exist_ok=True)
    resources.to_csv(root/'resources.csv',index=False)
    pd.concat([c.assign(job_id=j['job_id'],configuration=j['configuration'],condition=j['condition'],fold=j['fold'],seed=j['seed']) for j,c in curves],ignore_index=True).to_csv(root/'learning_curves.csv',index=False)
    paired=paired_curves(curves);paired.to_csv(root/'paired_learning_curves.csv',index=False)
    models={phase:analysis.load_models(run,phase) for phase in ('fit','inner','outer')}
    scores=pd.concat([analysis.score_models(models[phase],phase) for phase in models],ignore_index=True);scores.to_csv(root/'scores_by_seed.csv',index=False)
    grouping=['model','fold','split','view','aggregation','competition_id']
    means=scores.groupby(grouping,as_index=False)[['count',*analysis.NUMERIC]].mean();means.to_csv(root/'scores_mean.csv',index=False)
    intervals=analysis.paired_intervals(run,models['outer'])
    seeds=analysis.paired_details(run,models['outer'],scores.loc[scores.split.eq('outer')])
    leagues=analysis.paired_leagues(means);leagues.to_csv(root/'paired_league_differences.csv',index=False)
    contrasts=contrast_summary(intervals,seeds,leagues);contrasts.to_csv(root/'contrast_summary.csv',index=False)
    goals=pd.concat([diagnostics.model_diagnostics(run,models[phase],phase) for phase in models],ignore_index=True)
    goal_means=goals.groupby(['model','fold','split','aggregation','competition_id'],as_index=False).mean(numeric_only=True);goal_means.to_csv(root/'goal_scores_mean.csv',index=False)
    plots=root/'plots';visuals.diagram(plots);visuals.outcome_figures(plots,means,intervals,leagues,resources);visuals.learning(plots,curves,paired)
    raw=means.query("split=='outer' and fold=='combined' and view=='raw' and aggregation=='micro'")
    neural=raw[raw.model.isin(core.CELL_TIES)];selected=raw.loc[raw.model.eq('selected')].iloc[0]
    retrospective={metric:neural.loc[neural[metric].idxmin(),'model'] for metric in ('log_loss','rps','draw_log_loss')}
    new=int((~resources.reused).sum());reused=int(resources.reused.sum());cap=int(resources.cap_hit.sum())
    choices=pd.DataFrame([dict(fold=f,recipe=r,condition=decision['restricted'][f][r].split('/')[-1],inner_ce=decision['scores'][f][decision['restricted'][f][r]]) for f in core.FOLDS for r in core.RECIPES])
    choices.to_csv(root/'within_recipe_selections.csv',index=False)
    resource_means=resources.groupby('configuration',as_index=False).agg(parameters=('parameters','mean'),selected_updates=('selected_update','mean'),completed_updates=('completed_updates','mean'),cap_hits=('cap_hit','sum'),warm_seconds=('warm_update_seconds','mean'),fit_minutes=('fit_seconds',lambda x:x.mean()/60),cuda_allocated_gib=('allocated_gib','max'),cuda_reserved_gib=('reserved_gib','max'),rss_gib=('rss_gib','max'))
    resource_means.to_csv(root/'resources_mean.csv',index=False)
    # The machine-readable report states both the sealed procedure and retrospective leaders.
    report_data=dict(status='reported',represented=54,new_fits=new,reused=reused,selected=decision['selected'],within_recipe=decision['restricted'],
        selected_outer={k:float(selected[k]) for k in ('log_loss','rps','draw_log_loss')},recommendation=decision['working_recommendation'],retrospective_leaders=retrospective,
        goal_rmse=dict(purpose='curiosity_only',used_for_model_evaluation=False,used_for_selection=False),selection_sha256=core.digest(run/'SELECTION.json'),cap_hits=cap,
        new_fit_hours=float(resources.new_fit_seconds.sum()/3600),peak_cuda_allocated_gib=float(resources.allocated_gib.max()),contrasts=contrasts.to_dict('records'))
    core.write_json(run/'REPORT.json',report_data)
    text='# Final study: corners and opponent-state propagation\n\n'
    text+=f'**Completed: {new} new fits and {reused} reused references.** The procedure selected by inner validation scores **{selected.log_loss:.6f} H/D/A CE**, **{selected.rps:.6f} RPS** and **{selected.draw_log_loss:.6f} draw CE** on the combined 8,473 outer fixtures. Lower is better. Each seed is scored separately.\n\n'
    text+='![Study design](04_comparisons/plots/design.svg)\n\n'
    text+='## 1. Does adding corners help?\n\nCOR_FA − REF: a negative difference favors the corner block.\n\n'
    text+='![Corners effects with intervals](04_comparisons/plots/corners_added.svg)\n\n'
    for pair in declared():
        if pair['kind']!='corners_added':continue
        ce=contrasts[(contrasts.contrast==pair['label'])&(contrasts.metric=='log_loss')].iloc[0]
        text+=f'**{visuals.short(pair["recipe"])}:** H/D/A CE {effect_sentence(ce)}.\n\n'
    text+='## 2. Does updated opponent-state propagation help?\n\nREF − PRIOR: a negative difference favors updating the sender state. PRIOR still aggregates direct historical matches and retains opponent priors and fixture covariates.\n\n'
    text+='![Updated sender effects with intervals](04_comparisons/plots/updated_sender_added.svg)\n\n'
    for pair in declared():
        if pair['kind']!='updated_sender_added':continue
        ce=contrasts[(contrasts.contrast==pair['label'])&(contrasts.metric=='log_loss')].iloc[0]
        text+=f'**{visuals.short(pair["recipe"])}:** H/D/A CE {effect_sentence(ce)}.\n\n'
    text+='## 3. Absolute scores and the selected procedure\n\n![Absolute outer CE RPS and draw CE](04_comparisons/plots/outer_scores.svg)\n\n'
    display=raw[raw.model.isin([*core.CELL_TIES,'selected'])][['model','log_loss','rps','draw_log_loss']].sort_values('log_loss').copy();display.model=display.model.map(visuals.short)
    text+=table(display)+'\n\n'
    text+='The following choices were sealed using each fold’s own inner outcome CE. The outer leaderboard above is retrospective and cannot replace them. Exact ties prefer REF, then PRIOR, then COR_FA; recipe ties prefer B/N, C/E1, then B/CD_DW.\n\n'+table(choices)+'\n\n'
    text+=table(pd.DataFrame([dict(fold=f,overall_selected=decision['selected'][f],inner_ce=decision['scores'][f][decision['selected'][f]]) for f in core.FOLDS]))+'\n\n'
    text+=f'For continuity, carry **{decision["working_recommendation"]}**, the latest-fold inner choice, as the working reference pending a new chronological evaluation. Retrospective outer leaders: CE **{visuals.short(retrospective["log_loss"])}**; RPS **{visuals.short(retrospective["rps"])}**; draw CE **{visuals.short(retrospective["draw_log_loss"])}**. These may differ because the selection population is different.\n\n'
    text+='## 4. Draws, winners and consistency\n\n![CE decomposition](04_comparisons/plots/ce_decomposition.svg)\n\nH/D/A CE equals draw CE plus the unconditional winner contribution. Conditional winner CE is computed only among non-draws; multiply it by their observed fraction to obtain the contribution.\n\n'
    text+='![League consistency](04_comparisons/plots/league_consistency.svg)\n\n'
    text+=details('All six contrasts: effect size, uncertainty and consistency',table(contrasts[['contrast','metric','difference','lower','upper','fold_seed_pairs_improved','combined_seeds_improved','leagues_improved']]))
    sensitivity=intervals.query("fold=='combined' and view=='raw' and aggregation=='micro'")
    text+=details('Block-length sensitivity: two, four and eight weeks',table(sensitivity[['contrast','metric','block_weeks','difference','lower','upper']]))
    text+='The paired intervals reuse all 20,000 accepted calendar-block draws. Four-week blocks are primary; two/eight-week intervals show sensitivity. [Every matched fold/seed](04_comparisons/paired_seed_differences.csv) and [league difference](04_comparisons/paired_league_differences.csv) are retained, including mixed directions. Raw scores are primary; inner-only draw calibration is a separate diagnostic.\n\n'
    text+='## 5. Runtime, capacity and convergence\n\n![Compute and convergence](04_comparisons/plots/resources.svg)\n\n'
    text+=f'The new fits used {resources.new_fit_seconds.sum()/3600:.2f} aggregate fitting hours. Peak allocated CUDA memory was {resources.allocated_gib.max():.2f} GiB. {cap}/54 records reached 200 updates. COR_FA adds exactly 1,024 parameters; PRIOR has the same parameter count as REF. REF runtime is archived parent timing, not new computation.\n\n'
    text+=table(resource_means[['configuration','parameters','selected_updates','completed_updates','cap_hits','warm_seconds','fit_minutes']])+'\n\n'
    text+='Each run restores its own best inner checkpoint. Paired curves below show only updates observed in both runs; they help distinguish optimization speed from a better achieved minimum under this fixed budget. No stopped run is extrapolated.\n\n'
    for recipe in core.RECIPES:
        for fold in core.FOLDS:
            text+=details(f'{visuals.short(recipe)} · {fold}: outcome and auxiliary curves',f'![Learning curves](04_comparisons/plots/learning_{recipe.replace("/","_")}_{fold}.svg)')
    for i,pair in enumerate(declared()):text+=details(pair['label']+' · common-update comparison',f'![Paired learning curve](04_comparisons/plots/paired_learning_{i+1}.svg)')
    text+='## 6. Goal diagnostics: C/E1 only\n\nGoal supervision stays attached at beta 0.1 in C/E1. Goal metrics never select a checkpoint or configuration. B heads are dormant and their untrained rates are excluded. Full marginal Poisson NLL includes the exact log-factorial terms. Goal RMSE is a curiosity only, not a model-evaluation or selection criterion.\n\n'
    target=goal_means.query("fold=='combined' and split=='outer' and aggregation=='micro'")
    target=target[target.model.str.startswith('time_C/')|target.model.eq('fitting_goal_mean')]
    text+=table(target[['model','full_marginal_poisson_nll','home_mae','away_mae','home_rmse','away_rmse','home_predicted_mean','away_predicted_mean','home_observed_mean','away_observed_mean']])+'\n\n'
    text+='Rates from all six reused C references are preserved. The constant-rate comparator uses fitting targets only. [Goal distributions and calibration](04_comparisons/outer_goal_scores.csv) include rates, quantiles and extremes; errors are pooled across folds before RMSE, then independently scored seeds are averaged.\n\n'
    text+='## 7. Limits and final recommendation\n\n'+LIMITS+'\n\n'
    text+='Retain the sealed inner-selected working reference and the six paired findings as the final result of this branch. The cost table and interval magnitudes should guide whether any measured gain warrants carrying extra features. There is no automatic deeper model, wider sweep, longer budget, deployment, push or merge. Stop for review.\n\n'
    text+=details('Metrics, exact artifacts and audit trail','Combined micro weights are 4,288/8,473 and 4,185/8,473. Macro pools folds within each league, then averages all 13 leagues equally. Probability columns are home/draw/away, mapped from native labels 1/0/−1. RPS is half the sum of the two cumulative squared errors.\n\n'+table(raw[SCORE_COLUMNS])+'\n\n[Preparation](00_preparation/REPORT.html) · [Reference stage](01_references/REPORT.html) · [Corners stage](02_corners/REPORT.html) · [Propagation stage](03_propagation/REPORT.html) · [All scores by seed](04_comparisons/scores_by_seed.csv) · [All intervals](04_comparisons/paired_intervals.csv) · [Resource records](04_comparisons/resources.csv) · [Protocol](PROTOCOL.json) · [Sealed selections](SELECTION.json)')
    publish(run,'REPORT',text)
    for condition in core.CONDITIONS:
        folder=run/core.STAGES[condition];cells=[c for c in core.CELL_TIES if c.endswith('/'+condition)]
        question={'REF':'How do the compatible archived shots-for references score?','COR_FA':'Does adding the paired corner block improve each retained recipe?','PRIOR':'Does updated sender propagation improve each retained recipe over layer-zero senders?'}[condition]
        body=f'# {condition}: {question}\n\n'
        body+=('18 immutable references were reused, including saved C/E1 goal rates.' if condition=='REF' else '18 new fits completed with the fixed training budget and their own inner-selected checkpoints.')+'\n\n'
        body+=table(raw[raw.model.isin(cells)][['model','log_loss','rps','draw_log_loss']])+'\n\n'
        if condition!='REF':
            kind='corners_added' if condition=='COR_FA' else 'updated_sender_added'
            body+=f'![Paired effect](../04_comparisons/plots/{kind}.svg)\n\n'
            for row in contrasts[(contrasts.kind==kind)&(contrasts.metric=='log_loss')].itertuples():body+=f'**{row.contrast}:** {effect_sentence(row)}.\n\n'
            body+='Negative means COR_FA improves REF for corners; negative means REF improves PRIOR for propagation.\n\n'
        else:body+='![All nine conditions](../04_comparisons/plots/outer_scores.svg)\n\nCompatible reference weights, preprocessing, source identity, canonical initialization, saved fixture orientations and probabilities were checked before fitting. Their timing is archived.\n\n'
        body+=details('Execution and checkpoint choices',table(resource_means[resource_means.configuration.isin(cells)]))
        for recipe in core.RECIPES:
            for fold in core.FOLDS:body+=details(f'{visuals.short(recipe)} · {fold} learning curves',f'![Learning curves](../04_comparisons/plots/learning_{recipe.replace("/","_")}_{fold}.svg)')
        body+='[Overall selected procedure and uncertainty](../REPORT.html). '+LIMITS+'\n'
        publish(folder,'REPORT',body)
    publish(root,'REPORT','# Six paired comparisons\n\nNegative corners_added = COR_FA − REF favors corners. Negative updated_sender_added = REF − PRIOR favors updated sender propagation.\n\n![Corners](plots/corners_added.svg)\n\n![Propagation](plots/updated_sender_added.svg)\n\n'+table(contrasts)+'\n\n[Complete interpretation and selected procedure](../REPORT.html). All raw/calibrated fold, seed, league and block-length records are preserved alongside this report.\n')

def fit_rows(run,jobs):
    rows=[];curves=[]
    for job in jobs:
        origin=core.artifact_folder(run,job)
        if not (origin/'fit.json').exists():continue
        fit=core.read_fit(run,job);curve=pd.read_csv(origin/'training.csv',float_precision='round_trip');execution.verify_progress(curve,fit['summary'])
        timing=fit['training'];memory=timing['memory']
        rows.append(dict(**job,cap_hit=len(curve)==200,selected_update=fit['summary']['best_step'],completed_updates=len(curve),parameters=fit['parameters'],
            raw_inner_ce=fit['selection_score'],fit_seconds=timing['fit_seconds'],new_fit_seconds=0. if job['reused'] else timing['fit_seconds'],
            warm_update_seconds=fit['warm_update_seconds'],preparation_seconds=timing['preparation_seconds'],
            allocated_gib=timing['cuda_allocated_peak']/2**30,reserved_gib=timing['cuda_reserved_peak']/2**30,
            rss_gib=memory['sampled_peak_rss_bytes']/2**30,private_gib=memory['private_bytes']/2**30,attempts=fit['attempts']))
        curves.append((job,curve))
    return pd.DataFrame(rows),curves


def collect(run):
    run=Path(run);core.verify_reporting_gate(run);p,store=core.load(run,frozen=True);decision=selection.verify_gate(run)
    resources,curves=fit_rows(run,p['matrix']);assert len(resources)==54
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
            for key in ('fold','seed','configuration','recipe','condition','embedding_dim','shot_condition'):
                assert pred[key].eq(job[key]).all(),f'Prediction identity mismatch: {key}'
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
            else:
                assert pred[['lambda_home','lambda_away']].notna().all().all()
                np.testing.assert_array_equal(pred[['goals_home','goals_away']],expected[['goals_for','goals_against']])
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
    intervals=pd.read_csv(run/'04_comparisons/paired_intervals.csv');assert len(intervals)==648 and intervals.replicates.eq(20000).all()
    scores=pd.read_csv(run/'04_comparisons/scores_mean.csv');pairs={r['label']:r['terms'] for r in declared()}
    for row in intervals.itertuples():
        subset=scores[(scores.fold==row.fold)&(scores.split=='outer')&(scores.view==row.view)&(scores.aggregation==row.aggregation)]
        expected=sum(sign*subset.loc[subset.model.eq(name),row.metric].iloc[0] for name,sign in pairs[row.contrast].items())
        np.testing.assert_allclose(row.difference,expected,atol=1e-12,rtol=1e-11)
    protected=json.loads((run/'00_preparation/parent_artifacts.json').read_text())
    for path,expected in protected.items():assert core.digest(core.ROOT/path)==expected,path
    for folder in ('00_preparation',*core.STAGES.values(),'04_comparisons'):
        for suffix in ('md','html'):assert (run/folder/f'REPORT.{suffix}').stat().st_size>0
    report=json.loads((run/'REPORT.json').read_text());marker=f'<!-- completed:{run.name} -->'
    note=f'\n\n{marker}\n## Final corners and sender-propagation study completed\n\n54 represented records (36 new, 18 reused), width 32, three recipes and three conditions completed the declared protocol. '
    note+=f'Selections: {decision["selected"]}. Selected outer raw scores: {report["selected_outer"]}. '
    note+=f'Inherited rank context, native corner joins and sender mechanism, original cutoffs, initialization parity, resumable training and all paired contrasts passed verification. [Report](../../experiments/{run.name}/REPORT.html). Goal RMSE remains curiosity only. Stop for review; exploratory periods, no push or merge.\n'
    log=core.ROOT/'docs/analytics/gat_temporal_research.md'
    if marker not in log.read_text(encoding='utf-8'):
        with log.open('a',encoding='utf-8') as stream:stream.write(note)
    core.write_json(run/'00_preparation/final_audit.json',dict(status='passed',records=54,new_fits=36,reused=18,protected_artifacts=len(protected),contrasts_reconciled=648,playoff_targets=0,playoff_history=0,selection_before_new_outer=True))
    # Live Windows byte-range locks and append-only worker logs are operational,
    # not immutable scientific artifacts. Never attempt to hash a locked file.
    excluded={'COMPLETE.json','PROGRESS.json','STATUS.md'}
    files={f.relative_to(run).as_posix():core.digest(f) for f in run.rglob('*') if f.is_file() and f.name not in excluded and f.suffix not in ('.lock','.log','.tmp') and '__pycache__' not in f.parts}
    core.write_json(run/'COMPLETE.json',dict(status='complete_reviewed',represented=54,new_fits=36,reused=18,files=files,completed_at=pd.Timestamp.now(tz='UTC').isoformat(),recommendation=decision['working_recommendation']))
