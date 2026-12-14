"""Scored-seed aggregation and the predeclared paired calendar contrasts."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import core,metrics,selection
from .contrasts import declared
from gat_rest_propagation.analysis import align,stratum_samples,combine_strata

MODELS=(*core.CELL_TIES,'time_B/D_SELECTED','time_C/D_SELECTED','selected',
        'selected_B_only','selected_C_only','selected_time','selected_snapshot',
        'pooled_logistic','league_logistic','league_frequency')
NUMERIC=(*metrics.NAMES,'non_draw_fraction','observed_draw')


def load_models(run,phase):
    run=Path(run);p,_=core.load(run,frozen=True);gate=selection.verify_gate(run)
    windows=selection.verify_window_gate(run)['selected'];models={}
    for fold in core.FOLDS:
        expected=core.populations(run,fold)[phase]
        for name in core.CELL_TIES:
            jobs=sorted([j for j in p['matrix'] if j['fold']==fold and j['configuration']==name],key=lambda j:j['seed'])
            assert [j['seed'] for j in jobs]==list(core.SEEDS)
            models[fold,name]=[align(pd.read_parquet(run/j['path']/f'{phase}_predictions.parquet'),expected) for j in jobs]
        for q in ('B','C'):models[fold,f'time_{q}/D_SELECTED']=models[fold,f'time_{q}/D{windows[fold]}']
        models[fold,'selected']=models[fold,gate['selected'][fold]]
        for name,choice in gate['restricted'][fold].items():models[fold,f'selected_{name}']=models[fold,choice]
        root=run/'shared/baselines'/fold
        models[fold,'pooled_logistic']=[align(pd.read_parquet(root/'logistic_pooled'/f'{phase}_predictions.parquet'),expected)]
        for name,method in [('league_logistic','logistic'),('league_frequency','frequency')]:
            frame=pd.concat([pd.read_parquet(root/f'{method}_{league}'/f'{phase}_predictions.parquet') for league in p['competitions']],ignore_index=True)
            models[fold,name]=[align(frame,expected)]
    return models


def score_models(models,phase):
    """Concatenate folds within seeds; never concatenate or ensemble seeds."""
    rows=[]
    for name in MODELS:
        seed_count=len(models['fold_1',name]);assert seed_count==len(models['fold_2',name])
        for i in range(seed_count):
            seed=core.SEEDS[i] if seed_count==3 else 0
            frames={fold:models[fold,name][i] for fold in core.FOLDS}
            frames['combined']=pd.concat(list(frames.values()),ignore_index=True)
            for fold,frame in frames.items():
                for view in ('raw','calibrated'):
                    by_league=[]
                    for league,part in frame.groupby('competition_id'):
                        values=metrics.scores(part,view);by_league.append(values)
                        rows.append(dict(model=name,seed=seed,fold=fold,split=phase,view=view,aggregation='league',competition_id=league,
                            count=len(part),**{k:values[k] for k in NUMERIC}))
                    if len(by_league)!=13:raise ValueError('Macro must contain all 13 declared leagues.')
                    micro=metrics.scores(frame,view)
                    macro={k:float(np.mean([v[k] for v in by_league])) for k in NUMERIC}
                    for aggregation,values in [('micro',micro),('macro',macro)]:
                        rows.append(dict(model=name,seed=seed,fold=fold,split=phase,view=view,aggregation=aggregation,competition_id=0,
                            count=len(frame),**{k:values[k] for k in NUMERIC}))
    return pd.DataFrame(rows)


def paired_intervals(run,models):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text());rows=[]
    for view in ('raw','calibrated'):
        for length in (4,2,8):
            for metric in ('log_loss','rps','draw_log_loss'):
                pairs=[r for r in declared() if metric in r['metrics']]
                names=sorted({name for pair in pairs for name in pair['terms']});cached={}
                for fold in core.FOLDS:
                    base=run/'shared/bootstrap'/fold
                    week=np.load(base/'fixture_week.npy');weights=np.load(base/f'blocks_{length}.npy').astype(float)
                    for name in names:
                        frame=models[fold,name][0]
                        loss=np.mean([f[f'{view}_{metric}'].to_numpy() for f in models[fold,name]],axis=0)
                        cached[fold,name]=stratum_samples(loss,frame.competition_id,week,weights,p['competitions'])
                for name in names:cached['combined',name]=combine_strata(*zip(*(cached[fold,name] for fold in core.FOLDS)))
                for pair in pairs:
                    for fold in (*core.FOLDS,'combined'):
                        point=sum(sign*cached[fold,name][0] for name,sign in pair['terms'].items())
                        sample=sum(sign*cached[fold,name][1] for name,sign in pair['terms'].items())
                        count=cached[fold,next(iter(pair['terms']))][2]
                        for aggregation,mix in [('micro',count/count.sum()),('macro',np.full(len(count),1/len(count)))]:
                            distribution=sample@mix;lower,upper=np.quantile(distribution,[.025,.975])
                            rows.append(dict(contrast=pair['label'],fold=fold,view=view,block_weeks=length,metric=metric,aggregation=aggregation,
                                difference=float(point@mix),lower=float(lower),upper=float(upper),replicates=len(distribution),undefined_replicates=0))
                print(json.dumps(dict(stage='paired_intervals',view=view,block=length,metric=metric)),flush=True)
    result=pd.DataFrame(rows);assert len(result)==5760
    result.to_csv(run/'05_comparisons/paired_intervals.csv',index=False);return result


def paired_details(run,models,scores):
    run=Path(run);fixtures=[];seeds=[]
    indexed=scores.loc[scores.aggregation.isin(['micro','macro'])].set_index(['model','seed','fold','view','aggregation'])
    for pair in declared():
        terms=pair['terms']
        for fold in core.FOLDS:
            first=models[fold,next(iter(terms))][0]
            for view in ('raw','calibrated'):
                frame=first[[*core.MATCH_KEYS,'round_stage','round','home_id','away_id','issuance_at']].copy()
                frame['fold']=fold;frame['contrast']=pair['label'];frame['view']=view
                values=sum(sign*np.mean([f[[f'{view}_{k}' for k in metrics.ADDITIVE]].to_numpy() for f in models[fold,name]],axis=0) for name,sign in terms.items())
                frame[metrics.ADDITIVE]=values;fixtures.append(frame)
        for fold in (*core.FOLDS,'combined'):
            for view in ('raw','calibrated'):
                for aggregation in ('micro','macro'):
                    for seed in core.SEEDS:
                        result={k:0. for k in NUMERIC}
                        for name,sign in terms.items():
                            choose=seed if len(models['fold_1',name])==3 else 0
                            row=indexed.loc[(name,choose,fold,view,aggregation)]
                            if isinstance(row,pd.DataFrame):raise ValueError('Paired score is not unique.')
                            for k in NUMERIC:result[k]+=sign*row[k]
                        seeds.append(dict(contrast=pair['label'],fold=fold,view=view,aggregation=aggregation,seed=seed,**result))
    fixture=pd.concat(fixtures,ignore_index=True)
    fixture.to_parquet(run/'05_comparisons/per_fixture_differences.parquet',index=False)
    fixture.groupby(['contrast','fold','view',*core.ROUND_KEYS],observed=True)[metrics.ADDITIVE].agg(['mean','count']).to_csv(run/'05_comparisons/per_round_differences.csv')
    result=pd.DataFrame(seeds);result.to_csv(run/'05_comparisons/paired_seed_differences.csv',index=False);return result


def paired_leagues(means):
    rows=[];frame=means[(means.split=='outer')&(means.aggregation=='league')]
    indexed=frame.set_index(['model','fold','view','competition_id'])
    for pair in declared():
        for fold in (*core.FOLDS,'combined'):
            for view in ('raw','calibrated'):
                for league in sorted(frame.competition_id.unique()):
                    values={k:sum(sign*indexed.loc[(name,fold,view,league),k] for name,sign in pair['terms'].items()) for k in NUMERIC}
                    rows.append(dict(contrast=pair['label'],fold=fold,view=view,competition_id=league,**values))
    return pd.DataFrame(rows)
