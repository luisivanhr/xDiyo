"""Descriptive native-coverage, phase and goal diagnostics; never selection."""
from pathlib import Path
import itertools,json
import numpy as np
import pandas as pd
from . import core,metrics

QUANTILES=(0.,.01,.05,.25,.5,.75,.95,.99,1.)


def phase_groups(countdown):
    c=np.asarray(countdown,float)
    return np.where(~np.isfinite(c),'unsupported',np.where(c>2/3,'early',np.where(c>1/3,'middle','late')))


def goal_score(frame):
    rates=frame[['lambda_home','lambda_away']].to_numpy(float)
    truth=frame[['goals_home','goals_away']].to_numpy(float)
    values=metrics.base.count_rows(rates,truth)
    result=dict(count=len(frame),full_marginal_poisson_nll=float(values['goal_marginal_nll'].mean()),
        home_mae=float(values['home_absolute_error'].mean()),away_mae=float(values['away_absolute_error'].mean()))
    for j,side in enumerate(('home','away')):
        # Descriptive curiosity only; pool fixture errors before taking the root.
        result[f'{side}_rmse']=float(np.sqrt(np.mean(np.square(rates[:,j]-truth[:,j]))))
        result[f'{side}_predicted_mean']=float(rates[:,j].mean())
        result[f'{side}_observed_mean']=float(truth[:,j].mean())
        for q,value in zip(QUANTILES,np.quantile(rates[:,j],QUANTILES)):
            result[f'{side}_rate_q{int(100*q):02}']=float(value)
        result[f'{side}_rate_below_1e-4']=int((rates[:,j]<1e-4).sum())
        result[f'{side}_rate_above_10']=int((rates[:,j]>10).sum())
    return result


def calibration_rows(frame,identity):
    outcome=[];goals=[]
    if 'p_draw' in frame:
        for view,column in [('raw','p_draw'),('calibrated','cal_draw')]:
            q=frame[column].to_numpy();bins=np.minimum((q*10).astype(int),9)
            for b in range(10):
                take=bins==b
                outcome.append(dict(**identity,view=view,bin=b,count=int(take.sum()),
                    predicted=float(q[take].mean()) if take.any() else None,
                    observed=float(frame.y.to_numpy()[take].__eq__(1).mean()) if take.any() else None))
    if 'lambda_home' in frame and frame[['lambda_home','lambda_away']].notna().all().all():
        for side in ('home','away'):
            rate=frame[f'lambda_{side}'];truth=frame[f'goals_{side}']
            bins=pd.qcut(rate,10,duplicates='drop',labels=False) if rate.nunique()>1 else pd.Series(0,index=rate.index)
            for b in sorted(bins.dropna().unique()):
                keep=bins.eq(b)
                goals.append(dict(**identity,side=side,bin=int(b),count=int(keep.sum()),
                    predicted=float(rate[keep].mean()),observed=float(truth[keep].mean())))
    return outcome,goals


def native_coverage(run):
    run=Path(run);root=run/'05_comparisons'
    features=pd.read_parquet(run/'shared/features/phase_context.parquet').set_index(list(core.MATCH_KEYS))
    native=pd.read_parquet(run/'shared/features/rank_diagnostics.parquet')
    rows=[];windows=[];coincidences=[];gates=[]
    for fold in core.FOLDS:
        for phase,pop in core.populations(run,fold).items():
            values=features.loc[core.keys(pop)].reset_index();values['phase']=phase_groups(values.countdown)
            for league,part in values.groupby('competition_id'):
                for column in ('countdown',*[f'{s}_rank_{w}' for w in (1,5,10,20) for s in ('home','away')]):
                    available=part[column].notna()
                    rows.append(dict(fold=fold,split=phase,competition_id=league,coordinate=column,count=len(part),available=int(available.sum()),fraction=float(available.mean())))
                for a,b in itertools.combinations((1,5,10,20),2):
                    valid=part[[f'{s}_rank_{w}' for s in ('home','away') for w in (a,b)]].notna().all(axis=1)
                    same=(part[f'home_rank_{a}']==part[f'home_rank_{b}'])&(part[f'away_rank_{a}']==part[f'away_rank_{b}'])
                    coincidences.append(dict(fold=fold,split=phase,competition_id=league,window_a=a,window_b=b,
                        supported=int(valid.sum()),equal_both_sides=int((valid&same).sum()),fraction=float(same[valid].mean()) if valid.any() else None))
            diag=native.loc[core.keys(native).isin(core.keys(pop))].copy()
            for (league,side,w),part in diag.groupby(['competition_id','side','window']):
                windows.append(dict(fold=fold,split=phase,competition_id=league,side=side,window=w,count=len(part),
                    gate_closed=int((~part.gate_open).sum()),full_window=int((part.effective_count>=w).sum()),
                    full_fraction=float((part.effective_count>=w).mean()),effective_mean=float(part.effective_count.mean()),
                    effective_min=int(part.effective_count.min()),effective_max=int(part.effective_count.max())))
    for (league,season),part in native.loc[native.window.eq(1)&native.side.eq('home')].groupby(['source_league','source_season']):
        closed=part.loc[~part.gate_open];opened=part.loc[part.gate_open]
        gates.append(dict(league=league,season=season,fixtures=len(part),closed_fixtures=len(closed),
            first_query=part.cutoff_at.min(),last_closed=closed.cutoff_at.max(),first_open=opened.cutoff_at.min(),
            days_to_first_open=(opened.cutoff_at.min()-part.cutoff_at.min()).total_seconds()/86400 if len(opened) else None))
    for name,values in [('coverage',rows),('window_counts',windows),('window_coincidence',coincidences),('opening_gates',gates)]:
        pd.DataFrame(values).to_csv(root/f'{name}.csv',index=False)
    return pd.DataFrame(rows),pd.DataFrame(windows),pd.DataFrame(gates)


def model_diagnostics(run,models,split):
    """Identical descriptive subpopulations across arms, scored within each seed."""
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text())
    context=pd.read_parquet(run/'shared/features/phase_context.parquet').set_index(list(core.MATCH_KEYS))
    outcomes=[];goals=[];draw_cal=[];goal_cal=[]
    names=(*core.CELL_TIES,'selected','pooled_logistic','league_logistic','league_frequency')
    for name in names:
        count=len(models['fold_1',name])
        for i in range(count):
            seed=core.SEEDS[i] if count==3 else 0
            frames={fold:models[fold,name][i] for fold in core.FOLDS}
            frames['combined']=pd.concat(list(frames.values()),ignore_index=True)
            for fold,frame in frames.items():
                ctx=context.loc[core.keys(frame)].reset_index(drop=True)
                phase=phase_groups(ctx.countdown)
                supported=ctx[['home_rank_1','away_rank_1']].notna().all(axis=1).to_numpy()
                groups=[('phase',label,phase==label) for label in ('early','middle','late','unsupported')]
                groups += [('native_rank_scope',label,supported if label=='supported' else ~supported) for label in ('supported','unsupported')]
                identity=dict(model=name,seed=seed,fold=fold,split=split)
                for kind,label,take in groups:
                    if not take.any():continue
                    for view in ('raw','calibrated'):
                        score=metrics.scores(frame.loc[take],view)
                        outcomes.append(dict(**identity,view=view,group_type=kind,group=label,
                            **{k:score[k] for k in ('count','log_loss','rps','brier','draw_log_loss','draw_brier','winner_contribution','conditional_winner_log_loss')}))
                if 'lambda_home' in frame and frame[['lambda_home','lambda_away']].notna().all().all():
                    goals.append(dict(**identity,competition_id=0,aggregation='micro',**goal_score(frame)))
                    for league,part in frame.groupby('competition_id'):
                        goals.append(dict(**identity,competition_id=league,aggregation='league',**goal_score(part)))
                a,b=calibration_rows(frame,identity);draw_cal+=a;goal_cal+=b
    for fold in (*core.FOLDS,'combined'):
        folders=core.FOLDS if fold=='combined' else [fold]
        frame=pd.concat([pd.read_parquet(run/f'shared/baselines/{f}/goal_mean_{league}/{split}_predictions.parquet')
            for f in folders for league in p['competitions']],ignore_index=True)
        identity=dict(model='fitting_goal_mean',seed=0,fold=fold,split=split)
        goals.append(dict(**identity,competition_id=0,aggregation='micro',**goal_score(frame)))
        for league,part in frame.groupby('competition_id'):
            goals.append(dict(**identity,competition_id=league,aggregation='league',**goal_score(part)))
        _,b=calibration_rows(frame,identity);goal_cal+=b
    root=run/'05_comparisons'
    for name,rows in [('subgroup_scores',outcomes),('goal_scores',goals),('draw_calibration',draw_cal),('goal_calibration',goal_cal)]:
        pd.DataFrame(rows).to_csv(root/f'{split}_{name}.csv',index=False)
    return pd.DataFrame(goals)
