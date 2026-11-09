"""Descriptive fitting costs, goal side notes, and observed feedback coverage."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from . import core,analysis
from gat_corners_propagation.diagnostics import goal_score
from gat_corners_propagation.execution import verify_progress


def fitting(run,jobs):
    rows=[];curves=[]
    for job in jobs:
        origin=core.artifact_folder(run,job)
        if not (origin/'fit.json').exists():continue
        record=core.read_fit(run,job);curve=pd.read_csv(origin/'training.csv',float_precision='round_trip');verify_progress(curve,record['summary'])
        timing=record['training'];memory=timing['memory']
        rows.append(dict(**job,raw_inner_ce=record['selection_score'],selected_update=record['summary']['best_step'],completed_updates=len(curve),
            parameters=record['parameters'],fit_seconds=timing['fit_seconds'],preparation_seconds=timing['preparation_seconds'],
            warm_update_seconds=record['warm_update_seconds'],allocated_gib=timing['cuda_allocated_peak']/2**30,reserved_gib=timing['cuda_reserved_peak']/2**30,
            rss_gib=memory['sampled_peak_rss_bytes']/2**30,private_gib=memory['private_bytes']/2**30,
            selected_replay_seconds=record.get('selected_replay_seconds',record.get('fit_replay_seconds',0)+record.get('inner_replay_seconds',0)),
            reload_and_cold_prefix_seconds=record.get('reload_and_cold_prefix_seconds'),gradient_pass_seconds=curve.gradient_pass_seconds.iloc[1:].mean() if not job['reused'] else None,
            required_post_update_filter_seconds=curve.post_update_filter_seconds.iloc[1:].mean() if not job['reused'] else None,
            first_update_seconds=float(curve.update_seconds.iloc[0]),
            prefit_warmup_forward_seconds=curve.gradient_prefit_seconds.iloc[1:].mean() if not job['reused'] else None,
            required_post_update_complete_pass_seconds=curve.required_post_update_pass_seconds.iloc[1:].mean() if not job['reused'] else None,
            first_update_immutable_metadata_build_seconds=float(curve.gradient_metadata_build_seconds.iloc[0]+curve.post_update_metadata_build_seconds.iloc[0]) if not job['reused'] else None,
            first_update_input_lease_seconds=float(curve.input_lease_seconds.iloc[0]) if not job['reused'] else None,
            warm_input_lease_seconds=curve.input_lease_seconds.iloc[1:].mean() if not job['reused'] else None,
            inner_scoring_seconds=curve.inner_scoring_seconds.iloc[1:].mean() if not job['reused'] else None,attempts=record['attempts']))
        curves.append((job,curve))
    return pd.DataFrame(rows),curves


def goal_rows(run,models,phase):
    rows=[]
    for name in analysis.MODELS:
        for seed_index,seed in enumerate(core.SEEDS):
            parts={fold:models[fold,name][seed_index] for fold in core.FOLDS}
            if not all('lambda_home' in f for f in parts.values()):continue
            parts['combined']=pd.concat(list(parts.values()),ignore_index=True)
            for fold,frame in parts.items():rows.append(dict(model=name,fold=fold,seed=seed,split=phase,**goal_score(frame)))
    # A constant comparator estimates home/away means from fitting counts only.
    for seed in core.SEEDS:
        parts={}
        for fold in core.FOLDS:
            pop=core.populations(run,fold);rate=pop['fit'][['goals_for','goals_against']].mean().to_numpy()
            frame=pop[phase][['goals_for','goals_against']].rename(columns={'goals_for':'goals_home','goals_against':'goals_away'}).copy()
            frame[['lambda_home','lambda_away']]=np.tile(rate,(len(frame),1));parts[fold]=frame
        parts['combined']=pd.concat(list(parts.values()),ignore_index=True)
        for fold,frame in parts.items():rows.append(dict(model='fitting_constant_rates',fold=fold,seed=seed,split=phase,**goal_score(frame)))
    return pd.DataFrame(rows)


def residual_rows(run,jobs):
    summaries=[];distributions=[];latencies=[];projections=[]
    for job in jobs:
        if job['reused']:continue
        folder=Path(run)/job['path'];record=core.read_fit(run,job)
        for name,value in record['residual_projection_norms'].items():projections.append(dict(**job,parameter=name,norm=value))
        ledger=pd.read_parquet(folder/'selected_outer_forecast_ledger.parquet');states=pd.read_parquet(folder/'selected_outer_state_audit.parquet')
        lag=pd.read_parquet(folder/'selected_outer_latencies.parquet');receipt=json.loads((folder/'selected_outer_replay.json').read_text())
        for phase,part in states.groupby('phase'):
            summaries.append(dict(**job,phase=phase,fixtures=len(part),home_cold=int(part.home_support.eq(0).sum()),away_cold=int(part.away_support.eq(0).sum()),
                mean_home_support=float(part.home_support.mean()),mean_away_support=float(part.away_support.mean()),
                median_home_gap_days=float(((part.cutoff_at-part.home_last).dt.total_seconds()/86400).median()),
                median_away_gap_days=float(((part.cutoff_at-part.away_last).dt.total_seconds()/86400).median()),
                edge_available=receipt['timing']['edge_residual_available'],edge_total=receipt['timing']['edge_residual_total'],
                delayed_insertions=receipt['ledger']['delayed_insertions'],ledger_array_bytes=receipt['ledger']['array_bytes'],
                estimated_dynamic_state_bytes=receipt['ledger'].get('estimated_dynamic_state_bytes'),
                serialized_ledger_bytes=(folder/'selected_outer_forecast_ledger.parquet').stat().st_size,
                input_cache_resident_bytes=receipt['timing']['input_cache']['resident'],
                input_cache_kind=receipt['timing']['input_cache']['kind'],
                static_metadata_bytes=receipt['timing']['static_metadata_bytes']))
            for column in [f'state_{i}' for i in range(6)]:
                values=part[column].to_numpy();distributions.append(dict(**job,phase=phase,coordinate=column,mean=float(values.mean()),std=float(values.std()),
                    **{f'q{int(q*100):02}':float(np.quantile(values,q)) for q in (0,.01,.05,.25,.5,.75,.95,.99,1)}))
        for column in ('home_win_residual','home_draw_residual','away_win_residual','away_draw_residual'):
            values=ledger.loc[ledger.consumed,column].to_numpy();distributions.append(dict(**job,phase='consumed_history',coordinate=column,mean=float(values.mean()),std=float(values.std()),
                **{f'q{int(q*100):02}':float(np.quantile(values,q)) for q in (0,.01,.05,.25,.5,.75,.95,.99,1)}))
        for phase,part in lag.groupby('phase'):
            for col in ('result_seconds','initialized_state_forecast_seconds','overlay_and_input_seconds','forward_and_transfer_seconds'):
                latencies.append(dict(**job,phase=phase,component=col,groups=len(part),mean=part[col].mean(),median=part[col].median(),p95=part[col].quantile(.95),total=part[col].sum()))
        # Stable team identity: describe transitions without resetting the filter.
        directed=[]
        for side in ('home','away'):
            f=ledger.loc[ledger.consumed,[f'{side}_id','kickoff_at','event_id','competition_id','season_id']].rename(columns={f'{side}_id':'team_id'});directed.append(f)
        ordered=pd.concat(directed).sort_values(['team_id','kickoff_at','event_id']);prior=ordered.groupby('team_id')[['season_id','competition_id']].shift()
        summaries.append(dict(**job,phase='history_transitions',fixtures=len(ledger),
            season_boundaries=int((prior.season_id.notna() & prior.season_id.ne(ordered.season_id)).sum()),
            competition_moves=int((prior.competition_id.notna() & prior.competition_id.ne(ordered.competition_id)).sum())))
        first=[]
        for side in ('home','away'):
            first.append(ledger[[f'{side}_id','cutoff_at','consumption_cutoff','consumed']].rename(columns={f'{side}_id':'team_id'}))
        first=pd.concat(first,ignore_index=True)
        issued=first.groupby('team_id').cutoff_at.min();available=first.loc[first.consumed].groupby('team_id').consumption_cutoff.min()
        days=(available-issued.reindex(available.index)).dt.total_seconds()/86400
        summaries.append(dict(**job,phase='first_residual_availability',teams_issued=len(issued),teams_with_residual=len(available),
            teams_without_residual=int(len(issued)-len(available)),mean_days_to_first_residual=float(days.mean()),
            median_days_to_first_residual=float(days.median()),p95_days_to_first_residual=float(days.quantile(.95))))
    return [pd.DataFrame(x) for x in (summaries,distributions,latencies,projections)]


def paired_curves(curves):
    lookup={(j['configuration'],j['fold'],j['seed']):(j,c.set_index('step')) for j,c in curves};rows=[]
    from .contrasts import declared
    for pair in declared():
        for fold in core.FOLDS:
            for seed in core.SEEDS:
                if any((name,fold,seed) not in lookup for name in pair['terms']):continue
                common=None
                for name in pair['terms']:
                    index=lookup[name,fold,seed][1].index;common=index if common is None else common.intersection(index,sort=False)
                for step in common:
                    values=dict(inner_ce=0.,inner_rps=0.,post_update_fit_ce=0.)
                    for name,sign in pair['terms'].items():
                        job,frame=lookup[name,fold,seed];row=frame.loc[step]
                        values['inner_ce']+=sign*row[core.MONITOR];values['inner_rps']+=sign*row['all13_inner_raw_rps_micro']
                        values['post_update_fit_ce']+=sign*row['train_loss' if job['reused'] else 'post_update_train_ce']
                    rows.append(dict(contrast=pair['label'],fold=fold,seed=seed,step=step,**values))
    return pd.DataFrame(rows)
