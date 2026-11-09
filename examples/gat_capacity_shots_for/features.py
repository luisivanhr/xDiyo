"""Native shots-for identities and causal ten-fixture summaries."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd

KEYS=('competition_id','season_id','event_id')
SHOTS=('team::ALL::Match overview::totalShotsOnGoal::value','team::ALL::Shots::shotsOffGoal::value')
KINDS=('total_shots_for','shots_off_target_for')
MEANS=tuple(f'{side}_{kind}_mean_10' for side in ('home','away') for kind in KINDS)
FRACTIONS=tuple(f'{side}_{kind}_observed_fraction_10' for side in ('home','away') for kind in KINDS)
FIXTURE_COLUMNS=(*MEANS,*FRACTIONS)

def available_values(history,cutoff):
    values=history[list(SHOTS)].to_numpy(dtype=float,na_value=np.nan).copy()
    for j,column in enumerate(SHOTS):
        bound='available_at::'+column
        if bound in history:
            release=pd.to_datetime(history[bound],utc=True)
            values[~(release.notna()&release.le(cutoff)).to_numpy(),j]=np.nan
    if np.isinf(values).any() or (values<0).any() or (np.isfinite(values)&(values%1!=0)).any():
        raise ValueError('Shots must be nonnegative raw counts or missing.')
    return values

def rolling_table(store,fixtures,config):
    """Take last ten eligible fixtures before inspecting coordinate missingness."""
    history=store._history;issue=store.issue_times(fixtures,config)
    cuts=pd.Series([config.history_cutoff(t) for t in issue],index=fixtures.index)
    rows=[]
    for cutoff,positions in cuts.groupby(cuts,sort=True).groups.items():
        eligible=store.eligible(cutoff).sort_values(['kickoff_at',*KEYS],kind='stable')
        groups={(int(team),int(league)):part for (team,league),part in eligible.groupby(['team_id','competition_id'],sort=False)}
        for index in positions:
            target=fixtures.loc[index];row={k:target[k] for k in (*KEYS,'home_id','away_id')}
            row['cutoff_at']=cutoff
            for side in ('home','away'):
                part=groups.get((int(target[f'{side}_id']),int(target.competition_id)),history.iloc[:0])
                own=(part[list(KEYS)].to_numpy()==target[list(KEYS)].to_numpy()).all(1)
                window=part.loc[~own].tail(10)
                values=available_values(window,cutoff);finite=np.isfinite(values);count=finite.sum(0)
                means=np.divide(np.where(finite,values,0.).sum(0),count,out=np.full(2,np.nan),where=count>0)
                row[f'{side}_window_count']=len(window)
                row[f'{side}_cross_season_count']=int(window.season_id.ne(target.season_id).sum())
                row[f'{side}_window_ids']=';'.join('/'.join(map(str,key)) for key in window[list(KEYS)].itertuples(index=False,name=None))
                for j,kind in enumerate(KINDS):
                    row[f'{side}_{kind}_mean_10']=means[j]
                    row[f'{side}_{kind}_observed_fraction_10']=count[j]/10.
                    row[f'{side}_{kind}_observed_count_10']=int(count[j])
            rows.append(row)
    result=pd.DataFrame(rows).set_index(list(KEYS))
    return result.loc[pd.MultiIndex.from_frame(fixtures[list(KEYS)])].reset_index()

def join_context(context,table,store,config):
    """Exact identities and cutoffs; source order never controls target order."""
    if table.duplicated(list(KEYS)).any():raise ValueError('Duplicate shot-summary fixture.')
    metadata=context.metadata;index=pd.MultiIndex.from_frame(metadata[list(KEYS)])
    source=table.set_index(list(KEYS))
    if not index.isin(source.index).all():raise ValueError('Missing shot-summary fixture.')
    rows=source.loc[index]
    for side in ('home','away'):
        np.testing.assert_array_equal(rows[f'{side}_id'].to_numpy(),metadata[f'{side}_id'].to_numpy())
    expected=pd.DatetimeIndex([config.history_cutoff(t) for t in store.issue_times(metadata,config)])
    actual=pd.DatetimeIndex(pd.to_datetime(rows.cutoff_at,utc=True)).as_unit('ns')
    if not np.array_equal(expected.as_unit('ns').asi8,actual.asi8):raise ValueError('Shot summary cutoff disagrees with graph cutoff.')
    context.X=pd.DataFrame(rows[list(FIXTURE_COLUMNS)].to_numpy(float),columns=FIXTURE_COLUMNS,index=context.X.index)
    context.metadata['feature_cutoff_at']=pd.Series(actual,index=context.metadata.index)
    return context

@lru_cache(maxsize=2)
def _saved_table(run):return pd.read_parquet(Path(run)/'shared/features/shots_rolling10.parquet')

def make_context(run,job,frame,store,config,*,fitting=True):
    from temporal_team_gat import make_context as base_context
    context=base_context(frame,fitting=fitting)
    if job['shot_condition']=='D_FOR10':join_context(context,_saved_table(str(Path(run).resolve())),store,config)
    return context
