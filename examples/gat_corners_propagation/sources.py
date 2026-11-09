"""Join only corners onto the frozen regular-season shots history."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from . import core
from .features import CORNERS,KINDS,KEYS,available_values,reciprocal_check
from gat_phase_form_rank.population import assert_regular
from xdiyo_analytics.data import load_season,SeasonData
from xdiyo_analytics.histories import build_team_history

def select_statistics(data):
    statistics=data.statistics
    chosen=statistics.loc[statistics.period.eq('ALL')&statistics.group_name.eq('Match overview')&statistics.key.eq('cornerKicks')].copy()
    if not chosen.name.eq('Corner kicks').all():raise ValueError('Native corner semantic name mismatch')
    if chosen.duplicated(['event_id','period','group_name','key','side']).any():raise ValueError('Duplicate native corner identity')
    # The inspected native tables have ingestion timestamps, no historical release field.
    releases=[c for c in chosen if 'available_at' in c or 'released_at' in c]
    if releases:raise ValueError(f'New statistic release schema requires explicit orientation review: {releases}')
    return build_team_history(SeasonData(dict(matches=data.matches,statistics=chosen),data.provenance),stat_fields=('value',))

def copy_accepted(run):
    run=Path(run)
    for directory in ('data','populations','bootstrap'):
        for source in (core.PARENT/'shared'/directory).rglob('*'):
            if not source.is_file():continue
            target=run/'shared'/directory/source.relative_to(core.PARENT/'shared'/directory)
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert core.digest(target)==core.digest(source)
            else:shutil.copyfile(source,target)
    for name in ('phase_context.json','phase_context.parquet'):
        target=run/'shared/features'/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert core.digest(target)==core.digest(core.PARENT/'shared/features'/name)
        else:shutil.copyfile(core.PARENT/'shared/features'/name,target)
    for name in ('history_shots','schedule'):assert_regular(pd.read_parquet(run/'shared/data'/f'{name}.parquet'))

def corners(run):
    run=Path(run);history=pd.read_parquet(core.PARENT/'shared/data/history_shots.parquet');outputs=[];receipts=[]
    for (league,season),part in history.groupby(['source_league','source_season'],sort=True):
        stem=f'{league}_{season}'
        data=load_season(core.ROOT/'data/xDiyo_data',stem,tables=('matches','statistics'),include_awarded=True,verify_hashes=True)
        # Only the parent's already-reviewed ordinary fixtures may enter this join.
        matches=data.matches.loc[data.matches.event_id.isin(part.event_id)]
        stats=data.statistics.loc[data.statistics.event_id.isin(part.event_id)]
        native=select_statistics(SeasonData(dict(matches=matches,statistics=stats),data.provenance))
        identity=[*KEYS,'team_id']
        if native.duplicated(identity).any():raise ValueError('Duplicate native directed fixture')
        aligned=native.set_index(identity).reindex(pd.MultiIndex.from_frame(part[identity]))
        for field in ('side','opponent_id'):
            present=aligned[field].notna().to_numpy()
            np.testing.assert_array_equal(aligned[field].to_numpy()[present],part[field].to_numpy()[present])
        result=part.copy()
        for column in CORNERS:result[column]=aligned[column].to_numpy(dtype=float,na_value=np.nan) if column in aligned else np.nan
        available_values(result,pd.Timestamp.max.tz_localize('UTC'));reciprocal_check(result)
        outputs.append(result);receipts.append(dict(season=stem,rows=len(result),provenance=data.provenance,
            source_statistics_columns=list(stats.columns),release_columns=[],retrospective_proxy=True))
        print(json.dumps(dict(stage='native_corners',season=stem,rows=len(result))),flush=True)
    attached=pd.concat(outputs).sort_index();pd.testing.assert_frame_equal(attached[list(history)],history)
    assert_regular(attached);reciprocal_check(attached)
    attached.to_parquet(run/'shared/data/history_corners.parquet',index=False)
    core.write_json(run/'00_preparation/corner_sources.json',dict(sources=receipts,fields=list(CORNERS),
        original_columns_exact=True,orientation='Receiver own corners and opponent corners; reverse swaps both counts and missingness',
        availability='Accepted finished/result availability and reviewed lower bounds; no trustworthy per-statistic historical releases in native source. observed_at is ingestion, not release.'))

def used_observations(store,fixtures,cfg):
    cuts=[cfg.history_cutoff(t) for t in store.issue_times(fixtures,cfg)];latest={}
    for (_,row),cut in zip(fixtures.iterrows(),cuts):
        for team in (row.home_id,row.away_id):
            code=store._source_node_index.get(team)
            if code is not None:
                component=store._component_for_node[code];latest[component]=max(latest.get(component,cut),cut)
    values=np.full((len(store._history),2),np.nan);used=np.zeros(len(values),bool)
    for component,cut in latest.items():
        rows=store._eligible_rows(cut);rows=rows[store._component_for_row[rows]==component]
        used[rows]=True;values[rows]=available_values(store._history.iloc[rows],cut)
    return used,values

def coverage_rows(frame,values,**scope):
    rows=[]
    for (league,season),index in frame.groupby(['source_league','source_season']).indices.items():
        x=values[index]
        for j,kind in enumerate(KINDS):
            rows.append(dict(**scope,league=league,season=season,field=kind,rows=len(x),observed=int(np.isfinite(x[:,j]).sum()),
                zero=int((x[:,j]==0).sum()),missing=int(np.isnan(x[:,j]).sum()),joint_observed=int(np.isfinite(x).all(1).sum())))
    return rows

def derived(run):
    run=Path(run);job=next(j for j in core.matrix() if j['condition']=='COR_FA');store=core.store_for(run,job)
    source=store.phase_context.source_id
    rows=coverage_rows(store.history,available_values(store.history,pd.Timestamp.max.tz_localize('UTC')),fold='all',split='allowed_history')
    unions=[]
    for fold in core.FOLDS:
        for split,frame in core.populations(run,fold).items():
            cfg=core.config(condition='COR_FA',source_id=source,fold=fold)
            used,values=used_observations(store,frame,cfg)
            rows+=coverage_rows(store.history.loc[used].reset_index(drop=True),values[used],fold=fold,split=split)
            if split=='fit':
                if not np.isfinite(values[used]).any():raise ValueError('COR_FA blocked: no usable fitting corners; do not silently fit an empty addition')
                for recipe in core.RECIPES:
                    other_u,other_v=used_observations(store,frame,core.config(recipe,'COR_FA',source_id=source,fold=fold))
                    np.testing.assert_array_equal(other_u,used);np.testing.assert_array_equal(other_v,values)
                np.save(run/'shared/features'/f'{fold}_eligible_corners.npy',values[used])
                identity=store.history.loc[used,[*KEYS,'team_id']]
                identity.to_parquet(run/'shared/features'/f'{fold}_corner_scaler_rows.parquet',index=False)
                unions.append(dict(fold=fold,rows=int(used.sum()),identity=core.frame_hash(identity),recipes_equal=True))
    pd.DataFrame(rows).to_csv(run/'00_preparation/corner_coverage.csv',index=False)
    core.write_json(run/'00_preparation/scaler_union.json',unions)

def prepare_sources(run):
    run=Path(run);copy_accepted(run)
    protected=run/'00_preparation/parent_artifacts.json'
    if not protected.exists():
        files={f.relative_to(core.ROOT).as_posix():core.digest(f) for f in core.PARENT.rglob('*')
            if f.is_file() and f.suffix not in ('.lock','.tmp') and '__pycache__' not in f.parts}
        core.write_json(protected,files)
    if not (run/'shared/data/history_corners.parquet').exists():corners(run)
    derived(run)
