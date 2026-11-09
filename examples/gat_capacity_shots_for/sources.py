"""Attach native statistics without changing the accepted match population."""
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
from . import core
from .features import SHOTS,KINDS,KEYS,available_values,rolling_table
from gat_phase_form_rank.population import assert_regular
from gat_phase_form_rank.sources import CURTAILED
from xdiyo_analytics.data import load_season,SeasonData
from xdiyo_analytics.histories import build_team_history
from xdiyo_analytics.graphs.phase_context import PhaseRankLookup,CORRECTED_POLICY,WINDOWS,VALUES
from xdiyo_analytics.features import DerivedStandings,SeasonCountdown
from xdiyo_analytics.features.countdown import season_countdown
from xdiyo_analytics.ratings import build_standings

def copy_accepted(run):
    run=Path(run)
    for directory in ('data','populations','regular_native_sources','bootstrap'):
        for source in (core.PARENT/'shared'/directory).rglob('*'):
            if source.is_file():
                destination=run/'shared'/directory/source.relative_to(core.PARENT/'shared'/directory)
                destination.parent.mkdir(parents=True,exist_ok=True)
                if destination.exists():
                    if core.digest(destination)!=core.digest(source):raise ValueError(f'Accepted copy changed: {destination}')
                else:shutil.copyfile(source,destination)
    for name in ('history','schedule'):
        assert_regular(pd.read_parquet(run/'shared/data'/f'{name}.parquet'))

def ranks(run):
    run=Path(run);old=PhaseRankLookup.load(core.PARENT/'shared/features')
    schedule=pd.read_parquet(run/'shared/data/schedule.parquet')
    prior=old.frame.set_index(list(KEYS));frames=[];diagnostic=[];coverage=[];fingerprints=[]
    for (league,season),target in schedule.groupby(['source_league','source_season'],sort=True):
        stem=f'{league}_{season}';folder=run/'shared/regular_native_sources'
        source=folder/f'{stem}_history.parquet';members=folder/f'{stem}_memberships.parquet'
        history=pd.read_parquet(source);roster=pd.read_parquet(members);assert_regular(history)
        wanted=core.keys(target);home=history.loc[history.side.eq('home')].set_index(list(KEYS))
        query=home.loc[wanted].reset_index();query.index=target.index
        saved=prior.loc[wanted].reset_index();saved.index=target.index;cuts=saved.cutoff_at
        for field,native in [('kickoff_at','kickoff_at'),('home_id','team_id'),('away_id','opponent_id'),('round','round')]:
            np.testing.assert_array_equal(target[field],query[native])
        result=saved.copy()
        countdown=season_countdown(query,SeasonCountdown(),schedule_history=history,team_seasons=roster,cutoffs=cuts)
        np.testing.assert_array_equal(countdown.to_numpy(),saved.countdown.to_numpy())
        reason=None
        try:
            # Explicitly retain the accepted retrospective sporting-result proxy.
            # availability_times still enforces all reviewed release/completion bounds.
            native=build_standings(history,team_seasons=roster,normalized_ranks=WINDOWS,
                queries=query,cutoffs=cuts,available_at=history.kickoff_at)
        except ValueError as error:
            if 'Incomplete schedule or unsupported split/playoff format' not in str(error) or not (league=='Premiership' or stem in CURTAILED):raise
            reason='unsupported_native_three_round_robin' if league=='Premiership' else 'curtailed_2019_20_incomplete_schedule'
        for column in VALUES:
            if column!='countdown':result[column]=np.nan
        if reason is None:
            values=native.features(query,DerivedStandings(normalized_ranks=WINDOWS,include_raw=False,side='both'),cutoffs=cuts)
            for role,side in [('team','home'),('opponent','away')]:
                for w in WINDOWS:result[f'{side}_rank_{w}']=values[f'{role}::form_rank_{w}'].to_numpy()
            for fixture,audits in zip(target.to_dict('records'),values.attrs['standings_audit']['rows']):
                for j,audit in enumerate(audits):diagnostic.append({k:fixture[k] for k in KEYS}|dict(side='home' if j<4 else 'away',**audit))
            destination=run/'shared/standings'/stem;destination.mkdir(parents=True,exist_ok=True)
            native.snapshots.to_parquet(destination/'snapshots.parquet',index=False)
            core.write_json(destination/'metadata.json',native.metadata)
        rank_columns=[c for c in VALUES if c!='countdown']
        equal=(result[rank_columns].eq(saved[rank_columns])|(result[rank_columns].isna()&saved[rank_columns].isna()))
        changed=~equal.all(axis=1)
        coverage.append(dict(season=stem,queries=len(result),changed_rows=int(changed.sum()),
            newly_available=int((result.home_rank_1.notna()&saved.home_rank_1.isna()).sum()),
            supported=reason is None,reason=reason,countdown_exact=True))
        fingerprint=dict(season=stem,history_sha256=core.digest(source),memberships_sha256=core.digest(members))
        fingerprints.append(fingerprint);frames.append(result)
        print(json.dumps(dict(stage='corrected_ranks',**coverage[-1])),flush=True)
    frame=pd.concat(frames,ignore_index=True)
    lookup=PhaseRankLookup(frame,provenance=dict(parent_source_id=old.source_id,native_sources=fingerprints,
        producer_commit='77c9b90c1ffcfdad53f79ea98f760d2da166aa8e',producer_policy='independent_3_1_0_available_results_v2',
        publication_rule='available_results_at_cutoff',availability='Explicit accepted retrospective kickoff proxy; reviewed result and standings bounds enforced',
        old_cached_ranks_reused=False,countdown_exact=True),policy=CORRECTED_POLICY)
    lookup.save(run/'shared/features')
    pd.DataFrame(diagnostic).to_parquet(run/'shared/features/rank_diagnostics.parquet',index=False)
    pd.DataFrame(coverage).to_csv(run/'00_preparation/rank_correction.csv',index=False)
    core.write_json(run/'00_preparation/rank_correction.json',dict(old_source=old.source_id,new_source=lookup.source_id,
        policy=lookup.policy,countdown_exact=True,changed_rows=sum(x['changed_rows'] for x in coverage),
        newly_available=sum(x['newly_available'] for x in coverage),sources=fingerprints))

def select_statistics(data):
    statistics=data.statistics
    chosen=statistics.loc[statistics.period.eq('ALL')&(
        (statistics.group_name.eq('Match overview')&statistics.key.eq('totalShotsOnGoal'))|
        (statistics.group_name.eq('Shots')&statistics.key.eq('shotsOffGoal')))].copy()
    expected={'totalShotsOnGoal':'Total shots','shotsOffGoal':'Shots off target'}
    for key,name in expected.items():
        if not chosen.loc[chosen.key.eq(key),'name'].eq(name).all():raise ValueError('Native statistic semantic name mismatch.')
    if chosen.duplicated(['event_id','period','group_name','key','side']).any():raise ValueError('Duplicate native statistic identity.')
    return build_team_history(SeasonData(dict(matches=data.matches,statistics=chosen),data.provenance),stat_fields=('value',))

def shots(run):
    run=Path(run);history=pd.read_parquet(run/'shared/data/history.parquet');columns=[*SHOTS,*(c.replace('team::','opponent::',1) for c in SHOTS)]
    outputs=[];sources=[]
    for (league,season),part in history.groupby(['source_league','source_season'],sort=True):
        stem=f'{league}_{season}'
        data=load_season(core.ROOT/'data/xDiyo_data',stem,tables=('matches','statistics'),include_awarded=True,verify_hashes=True)
        native=select_statistics(data);identity=[*KEYS,'team_id'];index=pd.MultiIndex.from_frame(part[identity])
        if native.duplicated(identity).any():raise ValueError('Native shot history has duplicate team perspectives.')
        aligned=native.set_index(identity).reindex(index)
        for field in ('side','opponent_id'):
            present=aligned[field].notna().to_numpy()
            np.testing.assert_array_equal(aligned[field].to_numpy()[present],part[field].to_numpy()[present])
        result=part.copy()
        for column in columns:result[column]=aligned[column].to_numpy(dtype=float,na_value=np.nan) if column in aligned else np.nan
        available_values(result,pd.Timestamp.max.tz_localize('UTC'))
        outputs.append(result);sources.append(dict(season=stem,provenance=data.provenance,rows=len(result)))
        print(json.dumps(dict(stage='native_shots',season=stem,rows=len(result))),flush=True)
    attached=pd.concat(outputs).sort_index()
    pd.testing.assert_frame_equal(attached[list(history)],history)
    attached.to_parquet(run/'shared/data/history_shots.parquet',index=False)
    core.write_json(run/'00_preparation/shot_sources.json',dict(sources=sources,fields=list(SHOTS),
        availability='Native finished/result-availability eligibility; no trustworthy extra statistic-release bound in source. observed_at is ingestion, not release.',
        identity_rows_exact=True,opponent_columns='Source validation only; not model inputs'))

def used_observations(store,fixtures,cfg):
    """Union of exact component snapshots, deduplicated once per history row.

    Eligibility is monotone for an immutable source. The latest fitting cutoff
    that requests a component therefore gives exactly its observed-row union.
    Individual statistic release masks use that component-specific cutoff.
    """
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
    for (league,season),indices in frame.groupby(['source_league','source_season']).indices.items():
        x=values[indices]
        for j,kind in enumerate(KINDS):
            rows.append(dict(**scope,league=league,season=season,field=kind,rows=len(x),observed=int(np.isfinite(x[:,j]).sum()),zero=int((x[:,j]==0).sum()),missing=int(np.isnan(x[:,j]).sum()),joint_observed=int(np.isfinite(x).all(1).sum())))
    return rows

def derived(run):
    run=Path(run);source=PhaseRankLookup.load(run/'shared/features')
    store=core.ComponentStore(pd.read_parquet(run/'shared/data/history_shots.parquet'),pd.read_parquet(run/'shared/data/memberships.parquet'),
        schedule=pd.read_parquet(run/'shared/data/schedule.parquet'),phase_context=source)
    cfg=core.config();schedule=store.schedule
    table=rolling_table(store,schedule,cfg);table.to_parquet(run/'shared/features/shots_rolling10.parquet',index=False)
    rows=coverage_rows(store.history,available_values(store.history,pd.Timestamp.max.tz_localize('UTC')),fold='all',split='allowed_history',route='source')
    support=[]
    for fold in core.FOLDS:
        for split,frame in core.populations(run,fold).items():
            used,values=used_observations(store,frame,cfg)
            rows+=coverage_rows(store.history.loc[used].reset_index(drop=True),values[used],fold=fold,split=split,route='eligible_graph_union')
            subset=table.set_index(list(KEYS)).loc[core.keys(frame)].reset_index();subset['fold']=fold;subset['split']=split
            subset['source_league']=frame.source_league.to_numpy();subset['source_season']=frame.source_season.to_numpy()
            support.append(subset)
            if split=='fit':
                np.save(run/'shared/features'/f'{fold}_eligible_shots.npy',values[used])
                store.history.loc[used,[*KEYS,'team_id']].to_parquet(run/'shared/features'/f'{fold}_edge_scaler_rows.parquet',index=False)
    pd.DataFrame(rows).to_csv(run/'00_preparation/shot_coverage.csv',index=False)
    joined=pd.concat(support,ignore_index=True);joined.to_parquet(run/'00_preparation/rolling_support.parquet',index=False)
    diagnostic=[c for c in joined if c.endswith(('_count','_count_10','_fraction_10'))]
    joined.groupby(['fold','split','source_league','source_season'])[diagnostic].agg(['mean','min','max']).to_csv(run/'00_preparation/rolling_support_summary.csv')

def prepare_sources(run):
    run=Path(run);copy_accepted(run)
    if not (run/'shared/features/phase_context.json').exists():ranks(run)
    if not (run/'shared/data/history_shots.parquet').exists():shots(run)
    if not (run/'00_preparation/rolling_support_summary.csv').exists():derived(run)
    correction_audit(run)

def correction_audit(run):
    run=Path(run);new=PhaseRankLookup.load(run/'shared/features').frame.set_index(list(KEYS))
    old=PhaseRankLookup.load(core.PARENT/'shared/features').frame.set_index(list(KEYS)).loc[new.index]
    ranks=[c for c in VALUES if c!='countdown'];same=new[ranks].eq(old[ranks])|(new[ranks].isna()&old[ranks].isna())
    changed=~same.all(axis=1);schedule=pd.read_parquet(run/'shared/data/schedule.parquet').set_index(list(KEYS))
    examples=[]
    for (league,season),part in schedule.loc[changed.reindex(schedule.index)].groupby(['source_league','source_season']):
        key=part.index[0];a=old.loc[key];b=new.loc[key]
        history=pd.read_parquet(run/'shared/regular_native_sources'/f'{league}_{season}_history.parquet')
        first=history.loc[history['round'].eq(1)&history.side.eq('home')]
        future_first=first.loc[first.kickoff_at.ge(b.cutoff_at)]
        examples.append(dict(league=league,season=season,fixture='/'.join(map(str,key)),original_cutoff=b.cutoff_at,
            delayed_opening_event_ids=future_first.event_id.tolist(),delayed_opening_kickoffs=[t.isoformat() for t in future_first.kickoff_at],
            old_home_rank_1=a.home_rank_1,new_home_rank_1=b.home_rank_1,old_away_rank_1=a.away_rank_1,new_away_rank_1=b.away_rank_1))
    targets=[]
    for fold in core.FOLDS:
        for phase,frame in core.populations(run,fold).items():
            targets.append(dict(fold=fold,split=phase,rows=len(frame),corrected_decoder_rows=int(changed.loc[core.keys(frame)].sum())))
    core.write_json(run/'00_preparation/rank_correction_examples.json',dict(examples=examples,target_populations=targets,
        corrected_historical_fixture_rows=int(changed.sum()),corrected_directed_perspectives=int(changed.sum())*2,
        original_cutoffs_equal=True,countdown_equal=True,first_round_barrier=False,
        native_availability='Explicit accepted kickoff proxy; reviewed result/standings releases are lower bounds'))
    text='# Rank correction audit\n\nThe new native producer publishes ranks from eligible results at each original forecast cutoff, without the artificial opening-round barrier. '
    text+=f'{int(changed.sum())} fixture-context rows change ({int(changed.sum())*2} reciprocal historical perspectives). Countdown, fixture identities and cutoffs are exact copies/checks of the accepted cohort.\n\n'
    text+='Both decoder context and historical E1 use this rebuilt table. Historical E1 looks up the encounter’s original prematch query, never the later target’s current rank. '
    text+='The native producer now defaults to explicit known result releases; this experiment explicitly retains its prior retrospective kickoff proxy and still respects reviewed release/completion lower bounds. '
    text+='This prevents an unrelated change in the historical information convention. Scottish three-round-robin and curtailed scopes retain masks.\n\n'
    from gat_suite.reporting import table
    text+=table(pd.DataFrame(examples))+'\n\n'+table(pd.DataFrame(targets))+'\n\nSynthetic delayed-first-round, future-result invariance and save/load tests cover the corrected publication policy. Source and lookup fingerprints differ from the untouched old artifacts.\n'
    (run/'00_preparation/RANK_CORRECTION.md').write_text(text,encoding='utf-8')
