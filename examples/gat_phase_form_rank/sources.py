"""Complete native producer sources kept separate from frozen graph evidence."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from gat_rest_propagation import core as parent_core
from compare_gat_temporal import digest, write_json
from xdiyo_analytics.data import load_season
from xdiyo_analytics.histories import build_team_history
from xdiyo_analytics.features import SeasonCountdown, DerivedStandings
from xdiyo_analytics.features.countdown import season_countdown
from xdiyo_analytics.ratings import build_standings
from xdiyo_analytics.graphs.phase_context import KEYS, VALUES, WINDOWS, PhaseRankLookup
from .population import assert_regular, POLICY as POPULATION_POLICY

PARENT = parent_core.ROOT/'experiments/gat_rest_propagation_20261027_01'


def reviewed_history(stem, data):
    """Use the already reviewed supplement on a producer copy only."""
    if stem != 'Bundesliga_21_22' or data.matches.event_id.eq(1000000011784).any():
        return build_team_history(data)
    import pyarrow as pa
    from repair_bundesliga_standings_20261027 import repaired_tables, EVIDENCE
    from xdiyo_analytics.data import SeasonData
    review = json.loads(EVIDENCE.read_text())
    matches = pa.Table.from_pandas(data.matches, preserve_index=False)
    repaired, _, _ = repaired_tables(matches, pa.table({'event_id':pa.array([],type=pa.int64())}), matches, review)
    return build_team_history(SeasonData(dict(matches=repaired.to_pandas()), data.provenance))


def inventory(run):
    """Inventory errors first; this routine never silently masks failed sources."""
    run = Path(run)
    _, store = parent_core.load(PARENT)
    schedule = store.schedule
    cfg = parent_core.config()
    issue = store.issue_times(schedule, cfg)
    schedule['cutoff_at'] = [cfg.history_cutoff(t) for t in issue]
    complete, members, records, sources = [], [], [], []
    cache = run/'shared/native_sources'; cache.mkdir(parents=True, exist_ok=True)
    for (league, season), target in schedule.groupby(['source_league', 'source_season'], sort=True):
        stem = f'{league}_{season}'
        data = load_season(parent_core.ROOT/'data/xDiyo_data', stem,
            tables=('matches', 'team_seasons'), include_awarded=True, verify_hashes=True)
        history = reviewed_history(stem, data); history.attrs = {}
        roster = data['team_seasons'].copy(); roster.attrs = {}
        history['source_league'], history['source_season'] = league, season
        history.to_parquet(cache/f'{stem}_history.parquet', index=False)
        roster.to_parquet(cache/f'{stem}_memberships.parquet', index=False)
        sources.append(dict(season=stem, provenance=data.provenance,
            history_sha256=digest(cache/f'{stem}_history.parquet'),
            membership_sha256=digest(cache/f'{stem}_memberships.parquet')))
        complete.append(history); members.append(roster)
        query = history[history.side.eq('home')].set_index(list(KEYS))
        wanted = pd.MultiIndex.from_frame(target[list(KEYS)])
        if not wanted.isin(query.index).all():
            raise ValueError(f'Native source is missing frozen graph fixtures: {stem}')
        query = query.loc[wanted].reset_index()
        query.index = target.index
        cuts = target.cutoff_at
        for field, native in [('kickoff_at','kickoff_at'), ('home_id','team_id'), ('away_id','opponent_id'), ('round','round')]:
            if not np.array_equal(target[field].to_numpy(), query[native].to_numpy()):
                raise ValueError(f'Native/frozen source mismatch in {field}: {stem}')
        record = dict(league=league, season=season, graph_fixtures=len(target),
            native_fixtures=len(history)//2, roster=len(roster),
            stages=sorted(map(str, history.tournament_id.unique())))
        try:
            countdown = season_countdown(query, SeasonCountdown(), schedule_history=history,
                                         team_seasons=roster, cutoffs=cuts)
            record.update(countdown_status='valid', countdown_available=int(countdown.notna().sum()))
        except ValueError as e:
            record.update(countdown_status='error', countdown_error=str(e))
        try:
            ranks = build_standings(history, team_seasons=roster, normalized_ranks=WINDOWS,
                                    queries=query, cutoffs=cuts)
            result = ranks.features(query, DerivedStandings(normalized_ranks=WINDOWS, include_raw=False, side='both'), cutoffs=cuts)
            record.update(rank_status='valid', rank_available=int(result.notna().all(axis=1).sum()))
        except ValueError as e:
            record.update(rank_status='error', rank_error=str(e))
        records.append(record)
        print(json.dumps(record), flush=True)
    pd.DataFrame(records).to_csv(run/'shared/checks/native_coverage_inventory.csv', index=False)
    write_json(run/'shared/checks/native_source_versions.json', sources)
    pd.concat(complete, ignore_index=True).to_parquet(cache/'complete_history.parquet', index=False)
    pd.concat(members, ignore_index=True).to_parquet(cache/'complete_memberships.parquet', index=False)
    return records


CURTAILED = {'Eredivisie_19_20', 'Ligue_1_19_20', 'Ligue_2_19_20', 'Pro_League_19_20'}


def build_features(run):
    """Materialize native outputs once, at the unchanged original forecast cutoffs."""
    from gat_cross_league.components import ComponentStore
    run=Path(run); data=run/'shared/data'; cache=run/'shared/regular_native_sources'
    parent, _=parent_core.load(PARENT)
    store=ComponentStore(pd.read_parquet(data/'history.parquet'),pd.read_parquet(data/'memberships.parquet'),
        schedule=pd.read_parquet(data/'schedule.parquet'),provenance=parent['provenance'])
    schedule=store.schedule; assert_regular(schedule); assert_regular(store.history)
    cfg=parent_core.config()
    schedule['cutoff_at']=[cfg.history_cutoff(t) for t in store.issue_times(schedule,cfg)]
    values=[]; diagnostic=[]; coverage=[]; fingerprints=[]
    for (league,season), target in schedule.groupby(['source_league','source_season'],sort=True):
        stem=f'{league}_{season}'; source=cache/f'{stem}_history.parquet'; roster_path=cache/f'{stem}_memberships.parquet'
        history=pd.read_parquet(source); roster=pd.read_parquet(roster_path); assert_regular(history)
        home=history.loc[history.side.eq('home')].set_index(list(KEYS))
        wanted=pd.MultiIndex.from_frame(target[list(KEYS)])
        if not wanted.isin(home.index).all(): raise ValueError(f'Missing native query {stem}')
        query=home.loc[wanted].reset_index(); query.index=target.index
        for field,native in [('kickoff_at','kickoff_at'),('home_id','team_id'),('away_id','opponent_id'),('round','round')]:
            if not np.array_equal(target[field],query[native]): raise ValueError(f'Native query mismatch {stem}/{field}')
        cuts=target.cutoff_at
        result=target[[*KEYS,'home_id','away_id','kickoff_at','cutoff_at']].copy()
        result['countdown']=season_countdown(query,SeasonCountdown(),schedule_history=history,team_seasons=roster,cutoffs=cuts)
        if not result.countdown.notna().all(): raise ValueError(f'Unexpected missing regular countdown {stem}')
        reason=None
        try:
            ranks=build_standings(history,team_seasons=roster,normalized_ranks=WINDOWS,queries=query,cutoffs=cuts)
        except ValueError as e:
            if ('Incomplete schedule or unsupported split/playoff format' not in str(e)
                    or not (league=='Premiership' or stem in CURTAILED)):
                raise
            reason='unsupported_native_three_round_robin' if league=='Premiership' else 'curtailed_2019_20_incomplete_schedule'
        for side in ('home','away'):
            for w in WINDOWS: result[f'{side}_rank_{w}']=np.nan
        if reason is None:
            ranks_frame=ranks.features(query,DerivedStandings(normalized_ranks=WINDOWS,include_raw=False,side='both'),cutoffs=cuts)
            for native,side in [('team','home'),('opponent','away')]:
                for w in WINDOWS: result[f'{side}_rank_{w}']=ranks_frame[f'{native}::form_rank_{w}'].to_numpy()
            for fixture,audits in zip(target.to_dict('records'),ranks_frame.attrs['standings_audit']['rows']):
                for j,audit in enumerate(audits):
                    diagnostic.append({k:fixture[k] for k in (*KEYS,'source_league','source_season','cutoff_at')}|
                        dict(side='home' if j<4 else 'away',**audit))
            # Keep compact snapshots and publications for provenance and focused invariance checks.
            folder=run/'shared/standings'/stem; folder.mkdir(parents=True,exist_ok=True)
            ranks.snapshots.to_parquet(folder/'snapshots.parquet',index=False)
            write_json(folder/'metadata.json',ranks.metadata)
        record=dict(league=league,season=season,queries=len(target),source_fixtures=len(history)//2,
            countdown_available=int(result.countdown.notna().sum()),rank_available=int(result.home_rank_1.notna().sum()),
            rank_status=reason or 'supported',excluded_playoffs=True)
        coverage.append(record); values.append(result); fingerprints.append(dict(season=stem,
            history_sha256=digest(source),memberships_sha256=digest(roster_path)))
        print(json.dumps(record),flush=True)
    frame=pd.concat(values,ignore_index=True)
    provenance=dict(feature_revision='e765ae80c8b480969373522c90618c26c85a0554',population_policy=POPULATION_POLICY,
        native_sources=fingerprints,reviews_sha256=digest(run/'shared/checks/targeted_source_reviews.json'),
        cutoff='accepted original stage-aware round issuance and native config.history_cutoff',
        rank_missing_scopes=sorted(CURTAILED)+['Premiership/all'],
        regular_source_repairs_sha256=digest(run/'shared/checks/regular_source_repairs.json'))
    lookup=PhaseRankLookup(frame,provenance=provenance); lookup.save(run/'shared/features')
    pd.DataFrame(diagnostic).to_parquet(run/'shared/features/rank_diagnostics.parquet',index=False)
    pd.DataFrame(coverage).to_csv(run/'shared/checks/native_feature_coverage.csv',index=False)
    write_json(run/'shared/checks/unsupported_native_scopes.json',dict(
        curtailed_seasons=sorted(CURTAILED),scotland='Native rank producer supports only single/double round robin; regular Scottish schedule is three meetings per pair.',
        treatment='Rank coordinates missing with explicit masks; targets retained. No synthetic cancelled games.',
        evidence=['https://www.knvb.nl/nieuws/betaald-voetbal/competitiezaken/59905/afwikkeling-voetbalseizoen-2019%25E2%2580%259920-een-feit',
            'https://www.lfp.fr/assets/20200430_PV_Conseil_Administration_LFP_e824a457fa.pdf',
            'https://www.rbfa.be/fr/nouvelles/update-corona-covid-19']))
    return lookup


if __name__ == '__main__':
    import sys
    inventory(sys.argv[1])
