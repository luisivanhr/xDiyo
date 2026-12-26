"""League-wide score tables, replayed once per requested issuance cutoff.

This deliberately does not use the participant-only pairwise rating engine.
Saved runs are immutable query snapshots, not resumable rating checkpoints.
"""
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

from ..features.history import aligned_times, availability_times

LEGACY_POLICY = "independent_3_1_0_first_round_complete_v1"
POLICY = "independent_3_1_0_available_results_v2"
PUBLICATION_RULE = "available_results_at_cutoff"
DAILY_POLICY = "independent_3_1_0_kickoff_day_v3"
REVIEWED_POLICY = "independent_3_1_0_reviewed_points_v3"
REVIEWED_DAILY_POLICY = "independent_3_1_0_kickoff_day_reviewed_points_v4"
VERSIONED_POLICY = "independent_3_1_0_asof_result_versions_v4"
VERSIONED_DAILY_POLICY = "independent_3_1_0_kickoff_day_asof_result_versions_v5"
VERSIONED_POLICIES = (VERSIONED_POLICY, VERSIONED_DAILY_POLICY)
DAILY_POLICIES = (DAILY_POLICY, REVIEWED_DAILY_POLICY, VERSIONED_DAILY_POLICY)
CURRENT_POLICIES = (POLICY, DAILY_POLICY, REVIEWED_POLICY, REVIEWED_DAILY_POLICY, *VERSIONED_POLICIES)
DAILY_PUBLICATION_RULE = "kickoff_date_before_forecast_day"
TIMINGS = ('available_at_cutoff', 'kickoff_day')
TOTALS = ("played", "wins", "draws", "losses", "points", "gf", "ga", "gd")


def _json_scalar(value):
    """Unbox NumPy scalars without stringifying IDs or relaxing strict JSON."""
    if isinstance(value, np.generic):
        native = value.item()
        if not isinstance(native, np.generic):
            return native
    raise TypeError(f'Object of type {type(value).__name__} is not JSON serializable')


def _id(value):
    if pd.isna(value) or isinstance(value, bool):
        raise ValueError("Standings identities must be nonmissing exact IDs.")
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        if not np.isfinite(value) or value % 1 or abs(value) >= 2**53:
            raise ValueError("Standings rejects rounded or nonintegral floating IDs.")
        return int(value)
    if isinstance(value, str) and value:
        return value
    raise ValueError("Unsupported standings identity.")


def score_points(goals_for, goals_against):
    """Ordinary 3/1/0 points for a completed result, scalar or aligned arrays."""
    return 3 * (goals_for > goals_against) + (goals_for == goals_against)


def competition_ranks(totals):
    """Exact lexicographic competition ranks; IDs never break numerical ties."""
    keys = [(-int(t[4]), -int(t[7]), -int(t[5]), int(t[6])) for t in totals]
    ordered = sorted(keys)
    rank = {}
    for i, key in enumerate(ordered):
        rank.setdefault(key, i + 1)
    return [rank[key] for key in keys]


def _score(value):
    if pd.isna(value):
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value < 0 or value % 1:
        raise ValueError("Standings goals must be nonnegative finite integers or missing.")
    return int(value)


def _equal(a, b):
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and a == b)


def _policy(timing, reviewed_points):
    if timing == 'kickoff_day':
        return REVIEWED_DAILY_POLICY if reviewed_points else DAILY_POLICY
    return REVIEWED_POLICY if reviewed_points else POLICY


def _native_scoped(history):
    return ('standings_table_id' in history and 'native_standings_rule' in history
            and any(json.loads(rule).get('policy') == 'native_scoped_preprocessing_v1'
                    for rule in history.native_standings_rule.dropna().unique()))


def _canonical(history, roster, available_at, *, timing='available_at_cutoff', league_timezones=None, meetings_per_pair=None,
               allow_incomplete_schedule=False):
    if 'native_standings_rule' in history:
        from ..data.native_integration import native_rule
        for _, population in history.groupby(['competition_id', 'season_id'] + (['standings_table_id'] if 'standings_table_id' in history else []), sort=False):
            native_rule(population, 'standings')
    if roster is None:
        raise ValueError("DerivedStandings requires verified complete team_seasons membership, not teams seen in a fold.")
    scope = ("competition_id", "season_id")
    if "standings_table_id" in history:
        scope += ("standings_table_id",)
        if "standings_rule" not in history or not history.standings_rule.eq("independent_3_1_0").all():
            raise ValueError("Explicit table scopes require standings_rule=independent_3_1_0; carry/halving rules are unsupported.")
    required = (*scope, "event_id", "team_id", "opponent_id", "side", "round", "kickoff_at", "status", "goals_for", "goals_against")
    missing = set(required) - set(history.columns)
    if missing:
        raise ValueError(f"Standings history is missing {sorted(missing)}.")
    if set((*scope, "team_id")) - set(roster.columns):
        raise ValueError("Membership must explicitly identify every standings table scope and team.")
    members = {}
    for r in roster[list(scope) + ["team_id"]].itertuples(index=False, name=None):
        key, team = tuple(_id(x) for x in r[:-1]), _id(r[-1])
        members.setdefault(key, set()).add(team)
    # Only owned narrow columns enter the source fingerprint. No scalar frame
    # access, attrs copies or mutable caller references survive preparation.
    extra = [c for c in ("tournament_id", "stage_json", "is_awarded", "play_status", "result_review_json",
             "standings_goals_for", "standings_goals_against", "standings_points_for", "standings_points_against",
             "standings_result_available_at", "standings_rule") if c in history]
    extra += [c for c in history if c.startswith(("team_score_", "opponent_score_"))]
    if _native_scoped(history):
        extra.append('native_standings_rule')
    frame = history[list(dict.fromkeys((*required, *extra)))].copy()
    frame.attrs = {}
    # A kickoff is not evidence that a sporting result is already known.
    if available_at is None and timing != 'kickoff_day':
        available_at = pd.to_datetime(history['result_available_at'], utc=True) if 'result_available_at' in history else pd.Series(pd.NaT, index=history.index, dtype='datetime64[ns, UTC]')
        if 'standings_result_available_at' in history:
            available_at = available_at.fillna(pd.to_datetime(history['standings_result_available_at'], utc=True))
    frame["_available"] = (aligned_times(history, None, default='kickoff_at') if timing == 'kickoff_day'
                           else availability_times(history, available_at)).to_numpy()
    if league_timezones is not None:
        from ..data.league_day import day_boundary
        release = day_boundary(history, aligned_times(history, None, default='kickoff_at'),
                               league_timezones, after_match=True)
        if available_at is not None:
            constraint = aligned_times(history, available_at, default='kickoff_at')
            release = release.where(constraint.notna()).mask(release.lt(constraint), constraint)
        frame['_available'] = availability_times(history, release).to_numpy()
    frame["kickoff_at"] = aligned_times(history, None, default="kickoff_at").to_numpy()
    for c in (*scope, "event_id", "team_id", "opponent_id"):
        frame[c] = pd.Series([_id(v) for v in frame[c].tolist()], index=frame.index, dtype=object)
    fixtures, scopes, skipped = {}, {}, []
    for key, pair in frame.groupby([*scope, "event_id"], sort=False, dropna=False):
        key = tuple(key)
        skey, event = key[:-1], key[-1]
        rows = pair.to_dict("records")
        if len(rows) != 2 or {r['side'] for r in rows} != {"home", "away"}:
            raise ValueError(f"Standings needs exactly two paired team rows for {key}.")
        home, away = sorted(rows, key=lambda r: r['side'] != 'home')
        if home['team_id'] != away['opponent_id'] or away['team_id'] != home['opponent_id'] or home['team_id'] == away['team_id']:
            raise ValueError(f"Conflicting paired standings identities for {key}.")
        for field in ("round", "kickoff_at", "status", "_available", "tournament_id", "stage_json", "is_awarded", "play_status", "result_review_json", "standings_result_available_at"):
            if field in home and not _equal(home[field], away[field]):
                raise ValueError(f"Inconsistent paired {field} for {key}.")
        approved = [r.get(field) for r in (home, away)
                    for field in ('standings_goals_for', 'standings_goals_against')]
        present = [pd.notna(value) for value in approved]
        if any(present) and not all(present):
            raise ValueError(f"Incomplete approved standings score pair for {key}; both scores on both team rows are required.")
        if not any(present) and pd.notna(home.get('standings_result_available_at')):
            raise ValueError(f"Approved standings release for {key} requires a complete approved score pair.")
        points = [r.get(field) for r in (home, away)
                  for field in ('standings_points_for', 'standings_points_against')]
        point_present = [pd.notna(value) for value in points]
        if any(point_present) and not all(point_present):
            raise ValueError(f"Incomplete reviewed standings points pair for {key}; both points on both team rows are required.")
        reviewed_points = all(point_present)
        review = None
        if reviewed_points:
            if not all(present):
                raise ValueError(f"Reviewed standings points for {key} require complete approved standings goals too.")
            try:
                review = json.loads(home.get('result_review_json'))
            except (TypeError, ValueError):
                pass
            if (not isinstance(review, dict) or review.get('reviewed') is not True
                    or not isinstance(review.get('source'), str) or not review['source'].strip()):
                raise ValueError(f"Reviewed standings points for {key} require result_review_json with reviewed=true and a nonempty source reference.")
        for field, other in (("goals_for", "goals_against"), ("standings_goals_for", "standings_goals_against"),
                             ("standings_points_for", "standings_points_against")):
            if field in home and (other not in away or not _equal(home[field], away[other]) or not _equal(away[field], home[other])):
                raise ValueError(f"Inconsistent paired {field} for {key}.")
        teams = members.get(skey, set())
        if len(teams) < 2 or not {home['team_id'], away['team_id']} <= teams:
            raise ValueError(f"Incomplete/conflicting membership or N<2 for {skey}.")
        round_ = home['round']
        if isinstance(round_, bool) or not isinstance(round_, Real) or pd.isna(round_) or round_ < 1 or round_ % 1:
            raise ValueError(f"Reliable positive integer round metadata required for {key}.")
        kick, available = home['kickoff_at'], home['_available']
        if pd.isna(kick):
            raise ValueError(f"Missing scheduled kickoff for {key}.")
        if ('standings_table_id' not in scope or allow_incomplete_schedule) and 'stage_json' in home and pd.notna(home['stage_json']):
            stage = json.loads(home['stage_json']) if isinstance(home['stage_json'], str) else home['stage_json']
            if not isinstance(stage, dict) or set(stage) - {'round'}:
                raise ValueError(f"Unsupported stage metadata for {key}; supply verified independent standings_table_id/rule or resolve carry/reset rules.")
        explicit = all(present)
        special = (pd.notna(home.get('is_awarded')) and bool(home.get('is_awarded'))) or (pd.notna(home.get('result_review_json')) and bool(home.get('result_review_json')))
        if special and not explicit:
            release_requirement = ' and known standings_result_available_at' if timing != 'kickoff_day' else ''
            raise ValueError(f"Awarded/revised result {key} needs approved standings_goals_for/against{release_requirement}.")
        if explicit and (timing != 'kickoff_day' or (league_timezones is not None and pd.notna(home.get('standings_result_available_at')))):
            release = home.get('standings_result_available_at')
            if pd.isna(release):
                raise ValueError("Approved standings scores need a known ruling/result release time.")
            release = pd.to_datetime(release, utc=True)
            if pd.isna(release):
                raise ValueError('Approved standings scores need a known ruling/result release time.')
            if pd.notna(available):
                available = max(available, release)
        elif not explicit and any(pd.notna(home[c]) and home[c] != 0 for c in extra if c.startswith(('team_score_', 'opponent_score_'))):
            raise ValueError(f"Extra-time/shootout result {key} needs explicit approved league-result scores.")
        gf = _score(home['standings_goals_for'] if explicit else home['goals_for'])
        ga = _score(home['standings_goals_against'] if explicit else home['goals_against'])
        administrative = {}
        if reviewed_points:
            hp, ap = _score(home['standings_points_for']), _score(home['standings_points_against'])
            if (hp, ap) not in ((3, 0), (0, 3), (1, 1), (0, 0)):
                raise ValueError(f"Reviewed standings points for {key} must describe a 3/1/0 match outcome; deductions/carry-over are unsupported.")
            administrative = dict(home_points=hp, away_points=ap, points_review=review)
        valid = home['status'] == 'finished' and gf is not None and ga is not None and pd.notna(available)
        play = home.get('play_status')
        if pd.notna(play) and any(t in str(play).lower() for t in ('abandon', 'unplayed', 'cancel')) and not explicit:
            valid = False
        item = dict(scope=skey, event=event, home=home['team_id'], away=away['team_id'],
                    kickoff=kick, available=available, round=int(round_), gf=gf, ga=ga, valid=bool(valid), **administrative)
        fixtures[key] = item
        scopes.setdefault(skey, []).append(item)
        if not valid:
            skipped.append(dict(scope=list(skey), event=event, reason='incomplete_or_unavailable_result'))
    for skey, matches in scopes.items():
        # Validate the explicitly supported round-robin schedule, including
        # unfinished fixtures. Mere provider "complete" flags are insufficient.
        selected = frame.loc[(frame[list(scope)].apply(tuple, axis=1) == skey)]
        rule = native_rule(selected, 'standings') if 'native_standings_rule' in selected else None
        native = bool(rule and rule.get('policy') == 'native_scoped_preprocessing_v1')
        scope_meetings = rule['meetings_per_pair'] if native else meetings_per_pair
        scope_incomplete = rule['allow_incomplete_schedule'] if native else allow_incomplete_schedule
        teams = members[skey]
        counts = Counter(frozenset((r['home'], r['away'])) for r in matches)
        repetitions = set(counts.values())
        allowed = {3} if scope_meetings == 3 else {1, 2}
        if scope_incomplete:
            # A reviewed independent regular table can end early (e.g. COVID).
            # Future unplayed fixtures are not inputs to last-w result ranks.
            # Require explicit table/rule/format declarations; never infer an
            # independent competition from an arbitrary sparse fixture graph.
            if 'standings_table_id' not in scope:
                raise ValueError('Incomplete schedules require an explicit independent standings_table_id and standings_rule.')
            directed = Counter((r['home'], r['away']) for r in matches)
            venue_limit = (scope_meetings + 1)//2
            if any(n > scope_meetings for n in counts.values()) or any(n > venue_limit for n in directed.values()):
                raise ValueError(f'Conflicting or repeated pair in incomplete independent schedule for {skey}.')
            total_rounds = (len(teams)-1 if len(teams)%2 == 0 else len(teams))*scope_meetings
            if any(r['round'] > total_rounds for r in matches):
                raise ValueError(f'Round exceeds declared independent schedule for {skey}.')
            for round_ in {r['round'] for r in matches}:
                participants = [t for r in matches if r['round'] == round_ for t in (r['home'],r['away'])]
                if len(participants) != len(set(participants)):
                    raise ValueError(f'Duplicate team within round of incomplete independent schedule for {skey}.')
        elif len(counts) != len(teams)*(len(teams)-1)//2 or len(repetitions) != 1 or not repetitions <= allowed:
            if scope_meetings == 3:
                raise ValueError(f"Incomplete triple round-robin schedule for {skey}; every roster pair must meet exactly three times.")
            raise ValueError(f"Incomplete schedule or unsupported split/playoff format for {skey}; requires a complete independent single/double round-robin table.")
        if not scope_incomplete and repetitions == {2} and len({(r['home'],r['away']) for r in matches}) != len(matches):
            raise ValueError(f"Conflicting home/away schedule for {skey}.")
        if scope_meetings == 3 and not scope_incomplete:
            directed = Counter((r['home'], r['away']) for r in matches)
            if any(directed[a,b] not in (1,2) or directed[b,a] not in (1,2) for a,b in directed):
                raise ValueError(f"Triple round-robin home/away schedule must split each pair's venues 2/1 for {skey}.")
        selected = frame.loc[(frame[list(scope)].apply(tuple, axis=1) == skey)]
        if scope_incomplete and 'tournament_id' in selected and selected.tournament_id.nunique(dropna=False) > 1:
            raise ValueError(f'Multiple stages in incomplete independent regular schedule for {skey}.')
        if 'standings_table_id' not in scope and 'tournament_id' in selected and selected.tournament_id.nunique(dropna=False) > 1:
            raise ValueError(f"Multiple stages for {skey}; explicit independently verified table scope is required.")
        first = [r for r in matches if r['round'] == 1]
        first_teams = [t for r in first for t in (r['home'], r['away'])]
        if not native and (len(first) != len(teams)//2 or len(set(first_teams)) != len(first_teams)):
            raise ValueError(f"Incomplete/ambiguous first-round fixture set for {skey}.")
    canonical = sorted((json.dumps(r, default=str, sort_keys=True) for r in frame.to_dict('records')))
    policy = _policy(timing, any('home_points' in m for m in fixtures.values()))
    identity_fields = dict(rows=canonical, members=sorted((str(k), sorted(map(str,v))) for k,v in members.items()), policy=policy)
    if league_timezones is not None:
        identity_fields['league_calendar_v1'] = league_timezones
    if meetings_per_pair is not None:
        identity_fields['meetings_per_pair'] = meetings_per_pair
    if allow_incomplete_schedule:
        identity_fields['allow_incomplete_schedule'] = True
    identity = sha256(json.dumps(identity_fields, sort_keys=True).encode()).hexdigest()
    return scope, members, scopes, fixtures, skipped, identity


def _query_keys(history, scope, fixtures, cutoffs, *, timing='available_at_cutoff', league_timezones=None):
    times = aligned_times(history, cutoffs, default='kickoff_at')
    if league_timezones is not None:
        from ..data.league_day import day_boundary
        if (times > aligned_times(history, None, default='kickoff_at')).any():
            raise ValueError('Standings prediction cutoff cannot follow target kickoff')
        times = day_boundary(history, times, league_timezones)
    anchors = {}
    for match in fixtures.values():
        key = (*match['scope'], match['round'])
        anchors[key] = min(anchors.get(key, match['kickoff']), match['kickoff'])
    rows = []
    issuance = {}
    columns = [*scope, 'event_id', 'team_id', 'opponent_id', 'kickoff_at']
    for values, requested in zip(history[columns].itertuples(index=False, name=None), times):
        skey = tuple(_id(x) for x in values[:len(scope)])
        event, team, opponent = map(_id, values[len(scope):len(scope)+3])
        match = fixtures.get((*skey, event))
        kick = pd.to_datetime(values[-1], utc=True)
        if match is None or {team, opponent} != {match['home'], match['away']} or kick != match['kickoff']:
            raise ValueError('Query identity/kickoff does not match the complete standings schedule.')
        q = (kick if timing == 'kickoff_day' else anchors[(*skey, match['round'])]) if cutoffs is None else requested
        if pd.isna(q) or q > kick:
            raise ValueError('Standings requires known prediction cutoffs no later than target kickoff.')
        if league_timezones is not None:
            q = requested
        elif timing == 'kickoff_day':
            if q.normalize() != kick.normalize():
                raise ValueError('Kickoff-day standings require a forecast on the target kickoff calendar date.')
            q = kick.normalize()
        key = (*skey, event)
        if key in issuance and issuance[key] != q:
            raise ValueError('Paired fixture queries must have identical standings prediction cutoffs.')
        issuance[key] = q
        rows.append((skey, q, team, opponent))
    return rows


class StandingsRun:
    """Owned rank snapshots at exact requested cutoffs; safe copies on access.

    Persistence is lookup-only. Never infer continuation from rank snapshots.
    """
    def __init__(self, snapshots, publications, metadata, fixtures):
        self._snapshots = snapshots.copy(deep=True)
        self._publications = deepcopy(publications)
        self._metadata = deepcopy(metadata)
        self._fixtures = deepcopy(fixtures)
        self._lookup = None

    @property
    def snapshots(self):
        return self._snapshots.copy(deep=True)

    @property
    def publications(self):
        return deepcopy(self._publications)

    @property
    def metadata(self):
        return deepcopy(self._metadata)

    def features(self, history, expression, *, cutoffs=None):
        if self._metadata.get('policy') not in CURRENT_POLICIES:
            raise ValueError('Legacy standings publication policy: rebuild feature artifacts from full source history; saved snapshots remain inspection-only.')
        scope = tuple(self._metadata['scope'])
        if set(expression.normalized_ranks) - set(self._metadata['windows']):
            raise ValueError('Requested form windows are absent from saved standings.')
        venues = ('home', 'away') if expression.venue == 'same' else (expression.venue,)
        if set(venues) - set(self._metadata.get('venues', ['all'])):
            raise ValueError('Requested venues are absent from saved standings; rebuild the required venue tables.')
        queries = _query_keys(history, scope, self._fixtures, cutoffs,
                              timing=self._metadata.get('timing', 'available_at_cutoff'),
                              league_timezones=self._metadata.get('league_timezones'))
        if self._lookup is None:
            self._lookup = {tuple(r[c] for c in (*scope, 'recorded_at', 'team_id', 'window')) + (r.get('venue', 'all'),):r
                            for r in self._snapshots.to_dict('records')}
        lookup = self._lookup
        columns, output, audits = [], [], []
        roles = {'for':('team',), 'against':('opponent',), 'both':('team','opponent')}[expression.side]
        selected = ([0] if expression.include_raw else []) + list(expression.normalized_ranks)
        for role in roles:
            for w in selected:
                columns.append(role + '::' + ('' if expression.venue == 'all' else expression.venue + '::') + (f'form_rank_{w}' if w else ('season_position_over_n' if expression.normalize else 'season_position')))
        for (skey, q, team, opponent), event in zip(queries, history.event_id.tolist()):
            focal_venue = 'home' if self._fixtures[(*skey, _id(event))]['home'] == team else 'away'
            values, audit = [], []
            for role in roles:
                t = team if role == 'team' else opponent
                venue = expression.venue
                if venue == 'same':
                    venue = focal_venue if role == 'team' else ('away' if focal_venue == 'home' else 'home')
                for w in selected:
                    row = lookup.get((*skey, q, t, w, venue))
                    if row is None:
                        raise ValueError('Saved standings do not cover this exact query cutoff; rebuild from full source history.')
                    rank, n = row['rank'], row['team_count']
                    values.append((n-rank)/(n-1) if w else rank/n if expression.normalize else rank)
                    audit.append(dict(team_id=t, window=w, effective_count=row['effective_count'],
                                      publication_id=row['publication_id'], publication_rule=self._metadata['publication_rule'],
                                      **({'venue': venue} if expression.venue != 'all' else {})))
            output.append(values)
            audits.append(audit)
        result = pd.DataFrame(output, index=history.index, columns=columns, dtype=float)
        result.attrs['standings_audit'] = dict(source=self.metadata, publications=self.publications, rows=audits)
        return result

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if (path/'standings.json').exists() or (path/'snapshots.parquet').exists():
            raise FileExistsError('Standings artifacts already exist.')
        fixtures = []
        for m in self._fixtures.values():
            r = dict(m, scope=list(m['scope']), kickoff=m['kickoff'].isoformat(), available=None if pd.isna(m['available']) else m['available'].isoformat())
            fixtures.append(r)
        versions = {POLICY: 3, DAILY_POLICY: 4, REVIEWED_POLICY: 5, REVIEWED_DAILY_POLICY: 6,
                    VERSIONED_POLICY: 7, VERSIONED_DAILY_POLICY: 8}
        version = versions.get(self._metadata.get('policy'), 2 if 'venues' in self._metadata else 1)
        if 'league_timezones' in self._metadata:
            version = {4: 9, 6: 10, 8: 11}[version]
        body = dict(version=version, metadata=self.metadata, publications=self.publications, fixtures=fixtures)
        payload = json.dumps(body, default=_json_scalar, allow_nan=False, indent=2)
        self._snapshots.to_parquet(path/'snapshots.parquet', index=False, compression='zstd')
        (path/'standings.json').write_text(payload+'\n', encoding='utf-8')

    @classmethod
    def load(cls, directory):
        path = Path(directory)
        body = json.loads((path/'standings.json').read_text(encoding='utf-8'))
        if body['version'] in (9, 10, 11):
            from ..data.league_day import league_zones
            league_zones(body['metadata'].get('league_timezones'))
            if body['metadata'].get('calendar_policy') != 'league_day_v1':
                raise ValueError('Invalid daily standings calendar policy')
            body['version'] = {9: 4, 10: 6, 11: 8}[body['version']]
        elif 'league_timezones' in body['metadata'] or 'calendar_policy' in body['metadata']:
            raise ValueError('Legacy standings artifacts cannot specify a league calendar')
        if (body['version'], body['metadata']['policy']) not in ((1, LEGACY_POLICY), (2, LEGACY_POLICY), (3, POLICY), (4, DAILY_POLICY), (5, REVIEWED_POLICY), (6, REVIEWED_DAILY_POLICY), (7, VERSIONED_POLICY), (8, VERSIONED_DAILY_POLICY)):
            raise ValueError('Unsupported standings artifact version/policy.')
        fixtures = {}
        for m in body['fixtures']:
            m['scope'] = tuple(m['scope'])
            m['kickoff'] = pd.Timestamp(m['kickoff'])
            m['available'] = pd.NaT if m['available'] is None else pd.Timestamp(m['available'])
            fixtures[(*m['scope'],m['event'])] = m
        snapshots = pd.read_parquet(path/'snapshots.parquet')
        expected_rule = ('original_kickoff_and_result_version_available_at_cutoff' if body['metadata']['policy'] in VERSIONED_POLICIES
                         else DAILY_PUBLICATION_RULE if body['metadata']['policy'] in DAILY_POLICIES else PUBLICATION_RULE)
        if body['version'] >= 3 and ('gate_open' in snapshots or any('gate_open' in p for p in body['publications']) or body['metadata'].get('publication_rule') != expected_rule):
            raise ValueError('Inconsistent standings publication schema; rebuild from source, do not relabel legacy snapshots.')
        if body['metadata']['policy'] in DAILY_POLICIES and body['metadata'].get('timing') != 'kickoff_day':
            raise ValueError('Inconsistent daily standings timing schema.')
        if body['version'] in (5, 6) and body['metadata'].get('points_rule') != 'reviewed_fixture_points_else_score_3_1_0':
            raise ValueError('Inconsistent reviewed standings points schema.')
        if body['version'] in (7, 8) and (body['metadata'].get('result_version_schema') != 1
                or body['metadata'].get('points_rule') != 'journal_points_else_ordinary_score_3_1_0'
                or not isinstance(body['metadata'].get('result_versions'), list)):
            raise ValueError('Inconsistent publication-versioned standings schema.')
        if body['version'] in (7, 8):
            expected_timing = 'kickoff_day' if body['version'] == 8 else 'available_at_cutoff'
            if (body['metadata'].get('timing') != expected_timing
                    or body['metadata'].get('ordinary_result_timing') != expected_timing):
                raise ValueError('Inconsistent publication-versioned standings timing schema.')
            journal_digest = sha256(json.dumps(body['metadata']['result_versions'], sort_keys=True).encode()).hexdigest()
            if body['metadata'].get('result_versions_sha256') != journal_digest:
                raise ValueError('Publication-versioned standings journal fingerprint mismatch.')
            from .standings_versions import validate_saved_versions
            validate_saved_versions(body['metadata'], fixtures)
        return cls(snapshots, body['publications'], body['metadata'], fixtures)


def build_standings(history, *, team_seasons, normalized_ranks=(5,), queries=None, cutoffs=None, available_at=None, venues=('all',), timing='available_at_cutoff', meetings_per_pair=None, allow_incomplete_schedule=False, result_versions=None, league_timezones=None):
    """Build complete tables once per distinct scope/cutoff, without fitting.

    By default history must include the complete schedule/results; the reviewed
    incomplete-calendar opt-in is described below. queries may be a subset.
    Default cutoffs freeze each original round at its earliest scheduled kickoff.
    Explicit cutoffs must be actual native issuance times, never outcome times.
    Missing/unfinished results do not consume form slots. Late releases insert in
    kickoff/event chronology; already emitted snapshots are never revised.
    Optional venues builds league-wide home-only/away-only tables, filtering
    before each team's last-w matches. Every cutoff publishes eligible totals,
    including zero totals for idle teams; no opening-round barrier is applied.

    timing='kickoff_day' uses the retrospective kickoff-day convention: all
    finished eligible results strictly before the target UTC calendar date,
    irrespective of publication metadata. All same-day queries share a table;
    original round metadata does not determine the cutoff. Explicit cutoffs
    must fall on the target date. The default preserves timestamp-based runs.
    For an explicitly verified independent triple round robin (e.g. Scottish
    pre-split rounds 1-33), daily timing also accepts meetings_per_pair=3. Every
    roster pair must have all three scheduled fixtures with a 2/1 venue split.
    This changes schedule validation only; rank arithmetic is unchanged. Split
    groups and carry-over rules remain unsupported. A reviewed incomplete
    independent regular table can opt into allow_incomplete_schedule=True with
    explicit standings_table_id/standings_rule and meetings_per_pair=1, 2 or 3.
    The complete roster, complete first-round metadata, stage, pair, venue and
    round bounds are still checked. This changes calendar acceptance only;
    ranking, windows, ties, normalization and result eligibility are unchanged.
    Callers must establish that all eligible past results are present. This
    option does not infer missing results, award points or fill a schedule.

    A reviewed administrative outcome may supply standings_points_for/against
    on both perspectives independently of complete standings_goals_for/against.
    The points must form a 3/1/0 match outcome and result_review_json must contain
    reviewed=true and a source reference. W/D/L follows those explicit points;
    goals and tie-break arithmetic remain separate. This produces a new
    versioned policy; ordinary score-only runs and saved policies are unchanged.
    Timestamp timing still requires standings_result_available_at; daily timing
    applies the user's retrospective kickoff-day convention.

    Supplying result_versions selects a separate publication-versioned policy.
    Its explicit initial result and revisions are resolved at each original
    query cutoff and replace the same fixture at its original kickoff position.
    Every administrative/reviewed fixture then requires complete journal
    provenance; unknown releases do not silently use a final score. Ordinary
    result timing remains the declared timing convention. Existing saved and
    explicitly retrospective calls without a journal are unchanged.
    """
    from ..features.standings import DerivedStandings
    from .standings_reviews import apply_known_standings_reviews
    history = apply_known_standings_reviews(history)
    if league_timezones is not None:
        from ..data.league_day import league_zones
        league_timezones = league_zones(league_timezones)
        if timing != 'kickoff_day':
            raise ValueError('League calendar standings require kickoff_day timing')
    if result_versions is not None:
        from .standings_versions import build_versioned_standings
        return build_versioned_standings(history, team_seasons=team_seasons, result_versions=result_versions,
            normalized_ranks=normalized_ranks, queries=queries, cutoffs=cutoffs, available_at=available_at,
            venues=venues, timing=timing, league_timezones=league_timezones, meetings_per_pair=meetings_per_pair,
            allow_incomplete_schedule=allow_incomplete_schedule)
    if timing not in TIMINGS:
        raise ValueError('Standings timing must be available_at_cutoff or kickoff_day.')
    if timing == 'kickoff_day' and available_at is not None and league_timezones is None:
        raise ValueError('Kickoff-day timing defines retrospective availability; do not supply available_at.')
    if type(allow_incomplete_schedule) is not bool:
        raise ValueError('allow_incomplete_schedule must be a boolean.')
    if allow_incomplete_schedule and (type(meetings_per_pair) is not int or meetings_per_pair not in (1,2,3)):
        raise ValueError('Incomplete independent schedules require explicit meetings_per_pair=1, 2 or 3.')
    if not allow_incomplete_schedule and meetings_per_pair is not None and (type(meetings_per_pair) is not int or meetings_per_pair != 3 or timing != 'kickoff_day'):
        raise ValueError('Only explicit meetings_per_pair=3 with kickoff_day timing is supported; omit it for legacy single/double schedules.')
    publication_rule = DAILY_PUBLICATION_RULE if timing == 'kickoff_day' else PUBLICATION_RULE
    windows = DerivedStandings(normalized_ranks, include_raw=True).normalized_ranks
    if isinstance(venues, str) or not isinstance(venues, (tuple, list)) or not venues or any(v not in ('all', 'home', 'away') for v in venues):
        raise ValueError('Standings venues must be a nonempty sequence of all, home and/or away.')
    venues = tuple(dict.fromkeys(venues))
    extended = venues != ('all',)
    if _native_scoped(history):
        from ..data.native_integration import native_rule
        rows = []
        for key, group in history.groupby(['competition_id', 'season_id', 'standings_table_id'], sort=False):
            rule = native_rule(group, 'standings')
            if rule.get('policy') != 'native_scoped_preprocessing_v1':
                raise ValueError('Native scoped standings require a supported, versioned rule')
            members = team_seasons.loc[team_seasons.competition_id.eq(key[0]) & team_seasons.season_id.eq(key[1])]
            if not set(rule['team_ids']) <= set(members.team_id):
                raise ValueError('Native standings membership evidence is incomplete')
            members = members.loc[members.team_id.isin(rule['team_ids'])].copy()
            members['standings_table_id'] = key[2]
            rows.append(members)
        team_seasons = pd.concat(rows, ignore_index=True)
    scope, members, groups, fixtures, skipped, identity = _canonical(history, team_seasons, available_at, timing=timing, league_timezones=league_timezones, meetings_per_pair=meetings_per_pair,
        allow_incomplete_schedule=allow_incomplete_schedule)
    reviewed = [m for m in fixtures.values() if 'home_points' in m]
    policy = _policy(timing, bool(reviewed))
    queries = history if queries is None else queries
    query_rows = _query_keys(queries, scope, fixtures, cutoffs, timing=timing, league_timezones=league_timezones)
    requested = {}
    for skey, q, _, _ in query_rows:
        requested.setdefault(skey, set()).add(q)
    snapshots, publications = [], []
    late = 0
    for skey, times in sorted(requested.items(), key=lambda item: repr(item[0])):
        teams = sorted(members[skey], key=lambda t:(type(t).__name__,str(t)))
        matches = groups[skey]
        events = sorted((m for m in matches if m['valid']), key=lambda m:(max(m['available'], m['kickoff']+pd.Timedelta(1,'ns')), m['kickoff'], str(m['event'])))
        for venue in venues:
            histories = {t:[] for t in teams}
            totals = {w:{t:[0]*8 for t in teams} for w in (0,*windows)}
            used, cursor = [], 0
            for q in sorted(times):
                while cursor < len(events) and events[cursor]['available'] <= q and events[cursor]['kickoff'] < q:
                    m = events[cursor]
                    cursor += 1
                    used.append(m['event'])
                    for team, gf, ga, side in ((m['home'],m['gf'],m['ga'],'home'),(m['away'],m['ga'],m['gf'],'away')):
                        if venue != 'all' and venue != side:
                            continue
                        points = m.get('home_points' if side == 'home' else 'away_points')
                        if points is None:
                            contribution = (1,int(gf>ga),int(gf==ga),int(gf<ga),score_points(gf, ga),gf,ga,gf-ga)
                        else:
                            contribution = (1,int(points==3),int(points==1),int(points==0),points,gf,ga,gf-ga)
                        past = histories[team]
                        order = (m['kickoff'], type(m['event']).__name__, m['event'])
                        at = bisect_left(past, order, key=lambda entry:entry[0])
                        late += int(at < len(past))
                        for w in (0,*windows):
                            if w and at < len(past)+1-w:
                                continue
                            dropped = past[-w][1] if w and len(past) >= w else (0,)*8
                            totals[w][team] = [a+b-c for a,b,c in zip(totals[w][team],contribution,dropped)]
                        past.insert(at,(order,contribution))
                pid = len(publications)
                publications.append(dict(scope=list(skey), cutoff=q.isoformat(), publication_rule=publication_rule, eligible_result_count=len(used),
                    **({"venue": venue} if extended else {}),
                    contributing_events=list(used),
                    latest_kickoff=None if not used else max(fixtures[(*skey,e)]['kickoff'] for e in used).isoformat()))
                for w in (0,*windows):
                    rows = [totals[w][t] for t in teams]
                    for t, arithmetic, rank in zip(teams, rows, competition_ranks(rows)):
                        snapshots.append(dict(zip(scope,skey), team_id=t, recorded_at=q, window=w, rank=rank,
                            **({"venue": venue} if extended else {}),
                            team_count=len(teams), effective_count=min(w,len(histories[t])) if w else len(histories[t]),
                            publication_id=pid, **dict(zip(TOTALS,arithmetic))))
    metadata = dict(policy=policy, publication_rule=publication_rule, scope=list(scope), windows=list(windows), source_sha256=identity,
        state_sha256=sha256(json.dumps([identity,sorted(windows),policy]).encode()).hexdigest(),
        query_sha256=sha256(repr(sorted((str(k),sorted(str(t) for t in v)) for k,v in requested.items())).encode()).hexdigest(),
        ranking=['points_desc','gd_desc','gf_desc','ga_asc','competition_ranks'],
        availability='retrospective_kickoff_day' if timing == 'kickoff_day' else 'known_result_or_approved_release_only' if available_at is None else 'explicit_with_reviewed_bounds',
        skipped=skipped, late_team_insertions=late, table_computations=len(publications),
        persistence='exact_cutoff_lookup_only', schedule='verified_balanced_single_or_double_round_robin')
    if extended:
        metadata['venues'] = list(venues)
        metadata['state_sha256'] = sha256(json.dumps([identity, sorted(windows), sorted(venues), policy]).encode()).hexdigest()
    if timing == 'kickoff_day':
        metadata['timing'] = timing
    if meetings_per_pair is not None:
        metadata['meetings_per_pair'] = meetings_per_pair
        metadata['schedule'] = 'verified_independent_triple_round_robin_2_1_venues'
    if allow_incomplete_schedule:
        metadata['schedule'] = 'explicit_independent_regular_incomplete_schedule'
        metadata['allow_incomplete_schedule'] = True
    if _native_scoped(history):
        metadata['schedule'] = 'verified_native_independent_table_scopes'
        metadata['native_scope_rules'] = sorted(history.native_standings_rule.dropna().unique().tolist())
    if league_timezones is not None:
        metadata.update(calendar_policy='league_day_v1', league_timezones=league_timezones, availability='prior_league_completion_day')
    if reviewed:
        metadata['points_rule'] = 'reviewed_fixture_points_else_score_3_1_0'
        metadata['reviewed_points'] = [dict(scope=list(m['scope']), event=m['event'],
            home_points=m['home_points'], away_points=m['away_points'], review=m['points_review']) for m in reviewed]
    return StandingsRun(pd.DataFrame(snapshots), publications, metadata, fixtures)
