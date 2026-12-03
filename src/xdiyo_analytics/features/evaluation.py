"""Evaluate feature expressions using shared history eligibility and alignment."""

from .history import availability_times

from numbers import Integral, Real

from .expressions import (
    EMA, Expr, H2H, ForAgainst, IsHome, Lag, NormalizedStanding,
    RollingMean, RollingStd, RollingSkewness, RollingZScore, Stat, MatchScore,
)
from .history import eligible_history_rows, league_season_team_counts
from .ratings import BayesianFixture, BayesianRating, MatchResultGlicko, Rating, StatGlicko
from .league import League, LeaveOneOut, LeaguePopulation, reduce_league
from .warmup import WarmStart, SeededEMA, evaluate_warm_start
from .transitions import TransitionContext
from .composition import Constant, ARITHMETIC, operands, constant_frame, arithmetic_frame
from .contextual import RestDays, CalendarFeature, SeasonProgress, evaluate_context_features
from .spatial import Heatmap, RegionMass, heatmap_values, region_values, finalize_spatial
from .point_geometry import SpatialPointSummary, point_summary_source, point_summary_values
from .spatial_distribution import SpatialEntropy, SpatialConcentration, distribution_values, validate_distribution_source
from .spatial_distance import SpatialHistoricalDeviation, SpatialFixtureDistance, deviation_values, fixture_values
from .movement import TeamMovement, movement_records, statistical_context
from .standings import DerivedStandings
from .countdown import SeasonCountdown, season_countdown
from .binned import BinnedAggregate, binned_values
from .weighted import RollingWeightedMean, weighted_values
from .inspector import HistoryInspector, Inspection


def evaluate_features(history, features, *, group_by=("team_id", "competition_id"),
                      cutoffs=None, available_at=None, team_counts=None, ratings=None,
                      team_seasons=None, season_starts=None, keyed=False, heatmaps=None,
                      rating_runs=None, standings_history=None, standings_available_at=None,
                      standings_run=None, schedule_history=None, league_timezones=None, binned_diagnostics=None):
    """Evaluate a mapping of output names to expressions; preserve row/index order.

    binned_diagnostics optionally receives per-row bin edges, occupancy, valid counts
    and aggregates for named binned expressions, separate from model columns.

    rating_runs optionally receives the RatingRun objects used by this evaluation
    for later diagnostics. It does not change feature values or fit new models.

    Stat references observed values and needs a historical operator at the root;
    IsHome and NormalizedStanding are current-match context and can stand alone.
    Default Stat perspective is 'for'. None periods and 'both' perspectives
    expand into separate columns suffixed with the source identity. One-column
    expressions use exactly the requested output name.

    Heatmap reads exported points supplied through heatmaps=. Lag, rolling
    operators and EMA process its cells using the same temporal eligibility as
    statistics. Raw current-match Heatmap values cannot be prediction features.
    Their venue='same' restricts eligible history to the target venue before the
    match window; venue='all' keeps both. Fixed 'home'/'away' selects that
    historical venue regardless of the target fixture side. Spatial history is reduced in focal-team
    coordinates, then home-oriented final Away grids rotate by 180 degrees.
    RegionMass integrates source cells in the focal frame. Spatial descriptors
    in result.attrs['spatial_features'] travel through dataset assembly.

    Rolling windows count eligible matches, including matches with missing
    measures. Reductions use available finite values within that window; Lag
    never skips a missing measure to reach an older match. Std defaults to ddof=1.
    Z-score uses the most recent eligible value and INCLUDES it in its window;
    missing latest values, insufficient data and zero spread give NaN. EMA skips
    missing measures without decay and starts at the first observed value.

    HistoryInspector optionally restricts a reducer to its latest uninterrupted
    run of usable observations. It changes only that reducer's candidates, not
    fixture chronology or another feature's history.

    Nested temporal expressions evaluate their child at each historical row's
    own configured cutoff, then apply the outer operator to those past outputs.
    H2H applies ordered team/opponent grouping to its wrapped expression and
    enclosing historical operators. No output uses the target's observed stats.

    Default grouping crosses seasons, combines venues and keeps competitions
    separate. See eligible_history_rows for explicit cutoff/availability options.
    Without available_at, earlier finished kickoffs are a retrospective proxy,
    not evidence of historical publication/completion time.

    Standings use distinct team membership per competition/season in the full
    input (or a supplied Series from league_season_team_counts). Missing position
    gives zero by default. Standings have no automatic prior or coverage dependency.

    MatchResultGlicko and StatGlicko build independent state streams once per
    source/configuration in this evaluation. Rating(name) reads a prebuilt
    RatingRun supplied through ratings={name: run}, including custom state fields.
    Rating nodes own their scope; group_by applies to lag/rolling history instead.
    Outputs are aligned training features as well as future-prediction inputs.

    BayesianRating and BayesianFixture share one score filter per fixed model.
    Their parameters are never trained here. Team fields retain the focal-team
    perspective; fixture fields refer to the actual home/away sides. Full state
    is retained independently of the requested output columns. Per-column
    feature_scopes metadata marks fixture outputs for match-layout assembly.
    Identity-keyed prediction_cutoffs metadata accompanies those outputs so
    assembly can validate copies even after rows are shuffled or filtered.

    League populations support pooled round/match/day windows and optional LOO.
    WarmStart explicitly enables SeededEMA or a rating transition policy for its
    child only. team_seasons supplies movement evidence; season_starts can set
    transition boundaries before opening fixtures. No wrapper means no warm-up.

    keyed=True replaces the output index with explicit match/team/side identifiers
    for dataset assembly. Values and row order are unchanged. Default False keeps
    the original history index. Keyed output can safely be shuffled before joining
    labels; its keys must remain attached when saving or transforming the frame.
    """
    return _evaluation(history, features, group_by=group_by, cutoffs=cutoffs, available_at=available_at,
        team_counts=team_counts, ratings=ratings, team_seasons=team_seasons, season_starts=season_starts,
        keyed=keyed, heatmaps=heatmaps, rating_runs=rating_runs, standings_history=standings_history,
        standings_available_at=standings_available_at, standings_run=standings_run, schedule_history=schedule_history,
        league_timezones=league_timezones, binned_diagnostics=binned_diagnostics)


def _evaluation(history, features, *, group_by=("team_id", "competition_id"),
                      cutoffs=None, available_at=None, team_counts=None, ratings=None,
                      team_seasons=None, season_starts=None, keyed=False, heatmaps=None,
                      rating_runs=None, standings_history=None, standings_available_at=None,
                      standings_run=None, schedule_history=None, league_timezones=None, binned_diagnostics=None, operands_only=False):
    import numpy as np
    import pandas as pd

    if not features:
        raise ValueError("Provide at least one named feature expression.")
    if not isinstance(keyed, bool):
        raise TypeError("keyed must be a boolean.")
    if isinstance(group_by, str):
        group_by = (group_by,)
    else:
        group_by = tuple(group_by)
    if history.attrs.get('data_selection'):
        from ..data.catalogue.integration import validate_feature_selection
        validate_feature_selection(history, features)
        from .history import aligned_times
        if cutoffs is not None and aligned_times(history,cutoffs,default='kickoff_at').gt(history.kickoff_at).any():
            raise ValueError('Named dataset cutoff cannot exceed its frozen interval start')
        available_at=history['catalogue_history_available_at']
    cache, histories, rating_cache = {}, {}, {}
    evaluation_stack, dependencies = [], {}
    point_sources = {}
    validated_grids = {}
    distance_audits = {}
    retained_ratings = dict(ratings or {})

    def retain_rating(run):
        if rating_runs is not None and not any(value is run for value in retained_ratings.values()):
            key = f"feature:{name}"
            while key in retained_ratings:
                key += ":rating"
            retained_ratings[key] = run
    if league_timezones is not None:
        from ..data.league_day import league_zones
        league_timezones = league_zones(league_timezones)
        if standings_run is not None and standings_run.metadata.get('league_timezones') != league_timezones:
            raise ValueError('Saved standings use a different league calendar')
    standings_producer = standings_run
    standings_windows = []
    standings_venues = []
    def find_standings(value):
        from dataclasses import fields, is_dataclass
        if isinstance(value, DerivedStandings):
            standings_windows.extend(w for w in value.normalized_ranks if w not in standings_windows)
            selected_venues = ('home', 'away') if value.venue == 'same' else (value.venue,)
            standings_venues.extend(v for v in selected_venues if v not in standings_venues)
        elif is_dataclass(value):
            for field in fields(value):
                find_standings(getattr(value, field.name))
    for expression in features.values():
        find_standings(expression)
    counts = team_counts
    population = None
    transitions = None
    stat_transitions = None
    movement_evidence = None

    def stat_context():
        nonlocal stat_transitions, movement_evidence
        if stat_transitions is None:
            base = TransitionContext(history, cutoffs=cutoffs, available_at=available_at,
                                     season_starts=season_starts)
            stat_transitions = statistical_context(base, team_seasons)
            movement_evidence = stat_transitions.movement_evidence
        return stat_transitions

    def transition_context():
        nonlocal transitions, population
        if population is None:
            population = LeaguePopulation(history, cutoffs=cutoffs, available_at=available_at)
        if transitions is None:
            transitions = TransitionContext(history, team_seasons=team_seasons,
                                            season_starts=season_starts, population=population)
        return transitions

    from .history import _eligible_history_index

    def history_rows(scope, venue='all'):
        if venue not in ('all', 'same', 'home', 'away'):
            raise ValueError('Historical venue must be all, same, home or away.')
        key = (scope, venue)
        if key not in histories:
            histories[key] = _eligible_history_index(
                history, group_by=group_by, head_to_head=scope, venue=venue,
                cutoffs=cutoffs, available_at=available_at,
            )
        return histories[key]

    def positive(value, label):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{label} must be a positive integer.")

    def roles(side):
        choices = {"for": ("team",), "against": ("opponent",), "both": ("team", "opponent")}
        if side not in choices:
            raise ValueError("side must be 'for', 'against' or 'both'.")
        return choices[side]

    def validate_grid_sources(node):
        if isinstance(node, Heatmap):
            if node not in validated_grids:
                validated_grids[node] = validate_distribution_source(history, heatmaps, node)
        elif hasattr(node, 'source'):
            validate_grid_sources(node.source)

    def known_reference(node):
        while isinstance(node, (H2H, WarmStart, RegionMass, SpatialEntropy, SpatialConcentration)):
            node = node.source
        if isinstance(node, (Stat, MatchScore, Heatmap, SpatialPointSummary, SpatialHistoricalDeviation, ForAgainst, League, LeaveOneOut)):
            raise ValueError("Z-score reference must be historical or known context.")
        if isinstance(node, ARITHMETIC):
            for child in operands(node):
                known_reference(child)

    def stat_values(node, side):
        metadata = history.attrs.get("stat_columns", {})
        columns = []
        for role in roles(side):
            columns.extend(name for name, info in metadata.items() if
                info["role"] == role and info["group_name"] == node.group and
                info["key"] == node.key and info["field"] == node.field and
                (node.period is None or info["period"] == node.period))
        if not columns:
            raise KeyError(f"Statistic is absent from the selected history: {node!r}")
        return history[columns].copy()

    release_columns = {}
    release_names = {col for col in history if isinstance(col, str) and col.startswith('available_at::')}

    def raw_releases(node, h2h):
        """Explicit release bounds for observed leaves; derived history has its own cutoff."""
        if isinstance(node, H2H):
            return raw_releases(node.source, True)
        if isinstance(node, ARITHMETIC):
            children = [raw_releases(child, h2h) for child in operands(node)]
            return [tuple(bound for child in children for bound in child[0])]
        if isinstance(node, (Stat, MatchScore)) or (
                isinstance(node, ForAgainst) and isinstance(node.source, (Stat, MatchScore))):
            from .history import aligned_times

            frame, _ = evaluate(node, h2h)
            bounds = []
            for col in frame.columns:
                name = f'available_at::{col}'
                if name not in release_names:
                    bounds.append(())
                    continue
                if name not in release_columns:
                    times = aligned_times(history, name, default='kickoff_at')
                    release_columns[name] = (times.astype('datetime64[ns, UTC]').astype('int64').to_numpy(),
                                             times.notna().to_numpy())
                bounds.append((release_columns[name],))
            return bounds
        # A guarded nested history already honors its own query cutoff. An
        # unguarded history cannot be masked retroactively if it consumed a
        # raw column with a later explicit release.
        if release_names and not isinstance(node, HistoryInspector):
            for field in ('source', 'weights', 'reference'):
                child = getattr(node, field, None)
                if isinstance(child, Expr) and any(raw_releases(child, h2h)):
                    raise ValueError("HistoryInspector cannot apply explicit source release times to an unguarded "
                                     "nested producer. Guard the reducer that consumes the observed source first.")
        frame, _ = evaluate(node, h2h)
        return [()] * frame.shape[1]

    def evaluate(node, h2h=False, rating_policy=None):
        # Track actual calls, including cache hits. Expression equality alone
        # cannot distinguish the same child evaluated in different H2H scopes.
        key = (node, h2h, rating_policy)
        if evaluation_stack:
            dependencies.setdefault(evaluation_stack[-1], {})[key] = None
        evaluation_stack.append(key)
        try:
            return evaluate_node(node, h2h, rating_policy)
        finally:
            evaluation_stack.pop()

    # A binned operand, including a current Bayesian lookup, must use the same
    # prediction day as the profile. Other named features keep their own timing.
    daily_evaluate = None
    daily_cutoffs = None
    daily_histories = {}
    daily_available = available_at

    def profile(node, h2h):
        nonlocal daily_cutoffs, daily_evaluate, daily_available
        if daily_cutoffs is None:
            from .history import aligned_times
            from ..data.league_day import day_boundary
            issuance = aligned_times(history, cutoffs, default='kickoff_at')
            if issuance.gt(aligned_times(history, None, default='kickoff_at')).any():
                raise ValueError('Prediction cutoffs must not follow the target kickoff.')
            daily_cutoffs = day_boundary(history, issuance, league_timezones or 'native')
            # A suspended game can have a reviewed completion date without an
            # exact final whistle. Only later local dates can use its result.
            resumed = 'completion_date' in history and history.completion_date.notna().any()
            if resumed:
                release = availability_times(history, available_at)
                next_day = day_boundary(history, aligned_times(history, None, default='kickoff_at'),
                                        league_timezones or 'native', after_match=True)
                daily_available = release.mask(history.completion_date.notna() & release.lt(next_day), next_day)
            daily_evaluate = evaluate if issuance.equals(daily_cutoffs) and not resumed else _evaluation(
                history, features, group_by=group_by, cutoffs=daily_cutoffs, available_at=daily_available,
                team_counts=team_counts, ratings=ratings, team_seasons=team_seasons, season_starts=season_starts,
                heatmaps=heatmaps, rating_runs=rating_runs, standings_history=standings_history,
                standings_available_at=standings_available_at, standings_run=standings_run,
                schedule_history=schedule_history, league_timezones=league_timezones, operands_only=True)
        a, scope = daily_evaluate(node.source, h2h)
        b, b_scope = daily_evaluate(node.by, h2h)
        if scope != b_scope:
            raise ValueError('Binned operands must use the same historical scope.')
        query = None
        if node.lookup is not None:
            if not prediction_safe(node.lookup):
                raise ValueError('Binned lookup requires a pre-match expression.')
            query, _ = daily_evaluate(node.lookup, h2h)
        key = scope, node.venue
        if key not in daily_histories:
            daily_histories[key] = _eligible_history_index(history, group_by=group_by,
                head_to_head=scope, venue=node.venue, cutoffs=daily_cutoffs, available_at=daily_available)
        records = [] if binned_diagnostics is not None else None
        bounds = ((raw_releases(node.source, h2h)[0], raw_releases(node.by, h2h)[0])
                  if release_names else ((), ()))
        if release_names and node.lookup is not None:
            raw_releases(node.lookup, h2h)  # Check historical lookup producers with explicit raw releases.
        frame = binned_values(history, node, a, b, query, daily_histories[key], daily_available, records, bounds)
        if records is not None:
            frame.attrs['binned_profile'] = records
        return frame, scope

    def evaluate_node(node, h2h=False, rating_policy=None):
        nonlocal counts, population, movement_evidence, standings_producer
        cache_key = (node, h2h, rating_policy)
        if cache_key in cache:
            return cache[cache_key]
        inspector = node if isinstance(node, HistoryInspector) else None
        if inspector is not None:
            node = inspector.source
            while isinstance(node, H2H):
                h2h = True
                node = node.source
        if isinstance(node, DerivedStandings):
            if h2h or rating_policy is not None:
                raise ValueError("DerivedStandings owns league-wide season scope; H2H/warm starts do not apply.")
            if standings_producer is None:
                from ..ratings.standings import build_standings
                source = history if standings_history is None else standings_history
                release = available_at if standings_history is None else standings_available_at
                standings_producer = build_standings(source, team_seasons=team_seasons,
                    normalized_ranks=standings_windows, queries=history, cutoffs=cutoffs, available_at=release, venues=standings_venues,
                    timing='kickoff_day' if league_timezones is not None else 'available_at_cutoff',
                    league_timezones=league_timezones)
            result = (standings_producer.features(history, node, cutoffs=cutoffs), h2h)
        elif isinstance(node, TeamMovement):
            if movement_evidence is None:
                movement_evidence = movement_records(history, team_seasons)
                if any(pd.notna(record.get('previous_competition_id')) for record in movement_evidence.values()):
                    stat_context()  # Validate supplied predecessor identities for flags too.
            field = 'got_promoted' if node.movement == 'promoted' else 'got_demoted'
            values = [movement_evidence[key][field] for key in zip(
                history.competition_id.tolist(), history.season_id.tolist(), history.team_id.tolist())]
            result = (pd.DataFrame({f'was_{node.movement}': pd.array(values, dtype='Float64')}, index=history.index), h2h)
            result[0].attrs['movement_evidence'] = list(movement_evidence.values())
        elif isinstance(node, RestDays):
            kicks = history.kickoff_at
            values = [np.nan if len(rows) == 0 else
                      (kicks.iloc[i] - kicks.iloc[rows[-1]]).total_seconds() / 86400
                      for i, rows in enumerate(history_rows(h2h))]
            result = (pd.DataFrame({'rest_days': values}, index=history.index), h2h)
        elif isinstance(node, SeasonCountdown):
            result = (season_countdown(history, node, schedule_history=schedule_history, team_seasons=team_seasons, cutoffs=cutoffs).to_frame('season_countdown'), h2h)
        elif isinstance(node, (CalendarFeature, SeasonProgress)):
            result = (evaluate_context_features(history, {'calendar': node}), h2h)
        elif isinstance(node, Constant):
            result = (constant_frame(node.value, history.index), h2h)
        elif isinstance(node, Real):
            result = (constant_frame(node, history.index), h2h)
        elif isinstance(node, ARITHMETIC):
            children = [evaluate(child, h2h) for child in operands(node)]
            if len({scope for _, scope in children}) != 1:
                raise ValueError("Arithmetic operands must use the same H2H scope; wrap the combined expression in H2H.")
            frames = [frame for frame, _ in children]
            result = (arithmetic_frame(node, *frames), children[0][1])
            from .spatial_lineage import compose_spatial_metadata
            compose_spatial_metadata(result[0], node, *frames)
        elif isinstance(node, WarmStart):
            if node.policy is None:
                result = evaluate(node.source, h2h)
            elif isinstance(node.policy, SeededEMA):
                result = evaluate_warm_start(node, transition_context() if node.policy.mode == 'legacy' else stat_context(), evaluate, history_rows,
                                             h2h=h2h, group_by=group_by)
            elif isinstance(node.source, (MatchResultGlicko, StatGlicko)):
                result = evaluate(node.source, h2h, node.policy)
            else:
                raise TypeError("WarmStart needs SeededEMA for rolling features or a transition adapter for a rating producer. Apply saved-rating transitions when building the run.")
        elif isinstance(node, H2H):
            result = evaluate(node.source, True)
        elif isinstance(node, SpatialPointSummary):
            selection = (node.kinds, node.min_points)
            if selection not in point_sources:
                point_sources[selection] = point_summary_source(history, heatmaps, *selection)
            result = (point_summary_values(history, point_sources[selection], node), h2h)
        elif isinstance(node, Heatmap):
            result = (heatmap_values(history, heatmaps, node), h2h)
        elif isinstance(node, (SpatialHistoricalDeviation, SpatialFixtureDistance)):
            from dataclasses import replace
            source = replace(node.source, orientation='team')
            validate_grid_sources(source)
            frame, scope = evaluate(source, h2h)
            candidates = history_rows(scope, node.venue)
            if isinstance(node, SpatialHistoricalDeviation):
                result = (deviation_values(history, frame, candidates, node), scope)
            else:
                if h2h:
                    raise ValueError('H2H cannot change fixture-distance histories; configure ordinary team histories.')
                against = None
                if node.comparison != 'style':
                    other = replace(source, side='against')
                    validate_grid_sources(other)
                    against, _ = evaluate(other, h2h)
                result = (fixture_values(history, frame, against, candidates, node, cutoffs), scope)
            ids = history[[c for c in ('source_league','source_season','event_id','team_id') if c in history]].to_dict('records')
            distance_audits[repr((node, h2h))] = {k:[{**identity, **record} for identity,record in zip(ids,records)]
                for k,records in result[0].attrs['spatial_distance_coverage'].items() if records is not None}
        elif isinstance(node, (SpatialEntropy, SpatialConcentration)):
            validate_grid_sources(node.source)
            source, scope = evaluate(node.source, h2h)
            result = (distribution_values(source, node), scope)
        elif isinstance(node, RegionMass):
            if node.region not in ('own_half', 'opponent_half'):
                validate_grid_sources(node.source)
            source, scope = evaluate(node.source, h2h)
            result = (region_values(source, node.region, node.rectangle), scope)
        elif isinstance(node, Stat):
            result = (stat_values(node, "for"), h2h)
        elif isinstance(node, MatchScore):
            columns = ["goals_for" if role == "team" else "goals_against"
                       for role in roles(node.side)]
            # build_team_history retains native current scores and creates
            # missing values when their export fields are absent.
            result = (history[columns].copy(), h2h)
        elif isinstance(node, ForAgainst):
            if isinstance(node.source, (Heatmap, SpatialPointSummary, MatchScore)):
                from dataclasses import replace
                result = evaluate(replace(node.source, side=node.side), h2h)
            elif isinstance(node.source, Stat):
                result = (stat_values(node.source, node.side), h2h)
            else:
                raise TypeError("ForAgainst takes a Stat, MatchScore, Heatmap or SpatialPointSummary reference.")
        elif isinstance(node, (BayesianRating, BayesianFixture)):
            if h2h:
                raise ValueError("H2H rating streams are not implemented; use H2H with historical statistic operators.")
            if isinstance(node, BayesianFixture) and node.name is not None:
                if ratings is None or node.name not in ratings:
                    raise KeyError(f"Supply the named BayesianRatingRun through ratings: {node.name}")
                run = ratings[node.name]
            else:
                from ..ratings import build_bayesian_ratings
                definition = ("bayesian", node.model)
                if definition not in rating_cache:
                    rating_cache[definition] = build_bayesian_ratings(
                        history, model=node.model, available_at=available_at,
                        team_seasons=team_seasons, season_starts=season_starts,
                        cutoffs=cutoffs,
                    )
                run = rating_cache[definition]
            retain_rating(run)
            if isinstance(node, BayesianFixture):
                if not callable(getattr(run, "fixture_features", None)):
                    raise TypeError("BayesianFixture requires a BayesianRatingRun with fixture predictions.")
                frame = run.fixture_features(history, cutoffs=cutoffs, fields=node.fields)
            else:
                frame = run.features(history, cutoffs=cutoffs, side=node.side, fields=node.fields)
            result = (frame, h2h)
        elif isinstance(node, (Rating, MatchResultGlicko, StatGlicko)):
            if h2h:
                raise ValueError("H2H rating streams are not implemented; use H2H with historical statistic operators.")
            if isinstance(node, Rating):
                if ratings is None or node.name not in ratings:
                    raise KeyError(f"Supply the named RatingRun through ratings: {node.name}")
                run = ratings[node.name]
            else:
                from ..ratings import build_ratings
                stat = node.source if isinstance(node, StatGlicko) else None
                if stat is not None and not isinstance(stat, Stat):
                    raise TypeError("StatGlicko takes a Stat reference.")
                higher = node.higher_is_better if isinstance(node, StatGlicko) else True
                definition = (stat, node.engine, node.scope, higher, rating_policy)
                if definition not in rating_cache:
                    rating_cache[definition] = build_ratings(
                        history, stat=stat, engine=node.engine, scope=node.scope,
                        higher_is_better=higher, available_at=available_at,
                        transition=rating_policy,
                        transition_context=transition_context() if rating_policy is not None else None,
                    )
                run = rating_cache[definition]
            retain_rating(run)
            result = (run.features(history, cutoffs=cutoffs, side=node.side, fields=node.fields), h2h)
        elif isinstance(node, IsHome):
            values = history["side"].map({"home": 1.0, "away": 0.0})
            result = (values.to_frame("is_home"), h2h)
        elif isinstance(node, NormalizedStanding):
            if counts is None:
                counts = league_season_team_counts(history)
            keys = ["competition_id", "season_id"]
            joined = history[keys].merge(
                counts.rename("team_count").reset_index(), on=keys,
                how="left", sort=False, validate="many_to_one",
            )
            size = joined["team_count"].to_numpy(dtype=float, na_value=np.nan)
            output = {}
            for role in roles(node.side):
                column = f"{role}_position"
                position = (history[column].to_numpy(dtype=float, na_value=np.nan)
                            if column in history else np.full(len(history), np.nan))
                values = np.full(len(history), float(node.missing_value))
                valid = np.isfinite(position) & np.isfinite(size) & (size > 1)
                valid &= (position >= 1) & (position <= size)
                values[valid] = 1 - (position[valid] - 1) / (size[valid] - 1)
                output[f"{role}_standing"] = values
            result = (pd.DataFrame(output, index=history.index), h2h)
        elif isinstance(node, BinnedAggregate):
            result = profile(node, h2h)
        elif isinstance(node, RollingWeightedMean):
            if isinstance(node.source, (League, LeaveOneOut)) or isinstance(node.weights, (League, LeaveOneOut)):
                raise ValueError('RollingWeightedMean needs paired team observations, not a league population.')
            source, source_scope = evaluate(node.source, h2h)
            weights, weight_scope = evaluate(node.weights, h2h)
            if source_scope != weight_scope:
                raise ValueError('RollingWeightedMean inputs must use the same H2H scope; wrap the whole expression in H2H.')
            candidates = history_rows(source_scope, node.venue)
            inspection = Inspection(inspector, history, candidates, ('value',)) if inspector is not None else None
            bound = ((raw_releases(node.source, h2h)[0], raw_releases(node.weights, h2h)[0])
                     if inspection is not None and release_names else ((), ()))
            result = (weighted_values(history, source, weights, candidates, node, cutoffs=cutoffs,
                                      available_at=available_at, group_by=group_by, scope=source_scope,
                                      inspection=inspection, raw_release_bounds=bound), source_scope)
        elif isinstance(node, (Lag, RollingMean, RollingStd, RollingSkewness, RollingZScore, EMA)):
            if node.venue not in ('all', 'same', 'home', 'away'):
                raise ValueError('Historical venue must be all, same, home or away.')
            if isinstance(node.source, (League, LeaveOneOut)):
                if node.venue != 'all':
                    raise ValueError('Venue selection is a team-history option, not a league-population option.')
                if h2h:
                    raise ValueError("H2H cannot change a league population.")
                if population is None:
                    population = LeaguePopulation(history, cutoffs=cutoffs, available_at=available_at)
                if isinstance(node, RollingZScore) and node.reference is not None:
                    known_reference(node.reference)
                result = (reduce_league(node, population, evaluate), False)
                cache[cache_key] = result
                return result
            source, scope = evaluate(node.source, h2h)
            candidates = history_rows(scope, node.venue)
            inspection = Inspection(inspector, history, candidates, source.columns) if inspector is not None else None
            operator_window = None if isinstance(node, EMA) else node.periods if isinstance(node, Lag) else node.window
            bound = (raw_releases(node.source, h2h) if inspection is not None and release_names
                     else [()] * source.shape[1])
            if isinstance(node, Lag):
                positive(node.periods, "periods")
            else:
                positive(node.min_periods, "min_periods")
                if isinstance(node, EMA):
                    if not np.isfinite(node.span) or node.span < 1:
                        raise ValueError("EMA span must be finite and at least 1.")
                else:
                    positive(node.window, "window")
                    if node.min_periods > node.window:
                        raise ValueError("min_periods cannot exceed window.")
                if isinstance(node, (RollingStd, RollingZScore)):
                    if isinstance(node.ddof, bool) or not isinstance(node.ddof, Integral) or node.ddof < 0:
                        raise ValueError("ddof must be a nonnegative integer.")
            values = source.to_numpy(dtype=float, na_value=np.nan, copy=True)
            values[~np.isfinite(values)] = np.nan
            output = np.full(values.shape, np.nan)
            reference = None
            if isinstance(node, RollingZScore) and node.reference is not None:
                known_reference(node.reference)
                if inspection is not None and release_names:
                    raw_releases(node.reference, h2h)
                reference, _ = evaluate(node.reference, h2h)
                if reference.shape[1] != source.shape[1]:
                    raise ValueError("Z-score reference must match the source column count.")
                reference = reference.to_numpy(dtype=float, na_value=np.nan)
            ema_states, inspected_ema_states = {}, {}
            for row in range(len(candidates)):
                positions = candidates.window(row, None if inspection is not None else operator_window)
                if inspection is None:
                    if isinstance(node, Lag):
                        if len(positions) >= node.periods:
                            output[row] = values[positions[-node.periods]]
                        continue
                    if not len(positions):
                        continue
                if (inspection is None and isinstance(node, EMA) and len(candidates.groups[candidates.row_group[row]][0]) > 64
                        and np.result_type(np.asarray(2 / (node.span + 1)).dtype, np.float64) == np.dtype('float64')):
                    group = candidates.row_group[row]
                    previous, means, counts = ema_states.get(group, (np.empty(0, dtype=int),
                        np.full(values.shape[1], np.nan), np.zeros(values.shape[1], dtype=int)))
                    # Irregular release or query order: recompute this history.
                    if len(previous) > len(positions) or not np.array_equal(previous, positions[:len(previous)]):
                        previous = np.empty(0, dtype=int)
                        means = np.full(values.shape[1], np.nan)
                        counts = np.zeros(values.shape[1], dtype=int)
                    sample = values[positions[len(previous):]]
                    alpha = 2 / (node.span + 1)
                    for col in range(values.shape[1]):
                        observed = sample[:, col]
                        observed = observed[np.isfinite(observed)]
                        for value in observed:
                            means[col] = value if counts[col] == 0 else alpha * value + (1 - alpha) * means[col]
                            counts[col] += 1
                        if counts[col] >= node.min_periods:
                            output[row, col] = means[col]
                    ema_states[group] = (positions, means, counts)
                    continue
                sample = values[positions]
                for col in range(values.shape[1]):
                    series = sample[:, col]
                    if inspection is not None:
                        usable = inspection.usable(row, positions, series, bound[col])
                        selected = inspection.select(row, positions, usable, source.columns[col], operator_window)
                        selected_usable = usable[-len(selected):] if len(selected) else usable[:0]
                        if isinstance(node, Lag):
                            if len(selected) >= node.periods and selected_usable[-node.periods]:
                                output[row, col] = values[selected[-node.periods], col]
                            continue
                        if (isinstance(node, EMA)
                                and len(candidates.groups[candidates.row_group[row]][0]) > 64
                                and np.result_type(np.asarray(2 / (node.span + 1)).dtype, np.float64) == np.dtype('float64')):
                            # A late release can activate an existing slot
                            # without changing the selected fixture prefix.
                            selected = selected[selected_usable]
                            key = (candidates.row_group[row], col)
                            previous, mean, count = inspected_ema_states.get(key, (np.empty(0, dtype=int), np.nan, 0))
                            if len(previous) > len(selected) or not np.array_equal(previous, selected[:len(previous)]):
                                previous, mean, count = np.empty(0, dtype=int), np.nan, 0
                            alpha = 2 / (node.span + 1)
                            for value in values[selected[len(previous):], col]:
                                if np.isfinite(value):
                                    mean = value if count == 0 else alpha * value + (1 - alpha) * mean
                                    count += 1
                            if count >= node.min_periods:
                                output[row, col] = mean
                            inspected_ema_states[key] = (selected, mean, count)
                            continue
                        series = np.where(selected_usable, values[selected, col], np.nan)
                    observed = series[np.isfinite(series)]
                    if len(observed) < node.min_periods:
                        continue
                    if isinstance(node, EMA):
                        alpha = 2 / (node.span + 1)
                        mean = observed[0]
                        for value in observed[1:]:
                            mean = alpha * value + (1 - alpha) * mean
                        output[row, col] = mean
                    elif isinstance(node, RollingMean):
                        output[row, col] = observed.mean()
                    elif isinstance(node, RollingSkewness):
                        from .moments import sample_skewness
                        output[row, col] = sample_skewness(observed)
                    elif len(observed) > node.ddof:
                        std = observed.std(ddof=node.ddof)
                        if isinstance(node, RollingStd):
                            output[row, col] = std
                        else:
                            value = series[-1] if reference is None else reference[row, col]
                            if std > 0 and np.isfinite(value):
                                output[row, col] = (value - observed.mean()) / std
            result = (pd.DataFrame(output, index=history.index, columns=source.columns), scope)
            if source.attrs.get('point_map_coverage') is not None:
                from copy import deepcopy
                from .spatial_lineage import lineage_id, distinct_records
                result[0].attrs['point_map_coverage'] = deepcopy(source.attrs['point_map_coverage'])
                audit = []
                source_ids = sorted({r['source_id'] for r in source.attrs['point_map_coverage']})
                history_id = lineage_id(dict(expression=repr(inspector or node), h2h=bool(scope), source_ids=source_ids))
                ids = [c for c in ('source_league','source_season','event_id','team_id') if c in history]
                identities = history[ids].to_dict('records')
                for row, positions in enumerate(candidates):
                    if isinstance(node, Lag):
                        selected = [positions[-node.periods]] if len(positions) >= node.periods else []
                    else:
                        selected = positions if isinstance(node, EMA) else positions[-node.window:]
                    for col, column in enumerate(source.columns):
                        if inspection is None:
                            usable_count = int(np.isfinite(values[selected, col]).sum())
                        else:
                            usable = inspection.usable(row, positions, values[positions, col], bound[col])
                            active = inspection.select(row, positions, usable, column, operator_window, record=False)
                            if isinstance(node, Lag):
                                selected = [active[-node.periods]] if len(active) >= node.periods else []
                                usable_count = int(usable[-node.periods]) if selected else 0
                            else:
                                selected = active
                                usable_count = int(usable[-len(selected):].sum()) if len(selected) else 0
                        child_spec = next((s for s in source.attrs.get('spatial_features', {}).values()
                                           if column in s['columns']), {})
                        record = {**identities[row], 'column':column, 'history_id':history_id,
                                      'expression':repr(inspector or node),
                                      'source_ids':[child_spec['source_id']] if 'source_id' in child_spec else source_ids,
                                      'eligible_matches':len(positions), 'window_matches':len(selected),
                                      'usable_values':usable_count}
                        # Legacy raw-summary diagnostic: valid maps may still have
                        # undefined geometry (e.g. a zero-spread correlation).
                        if isinstance(node.source, SpatialPointSummary):
                            record['usable_maps'] = record['usable_values']
                        audit.append(record)
                result[0].attrs['point_history_coverage'] = distinct_records(
                    source.attrs.get('point_history_coverage', []), audit)
            if source.attrs.get('spatial_features'):
                from copy import deepcopy
                specs = deepcopy(source.attrs['spatial_features'])
                for spec in specs.values():
                    spec['calculation'] = dict(operator=type(node).__name__, window=getattr(node, 'window', None),
                        periods=getattr(node, 'periods', None), span=getattr(node, 'span', None),
                        min_periods=getattr(node, 'min_periods', None), venue=node.venue,
                        ddof=getattr(node, 'ddof', None), h2h=bool(scope), expression=repr(inspector or node),
                        source=spec.get('calculation', {}))
                    spec['operators'].append(dict(operator=type(node).__name__, venue=node.venue,
                                                  window=getattr(node, 'window', None),
                                                  periods=getattr(node, 'periods', None), span=getattr(node, 'span', None),
                                                  min_periods=getattr(node, 'min_periods', None)))
                result[0].attrs['spatial_features'] = specs
            if inspection is not None:
                inspection.attach(result[0])
        else:
            raise TypeError(f"Unsupported feature expression: {type(node).__name__}")
        cache[cache_key] = result
        return result

    def prediction_safe(node):
        if isinstance(node, (H2H, WarmStart, RegionMass, SpatialEntropy, SpatialConcentration)):
            return prediction_safe(node.source)
        if isinstance(node, ARITHMETIC):
            return all(prediction_safe(child) for child in operands(node))
        return not isinstance(node, (Stat, MatchScore, Heatmap, SpatialPointSummary, SpatialHistoricalDeviation, ForAgainst, League, LeaveOneOut))

    def output_scope(node):
        # This is expression semantics, never inferred from equal values.
        # Temporal operators use each team's history and therefore stay team
        # scoped even when their child describes a fixture.
        if isinstance(node, (BayesianFixture, SpatialFixtureDistance, SeasonCountdown)):
            return "fixture"
        if isinstance(node, (Constant, Real)):
            return "constant"
        if isinstance(node, WarmStart) and node.policy is None:
            return output_scope(node.source)
        if isinstance(node, ARITHMETIC):
            scopes = {output_scope(child) for child in operands(node)}
            if "fixture" in scopes and scopes <= {"fixture", "constant"}:
                return "fixture"
            if scopes == {"constant"}:
                return "constant"
        return "team"

    if operands_only:
        name = 'binned operand'
        def aligned_operand(node, h2h):
            result = evaluate(node, h2h)
            if rating_runs is not None:
                rating_runs.update(retained_ratings)
            return result
        return aligned_operand

    outputs, spatial_metadata, warm_audits, feature_scopes = [], {}, {}, {}
    point_audits, weighted_audits, standings_audits, inspection_audits = {}, {}, {}, {}
    for name, node in features.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Feature names must be nonempty strings.")
        if not prediction_safe(node):
            raise ValueError("Observed Stat values need Lag, a rolling operator or EMA before prediction; the same applies to MatchScore, Heatmap and SpatialPointSummary sources.")
        frame, _ = evaluate(node)
        if binned_diagnostics is not None and "binned_profile" in frame.attrs:
            binned_diagnostics[name] = frame.attrs["binned_profile"]
        # Retain paired diagnostics through arbitrary enclosing arithmetic and
        # historical wrappers, including reused cached descendants, once only.
        from .spatial_lineage import distinct_records
        weighted_descendants = {}
        def visit_weighted(key):
            if key in weighted_descendants:
                return
            weighted_descendants[key] = None
            for child in dependencies.get(key, {}):
                visit_weighted(child)
        visit_weighted((node, False, None))
        entries = distinct_records(*(cache[key][0].attrs.get('weighted_history_audit', [])
                                     for key in weighted_descendants))
        if entries:
            weighted_audits[name] = entries
        inspections = {}
        for key in weighted_descendants:
            evidence = cache[key][0].attrs.get('history_inspection')
            if evidence is not None:
                inspections[id(evidence)] = evidence
        if inspections:
            inspection_audits[name] = list(inspections.values())
        features_with_evidence = [cache[key][0] for key in weighted_descendants
                                  if 'history_inspection_predictors' in cache[key][0].attrs]
        if any(child is not frame for child in features_with_evidence):
            raise ValueError("HistoryInspector predictor evidence requires a named feature root (optionally wrapped in H2H). "
                             "Use evidence='diagnostics' for an inspector nested inside another reducer.")
        predictors = frame.attrs.get('history_inspection_predictors', {})
        derived_audits = [cache[key][0].attrs['standings_audit'] for key in weighted_descendants
                          if 'standings_audit' in cache[key][0].attrs]
        if derived_audits:
            standings_audits[name] = derived_audits
        if frame.attrs.get('warm_start_audit') is not None:
            warm_audits[name] = frame.attrs['warm_start_audit']
        else:
            # Arithmetic does not carry DataFrame attrs. Keep provenance for
            # warmed descendants, including descendants already in the cache.
            from dataclasses import fields, is_dataclass
            descendants = set()
            def visit(value):
                if not is_dataclass(value) or value in descendants:
                    return
                descendants.add(value)
                for field in fields(value):
                    visit(getattr(value, field.name))
            visit(node)
            child_audits = [audit for (child, _, _), (value, _) in cache.items()
                            if child in descendants for audit in value.attrs.get('warm_start_audit', [])]
            if child_audits:
                warm_audits[name] = child_audits
        names = [name] if frame.shape[1] == 1 and not isinstance(node, DerivedStandings) else [f"{name}::{col}" for col in frame.columns]
        scope = "fixture" if output_scope(node) == "fixture" else "team"
        feature_scopes.update(dict.fromkeys(names, scope))
        if 'point_map_coverage' in frame.attrs:
            usable_output = np.isfinite(frame.to_numpy(dtype=float, na_value=np.nan))
            point_audits[name] = dict(maps=frame.attrs['point_map_coverage'],
                                     history=frame.attrs.get('point_history_coverage', []),
                                     outputs=[{**identity, 'column':names[col],
                                               'usable_output':bool(usable_output[row, col])}
                                              for row, identity in enumerate(history[
                                                  [c for c in ('source_league','source_season','event_id','team_id') if c in history]
                                              ].to_dict('records')) for col in range(len(names))])
        frame, metadata = finalize_spatial(frame, history, names, name)
        for spec in metadata.values():
            # A temporal wrapper uses team history even if its child was a
            # fixture scalar. The root's explicit scope is authoritative.
            if scope == 'fixture':
                spec['scope'] = 'fixture'
            else:
                spec.pop('scope', None)
        spatial_metadata.update(metadata)
        outputs.append(frame)
        if predictors:
            evidence_frame = pd.DataFrame({f'{name}::inspection::{key}': values
                                           for key, values in predictors.items()}, index=history.index)
            feature_scopes.update(dict.fromkeys(evidence_frame.columns, "team"))
            outputs.append(evidence_frame)
    result = pd.concat(outputs, axis=1)
    if not result.columns.is_unique:
        raise ValueError("Feature names produce duplicate output columns.")
    result.attrs = {
        "features": {name: repr(node) for name, node in features.items()},
        "feature_scopes": feature_scopes,
        "group_by": group_by,
        "availability": "earlier_finished_kickoff_proxy" if available_at is None else "explicit",
        "spatial_features": spatial_metadata,
        "warm_start_audit": warm_audits,
        "movement_evidence": [] if movement_evidence is None else list(movement_evidence.values()),
    }
    if history.attrs.get('data_selection'):
        from copy import deepcopy
        result.attrs['data_selection'] = deepcopy(history.attrs['data_selection'])
    if standings_audits:
        result.attrs['derived_standings'] = standings_audits
    if distance_audits:
        result.attrs['spatial_distance_audit'] = distance_audits
    if weighted_audits:
        result.attrs['weighted_history_audit'] = weighted_audits
    if inspection_audits:
        result.attrs['history_inspection'] = inspection_audits
    if point_sources or validated_grids:
        from .history import aligned_times
        from hashlib import sha256
        ids = [c for c in ('source_league','source_season','event_id','team_id') if c in history]
        times = history[ids].copy()
        times['cutoff'] = aligned_times(history, cutoffs, default='kickoff_at')
        times['available_at'] = availability_times(history, available_at)
        timing = dict(group_by=group_by,
            timing_sha256=sha256(pd.util.hash_pandas_object(times, index=False).to_numpy().tobytes()).hexdigest(),
            timing=times.assign(cutoff=times.cutoff.map(str), available_at=times.available_at.map(str)).to_dict('records'),
            availability_policy=result.attrs['availability'])
        if point_sources:
            result.attrs['spatial_point_audit'] = {**timing, 'features':point_audits, 'sources':[
                {**{k:v for k,v in source.items() if k != 'groups'}, 'maps':list(source['groups'].values())}
                for source in point_sources.values()]}
        if validated_grids:
            result.attrs['spatial_distribution_audit'] = {**timing, 'sources':list(validated_grids.values())}
    if stat_transitions is not None or movement_evidence is not None:
        import hashlib
        digest = hashlib.sha256(pd.util.hash_pandas_object(history, index=True).to_numpy().tobytes())
        digest.update(repr(movement_evidence).encode())
        for (source_node, source_scope, _), (source_frame, _) in cache.items():
            if 'warm_start_source_hash' in source_frame.attrs:
                digest.update(repr((source_node, source_scope, source_frame.attrs['warm_start_source_hash'])).encode())
        if stat_transitions is not None:
            digest.update(repr(stat_transitions.records).encode())
            for times in (stat_transitions.population.cutoff, stat_transitions.population.available):
                digest.update(pd.util.hash_pandas_object(times, index=True).to_numpy().tobytes())
        result.attrs['warm_start_input_hash'] = digest.hexdigest()
    if keyed or "fixture" in feature_scopes.values():
        keys = [name for name in ("source_league", "source_season", "competition_id", "season_id", "event_id") if name in history]
        keys += ["team_id", "side"]
        if "event_id" not in keys:
            raise KeyError("Keyed features require event_id.")
        if history[keys].isna().any().any() or history.duplicated([name for name in keys if name != "side"]).any():
            raise ValueError("Keyed features need unique, nonmissing match/team identifiers.")
        if not history["side"].isin(["home", "away"]).all():
            raise ValueError("Keyed feature sides must be home or away.")
        if "fixture" in feature_scopes.values():
            from .history import aligned_times
            times = aligned_times(history, cutoffs, default="kickoff_at")
            records = history[keys].to_dict("records")
            for record, time in zip(records, times):
                record["cutoff"] = None if pd.isna(time) else time.isoformat()
            result.attrs["prediction_cutoffs"] = {
                "identity_columns": tuple(keys), "records": records,
            }
        if keyed:
            result.index = pd.MultiIndex.from_frame(history[keys])
            result.attrs["identity_columns"] = tuple(keys)
    if rating_runs is not None:
        rating_runs.update(retained_ratings)
    return result
