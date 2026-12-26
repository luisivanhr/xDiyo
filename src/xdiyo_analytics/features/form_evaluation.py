"""Adapt shared football operations to ordinary xDiyo feature expressions."""

from functools import cached_property

import numpy as np
import pandas as pd

from ..data.availability import daily_admission
from ..data.regulation import regulation_minutes, regulation_scores
from . import form as op
from .appearances import appearance_windows, game_state_summary
from .changes import lagged_cusum
from .history import aligned_times, availability_times
from .movement import movement_records
from .seasonal_counts import seasonal_count_contrasts
from .table_pressure import projected_table_features
from .transitions import _season_start_year

DAY = 86_400_000_000_000
MISSING = np.iinfo(np.int64).min


def _ns(series):
    return series.astype("datetime64[ns, UTC]").astype("int64").to_numpy()


def _pairs(history):
    """Match by partition and fixture ID. Restore original row order at the end."""
    keys = [
        k
        for k in ("source_league", "source_season", "competition_id", "season_id", "event_id")
        if k in history
    ]
    if "event_id" not in keys or history[keys].isna().any().any():
        raise ValueError("Team history needs complete fixture keys")
    frame = history[keys + ["side"]].copy()
    frame["position"] = np.arange(len(history))
    paired = frame.pivot(index=keys, columns="side", values="position")
    if set(paired) != {"home", "away"} or paired.isna().any().any():
        raise ValueError("Expected one home and one away row per fixture")
    return paired[["home", "away"]].to_numpy(dtype=int)


class FormEvaluator:
    """Cache only within one evaluate_features call, across sibling expressions."""

    def __init__(self, history, cutoffs, available_at, group_by, team_seasons, data):
        self.h = history
        self.team_seasons = team_seasons
        self.data = data
        self.group_by = group_by
        self.issue = aligned_times(history, cutoffs, default="kickoff_at")
        self.release = availability_times(history, available_at)
        self.kickoff = aligned_times(history, None, default="kickoff_at")
        if self.issue.isna().any() or self.kickoff.isna().any() or (self.issue > self.kickoff).any():
            raise ValueError("Team form requires defined cutoffs no later than kickoff")
        self.cache = {}

    @cached_property
    def pair(self):
        rows = _pairs(self.h)
        kick = _ns(self.kickoff)[rows]
        query = _ns(self.issue)[rows]
        if (kick[:, 0] != kick[:, 1]).any() or (query[:, 0] != query[:, 1]).any():
            raise ValueError("Paired team features require matching kickoff and issue times")
        # Identity order breaks simultaneous kickoff ties.
        return rows[np.argsort(kick[:, 0], kind="stable")]

    @cached_property
    def home(self):
        return self.h.iloc[self.pair[:, 0]].reset_index(drop=True)

    @cached_property
    def played(self):
        finished = self.h.status.eq("finished").fillna(False).to_numpy(bool)
        if "is_awarded" in self.h:
            finished &= ~self.h.is_awarded.fillna(False).to_numpy(bool)
        return finished[self.pair].all(axis=1)

    def unpair(self, values):
        out = np.empty(len(self.h), dtype=float)
        out[self.pair] = values
        return out

    @cached_property
    def matches(self):
        if self.data is None:
            raise ValueError("Regulation features require native matches. Pass form_data=SeasonData.")
        frame = self.data.matches
        keys = [
            k
            for k in ("source_league", "source_season", "competition_id", "season_id", "event_id")
            if k in frame and k in self.home
        ]
        matches = self.home[keys].merge(frame, how="left", on=keys, sort=False, validate="one_to_one")
        if not (
            matches["home_id"].eq(self.home.team_id).all()
            and matches["away_id"].eq(self.h.team_id.iloc[self.pair[:, 1]].reset_index(drop=True)).all()
        ):
            raise ValueError("Team-form match sides disagree with the history")
        return matches

    @cached_property
    def goals(self):
        matches = self.matches.copy(deep=False)
        if "status_code" not in matches:
            matches = matches.assign(status_code=100)
        mask = self.played & matches.status_code.fillna(100).isin([100, 120]).to_numpy(bool)
        full = matches.loc[mask].copy()
        full["status_code"] = full.status_code.fillna(100)
        for side in ("home", "away"):
            for suffix in ("overtime", "extra1", "extra2", "penalties", "period1", "period2"):
                name = f"{side}_score_{suffix}"
                if name not in full:
                    full[name] = np.nan
        goals = np.full((len(matches), 2), np.nan)
        goals[mask] = regulation_scores(full)
        return goals

    def stat(self, key, *, optional=False):
        """Read fixed game-state channels before user selection, as in native team histories."""
        if self.data is None or "statistics" not in self.data.tables:
            raise ValueError("Game state requires the native statistics table")
        stats = self.data.tables["statistics"]
        keep = stats.period.eq("ALL") & stats.key.eq(key) & stats.value.notna()
        if "source_key" in stats:
            keep &= stats.source_key.str.startswith("sofascore|", na=False)
        result = np.full(self.pair.shape, np.nan)
        if not keep.any():
            if not optional:
                raise ValueError(f"No native full-match {key} observations")
            return result
        # The same full-time statistic can be repeated in several display groups.
        if not self.matches.event_id.is_unique:
            raise ValueError("Game state needs unique fixture IDs")
        frame = stats.loc[keep & stats.event_id.isin(self.matches.event_id)]
        rows = pd.Index(self.matches.event_id).get_indexer(frame.event_id)
        sides = pd.Index(["home", "away"]).get_indexer(frame.side)
        clubs = self.matches[["home_id", "away_id"]].to_numpy()
        if (sides < 0).any() or not np.array_equal(clubs[rows, sides], frame.team_id.to_numpy()):
            raise ValueError(f"Mismatched team for {key}")
        values = frame.value.to_numpy(float)
        result[rows, sides] = values
        if not np.array_equal(result[rows, sides], values):
            raise ValueError(f"Conflicting full-time aliases of {key}")
        return result

    @cached_property
    def minutes(self):
        if self.data is None or "incidents" not in self.data.tables:
            raise ValueError("Regulation minutes require the native incidents table")
        fields = [
            "event_id",
            "source_key",
            "source_order",
            "incident_type",
            "incident_class",
            "source_item_json",
        ]
        raw = self.data.tables["incidents"]
        raw = raw.loc[raw.incident_type.isin(["goal", "period", "substitution", "card"]), fields]
        if not self.matches.event_id.is_unique:
            raise ValueError("Incident histories need unique fixture IDs across the selected publications")
        keep = self.played & np.isfinite(self.goals).all(1)
        result = np.full((len(keep), 2, 2), -1, np.int8)
        matches = self.matches.loc[keep]
        if "status_code" not in matches:
            matches = matches.assign(status_code=100)
        result[keep] = regulation_minutes(
            raw.loc[raw.event_id.isin(matches.event_id)],
            matches,
            self.goals[keep],
            self.stat("redCards", optional=True)[keep],
        )
        return result

    def observed(self, node):
        if isinstance(node, op.RegulationExposure):
            values = self.minutes[:, int(node.field == "player_down")].astype(float)
            values[values < 0] = np.nan
        elif isinstance(node, op.ScorePoints):
            from ..ratings import score_points

            values = np.where(
                np.isfinite(self.goals), score_points(self.goals, self.goals[:, ::-1]), np.nan
            )
        else:
            values = self.goals
        return self.unpair(values if node.side == "for" else values[:, ::-1])

    def source(self, node, evaluate, h2h):
        frame, scope = evaluate(node.source, h2h)
        if scope != h2h or len(frame.columns) != 1:
            raise ValueError("Choose one team observation, with one period and one side")
        return frame.iloc[:, 0].to_numpy(dtype=float, na_value=np.nan)

    def windows(self, width, venue="all", h2h=False):
        key = (width, venue, h2h)
        if key not in self.cache:
            self.cache[key] = appearance_windows(
                self.h,
                width,
                group_by=self.group_by,
                cutoffs=self.issue,
                available_at=self.release,
                result_delay_minutes=0,
                venue=venue,
                head_to_head=h2h,
            )
        return self.cache[key]

    def game_state(self, node):
        key = ("state", node.window, node.minimum)
        if key not in self.cache:
            # Select positions on the original row index before interleaving home and away.
            ix = self.pair.ravel()
            h = self.h.iloc[ix]
            windows = appearance_windows(
                h,
                node.window,
                group_by=self.group_by,
                cutoffs=self.issue.iloc[ix],
                available_at=self.release.iloc[ix],
            )
            self.cache[key] = game_state_summary(
                windows, self.goals, self.stat("totalShotsOnGoal"), self.minutes, node.minimum
            )
        fields, supported = self.cache[key]
        if node.field == "supported":
            return self.unpair(supported[:, None])
        column = op.GAME_FIELDS.index(node.field) * 2 + int(node.side == "against")
        return self.unpair(np.where(supported[:, None], fields[:, :, column], np.nan))

    @cached_property
    def calendar(self):
        home = self.home
        if not {"competition_id", "season_id"}.issubset(home):
            raise ValueError("Team form requires league and season identities")
        kick = _ns(self.kickoff)[self.pair[:, 0]]
        key = home.competition_id.astype(str)
        if "annual_league" in home:
            key = home.annual_league.astype("string").fillna(key)
        league = pd.factorize(key, sort=True)[0] + 1
        year = np.empty(len(home), np.int64)
        season_keys = {}
        for (cid, sid), positions in home.groupby(
            ["competition_id", "season_id"], sort=False
        ).indices.items():
            block = home.iloc[positions]
            starts = block.get("annual_season", pd.Series(dtype=str)).dropna().astype(str).str[:4].unique()
            annual = (
                int(starts[0]) if len(starts) == 1 and starts[0].isdigit() else _season_start_year(block)
            )
            if annual is None:
                annual = int(pd.Timestamp(kick[positions[0]], unit="ns", tz="UTC").year)
            year[positions] = annual
            season_keys[cid, sid] = int(league[positions[0]]), annual
        team_ids, ids = pd.factorize(self.h.team_id, sort=True)
        if (team_ids < 0).any():
            raise ValueError("Team form needs identified teams")
        return kick, team_ids[self.pair], league, year, ids, season_keys

    @cached_property
    def roster(self):
        if self.team_seasons is None:
            raise ValueError("Select the team_seasons table for movement-aware features")
        kick, teams, league, year, ids, seasons = self.calendar
        starts = {}
        for l, y, t in zip(league, year, kick, strict=True):
            starts.setdefault((l, y), int(t // DAY * DAY))
        codes = {"retained": 0, "promoted": 1, "relegated": 2, "other_entry": 3, "unknown": 3}
        team_index = {v: i for i, v in enumerate(ids)}
        rows = {}
        for (c, s, t), record in movement_records(self.h, self.team_seasons).items():
            if (c, s) not in seasons:
                continue
            l, y = seasons[c, s]
            club = team_index.setdefault(t, len(team_index))
            role = codes[record["movement"]]
            key = (club, l, y)
            if key in rows and rows[key] != role:
                raise ValueError("Conflicting movement within one annual season")
            rows[key] = role
        records = sorted((starts[l, y], club, l, r, y) for (club, l, y), r in rows.items())
        members = np.asarray(records, dtype=np.int64)
        if not records:
            raise ValueError("No team roster matches the selected fixtures")
        return members[:, :4], members[:, 4]

    def daily(self, node, channel):
        """Fast chronological replay, with isolated prefixes for exceptional query dates."""
        kick, teams, league, year, _, _ = self.calendar
        issue = np.minimum(kick // DAY * DAY, _ns(self.issue)[self.pair[:, 0]])
        release = _ns(self.release)[self.pair]
        known = (release != MISSING).all(1)
        released = release.max(axis=1)
        played = self.played & known
        if isinstance(node, (op.ProjectedTable, op.DailyBayesianMeans, op.OpponentWalk)):
            played &= np.isfinite(self.goals).all(axis=1)
        regular = np.flatnonzero(played)
        normal = played & (issue == kick // DAY * DAY)
        out = np.full((len(kick), 2), np.nan)
        if normal.any():
            out[normal] = self.compute(node, channel, regular)[normal[regular]]
        # A scheduled match is queried, never recorded as a historical 0-0.
        exceptions = np.flatnonzero(~normal)
        if exceptions.size:
            keys = pd.DataFrame({"day": kick[exceptions] // DAY, "at": issue[exceptions]})
            for (day, at), loc in keys.groupby(["day", "at"]).indices.items():
                targets = exceptions[loc]
                prior = regular[(kick[regular] < at) & (released[regular] <= at)]
                rows = np.r_[prior, targets]
                out[targets] = self.compute(node, channel, rows)[len(prior) :]
        return self.unpair(out)

    def compute(self, node, channel, rows):
        from ..graphs import decayed_team_history, opponent_walk, team_spells
        from ..ratings import BayesianParameters, daily_bayesian_means

        kick, teams, league, year, _, _ = self.calendar
        kick, teams, league, year = (a[rows] for a in (kick, teams, league, year))
        # evaluate_features has applied the configured minimum. Unplayed or
        # unknown rows are query-only targets of an isolated prefix.
        clock = dict(available_at=_ns(self.release)[self.pair[rows]].max(axis=1), result_delay_minutes=0)
        if channel is not None:
            values = channel[self.pair[rows]]
        if isinstance(node, op.SeasonalCountContrast):
            if np.any(np.isfinite(values) & ((values < 0) | (values != np.floor(values)))):
                raise ValueError("Seasonal counts require nonnegative integer observations")
            counts = np.where(np.isfinite(values).all(1)[:, None], values, -1).astype(np.int64)
            rounds = pd.to_numeric(
                self.home.get("round", pd.Series(-1, index=self.home.index)), errors="coerce"
            )
            phase_keys = [
                k
                for k in ("annual_phase", "season_phase", "season_half", "tournament_id")
                if k in self.home
            ]
            phases = (
                pd.factorize(pd.MultiIndex.from_frame(self.home[phase_keys]))[0]
                if phase_keys
                else np.zeros(len(self.home), int)
            )
            diff, _, _ = seasonal_count_contrasts(
                rows,
                kick,
                teams,
                league,
                year,
                phases[rows],
                rounds.fillna(-1).to_numpy(np.int64)[rows],
                counts,
                window=node.window,
                policy=node.policy,
                **clock,
            )
            return np.repeat(diff[:, [int(node.side == "against")]], 2, axis=1)

        membership, member_year = self.roster
        if isinstance(node, (op.ProjectedTable, op.DailyBayesianMeans, op.OpponentWalk)):
            goals = np.nan_to_num(self.goals[rows], nan=0.0)
        if isinstance(node, op.ProjectedTable):
            output = np.empty((len(rows), 2))
            for l, y in np.unique(np.c_[league, year], axis=0):
                members = np.sort(membership[(membership[:, 2] == l) & (member_year == y), 1])
                use = (league == l) & (year == y)
                if not np.isin(teams[use], members).all():
                    raise ValueError("Unknown team in the selected table")
                table = projected_table_features(
                    np.searchsorted(members, teams[use]),
                    goals[use],
                    kick[use] // DAY,
                    admission_days=daily_admission(kick, **clock)[use] // DAY,
                    team_count=len(members),
                    scheduled=(len(members) - 1) * node.meetings,
                )
                output[use] = table[:, :, op.PRESSURE.index(node.field)]
            return output
        if isinstance(node, op.DailyBayesianMeans):
            result = daily_bayesian_means(
                kick=kick,
                league=league,
                year=year,
                teams=teams,
                goals=goals,
                membership=membership,
                member_year=member_year,
                parameters=node.parameters or BayesianParameters(),
                **clock,
            )
            return result[:, :, int(node.field == "defence")]
        if isinstance(node, op.OpponentWalk):
            result = opponent_walk(
                rows,
                kick,
                teams,
                league,
                np.column_stack((goals, values)),
                membership,
                **clock,
                half_life=node.half_life,
                prior_mass=node.prior_mass,
            )
            return result[:, :, 1]
        calendar = team_spells(kick, teams, membership, **clock)
        if isinstance(node, op.TeamSpells):
            if node.field == "boundaries":
                return calendar["query"][:, 1].reshape(-1, 2)
            last = calendar["last"]
            if node.field == "rest_days":
                prior = kick[np.maximum(last, 0) // 2]
                return np.where(last >= 0, (np.repeat(kick, 2) - prior) / DAY, np.nan).reshape(-1, 2)
            counts = np.zeros(len(last))
            for block in calendar["blocks"]:
                counts[block] = np.arange(len(block))
            return np.where(last >= 0, counts[last] + 1, 0).reshape(-1, 2)
        obs = values.ravel()
        valid = np.isfinite(obs)
        z, m = decayed_team_history(
            calendar,
            np.column_stack((np.where(valid, obs, 0.0), valid)),
            half_lives=(node.half_life,),
            prior_mass=node.prior_mass,
        )
        # Support counts observed weight only. Missing cells have no value weight.
        mass = m[:, :, 0]
        support = z[:, :, 1, 0] * (node.prior_mass + mass)
        if node.output == "support":
            return support
        return z[:, :, 0, 0] * (node.prior_mass + mass) / (node.prior_mass + support)

    def cusum(self, node, channel):
        # Timestamp each contribution at the later of bin closure and release.
        # Monday 00:00 UTC starts a week. Read the flag after all closed bins.
        times = _ns(self.kickoff)
        release = _ns(self.release)
        days = times // DAY
        close = (days + 1 if node.period == "day" else days - (days - 4) % 7 + 7) * DAY
        available = np.maximum(close, release)
        query = _ns(self.issue)
        usable = (
            self.h.status.eq("finished").fillna(False).to_numpy(bool)
            & np.isfinite(channel)
            & (release != MISSING)
        )
        keys = list(self.group_by)
        if node.scope == "league":
            keys = ["competition_id"]
            usable &= self.h.side.eq("home").to_numpy(bool)
        result = np.zeros(len(channel))
        for group in self.h.groupby(keys, sort=False).indices.values():
            rows = group[usable[group]]
            if not len(rows):
                continue
            dates, block = np.unique(available[rows], return_inverse=True)
            evidence = np.bincount(block, weights=(channel[rows] - node.center) / node.scale)
            states = lagged_cusum(
                np.zeros(len(dates) + 1), np.r_[evidence, np.nan], threshold=node.threshold
            )
            result[group] = states[np.searchsorted(dates, query[group], side="right")]
        return result

    def evaluate(self, node, evaluate, h2h):
        if h2h and not isinstance(node, (op.AppearanceWindow, op.FormObservation)):
            raise ValueError(f"{type(node).__name__} owns its grouping and cannot use H2H")
        if isinstance(node, op.FormObservation):
            values = self.observed(node)
        else:
            channel = self.source(node, evaluate, h2h) if hasattr(node, "source") else None
            if isinstance(node, op.AppearanceWindow):
                mean, count = self.windows(node.window, node.venue, h2h).mean_count(channel)
                values = mean if node.output == "mean" else count
            elif isinstance(node, op.GameStateSummary):
                values = self.game_state(node)
            elif isinstance(node, op.LaggedCUSUM):
                values = self.cusum(node, channel)
            else:
                values = self.daily(node, channel)
        return pd.DataFrame({type(node).__name__: values}, index=self.h.index), h2h
