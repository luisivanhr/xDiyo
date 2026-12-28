"""Release-time diagnostics of direct Bayesian match forecasts, not downstream models."""
from dataclasses import dataclass
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from .contracts import AnalysisReport, Artifact, StudyResult, StudyRun
from .post_training import PredictionReporter
from .ratings import _queries
from .studies import _plotting, _style
from ..ratings import BayesianRatingRun

KEYS = ["competition_id", "season_id", "event_id"]
FIELDS = ("p_home_win", "p_draw", "p_away_win", "expected_home_goals", "expected_away_goals")
CLASSES = ("home", "draw", "away")
SCORES = ("log_loss", "rps")
PAIR_KEYS = ["fold", *KEYS, "cutoff"]


def _utc(values):
    return pd.to_datetime(values, utc=True, errors="raise")


def _version(run):
    payload = json.dumps(run.model.to_dict(), sort_keys=True, allow_nan=False)
    return sha256(payload.encode()).hexdigest(), payload


def _journal(run):
    """Require durable, release-versioned histories, not adapter query-only output."""
    if run.checkpoint.get("chronology_schema") != 1 or "event_journal" not in run.checkpoint:
        raise ValueError("Calibration monitoring requires a complete chronological Bayesian replay journal.")
    frame = pd.DataFrame(run.checkpoint["event_journal"])
    if frame.empty:
        return pd.DataFrame(columns=[*KEYS, "home_id", "away_id", "home_goals", "away_goals", "kickoff_at", "available_at"])
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate fixtures in Bayesian replay journal.")
    for k in ("kickoff_at", "available_at"):
        frame[k] = _utc(frame[k])
    if frame[["kickoff_at", "available_at"]].isna().any().any() or (frame.available_at < frame.kickoff_at).any():
        raise ValueError("Invalid Bayesian result release times.")
    for k in ("home_id", "away_id"):
        frame[k] = frame[k].astype(object)  # preserve uint64 identities across unmatched joins
    return frame


@dataclass(kw_only=True)
class CalibrationMonitorReporter(PredictionReporter):
    """Monitor direct Bayesian H/D/A probabilities and expected goals over time.

    Select named, release-updated BayesianRatingRun resources. The reporter
    queries immutable as-of snapshots; no parameter fitting, refitting, or
    state mutation is performed. A fixed-origin adapter is not a substitute.
    Use study(ratings, queries) directly without fitting a downstream model.
    """
    type: str = "overall"
    partition: str = "test"
    pooling: str | None = "first"
    ratings: object = None
    baseline: str | None = None
    window_days: int = 90
    min_matches: int = 50
    n_bins: int = 10
    block_days: int = 28
    bootstrap_samples: int = 1000
    interval: float = .95
    seed: int = 420
    as_of: str | None = None
    allow_kickoff_proxy: bool = False

    def __post_init__(self):
        for name in ("window_days", "min_matches", "n_bins", "block_days", "bootstrap_samples"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if isinstance(self.interval, bool) or not 0 < self.interval < 1:
            raise ValueError("interval must lie strictly between 0 and 1.")
        if not isinstance(self.allow_kickoff_proxy, bool):
            raise TypeError("allow_kickoff_proxy must be boolean.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer.")
        if self.pooling not in ("first", "last", "occurrences"):
            raise ValueError("Use first, last or occurrences; never average rating forecasts across folds.")

    def run(self, context):
        if context.partition not in ("test", "score") or context.pooling == "mean":
            raise ValueError("Use test/score occurrences rather than averaged predictions.")
        parts = []
        for fold, metadata in context.metadata.groupby(level="fold_id", sort=False):
            q = _queries(context, metadata)
            q = q.loc[q.side.eq("home")].copy()
            q["fold"] = str(fold)
            parts.append(q)
        if not parts:
            return StudyResult("Bayesian calibration monitor", notes=["No selected evaluation fixtures."])
        return self.study(context.resources.get("ratings") or {}, pd.concat(parts, ignore_index=True))

    def report(self, ratings, queries):
        """Create an ordinary standalone native report without any downstream model."""
        result = self.study(ratings, queries)
        return AnalysisReport([StudyRun("Bayesian calibration monitor", "overall",
            "test", None, "match", np.arange(len(queries)), len(queries[KEYS].drop_duplicates()), result)],
            title="Bayesian calibration monitor")

    def study(self, ratings, queries):
        """Read-only standalone report on explicit home-perspective query rows.

        Required: competition_id, season_id, event_id, team_id, opponent_id,
        side='home', kickoff_at, _rating_cutoff. Optional fold, source_league.
        Scores and releases come from the model's own validated event journal,
        never from the downstream target or probability matrix.
        """
        sources = {k: v for k, v in ratings.items() if isinstance(v, BayesianRatingRun)}
        selected = list(sources) if self.ratings is None else (
            [self.ratings] if isinstance(self.ratings, str) else list(self.ratings))
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(sources):
            raise ValueError("Select named release-updated BayesianRatingRun resources; fitted adapter predictions are fixed-origin.")
        if self.baseline is not None and self.baseline not in selected:
            raise ValueError("baseline must be a selected rating source.")
        q = queries.copy().reset_index(drop=True)
        required = set(KEYS + ["team_id", "opponent_id", "side", "kickoff_at", "_rating_cutoff"])
        if required - set(q) or not q.side.eq("home").all():
            raise ValueError("Use one explicit home-perspective query per fixture and issuance.")
        q["fold"] = q.get("fold", "standalone")
        q["fold"] = q["fold"].astype(str)
        q["cutoff"] = _utc(q["_rating_cutoff"])
        q["kickoff_at"] = _utc(q["kickoff_at"])
        if q[PAIR_KEYS + ["kickoff_at", "team_id", "opponent_id"]].isna().any().any() or q.duplicated(PAIR_KEYS).any():
            raise ValueError("Missing or duplicated query identity.")
        if (q.cutoff > q.kickoff_at).any():
            raise ValueError("Forecast cutoff cannot follow kickoff.")
        if "source_league" not in q:
            q["source_league"] = q.competition_id.astype(str)
        q["source_league"] = q["source_league"].fillna(q.competition_id.astype(str)).astype(str)
        q = q[[*PAIR_KEYS, "team_id", "opponent_id", "side", "kickoff_at", "source_league"]].copy()
        as_of = None if self.as_of is None else pd.Timestamp(_utc(self.as_of))
        if as_of is not None and pd.isna(as_of):
            raise ValueError("as_of must be a valid UTC timestamp.")
        rows, coverage, versions = [], [], []
        for name in selected:
            run = sources[name]
            journal = _journal(run)
            # A journal can be complete for a training prefix only. Queries
            # missing observed event identities are excluded, not scored from
            # a separate downstream result stream.
            if not self.allow_kickoff_proxy and (journal.available_at == journal.kickoff_at).any():
                raise ValueError(f"{name}: kickoff-proxy releases found. Supply explicit completion-aware times or opt in to retrospective proxy diagnostics.")
            digest, payload = _version(run)
            joined = q.merge(journal, on=KEYS, how="left", suffixes=("", "_observed"), validate="many_to_one")
            present = joined.available_at.notna()
            same = ((joined.team_id == joined.home_id) & (joined.opponent_id == joined.away_id)
                    & (joined.kickoff_at == joined.kickoff_at_observed))
            if (present & ~same).any():
                raise ValueError(f"{name}: query and observed fixture identity disagree.")
            active = pd.Series(True, index=joined.index)
            if run.model.training_cutoff is not None:
                active &= joined.cutoff >= pd.Timestamp(run.model.training_cutoff)
            known = present if as_of is None else present & (joined.available_at <= as_of) & (joined.cutoff <= as_of)
            valid = known & active
            coverage.append(dict(source=name, requested=len(joined), scored=int(valid.sum()),
                                 missing_observation=int((~present).sum()),
                                 before_activation=int((present & ~active).sum()),
                                 not_released_as_of=int((present & active & ~known).sum())))
            versions.append(dict(source=name, parameter_version=digest, model_available_at=run.model.training_cutoff,
                                 score_basis=run.model.config.score_basis,
                                 release_mode="retrospective_proxy_allowed" if self.allow_kickoff_proxy else "release_updated",
                                 parameters_json=payload))
            current = joined.loc[valid].copy()
            if current.empty:
                continue
            # All queries are made with the actual issue time; the native replay
            # selects only snapshots released by then. No use of final posterior.
            values = run.fixture_features(current, cutoffs=current.cutoff, fields=FIELDS)
            p = values[list(FIELDS[:3])].to_numpy(float)
            goals = current[["home_goals", "away_goals"]].to_numpy(float)
            means = values[list(FIELDS[3:])].to_numpy(float)
            if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                    or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-8)
                    or not np.isfinite(means).all() or (means < 0).any()):
                raise ValueError("Invalid direct Bayesian forecast distribution.")
            target = np.where(goals[:, 0] > goals[:, 1], 0, np.where(goals[:, 0] == goals[:, 1], 1, 2))
            actual = p[np.arange(len(p)), target]
            if (actual <= 0).any():
                raise ValueError("Observed class has zero probability; log loss is infinite.")
            observed = np.eye(3)[target]
            # Ordered H/D/A; normalized RPS has two cumulative thresholds.
            rps = ((np.cumsum(p, axis=1)[:, :2] - np.cumsum(observed, axis=1)[:, :2]) ** 2).mean(1)
            ledger = current[PAIR_KEYS + ["kickoff_at", "available_at", "source_league", "home_goals", "away_goals"]].copy()
            ledger["source"] = name
            ledger["parameter_version"] = digest
            ledger["score_basis"] = run.model.config.score_basis
            ledger["outcome"] = np.array(CLASSES)[target]
            ledger[list(FIELDS)] = values.to_numpy()
            ledger["log_loss"] = -np.log(actual)
            ledger["rps"] = rps
            rows.append(ledger)
        result = StudyResult("Bayesian calibration monitor", notes=[
            "Direct Bayesian forecasts, not downstream model predictions. Historical queries are reconstructed from retained release-versioned snapshots, not claimed to be archived live issuances.",
            "Rolling windows are calendar days ending at result release. All results released at the same timestamp enter together.",
            "RPS is normalized by two ordered H/D/A thresholds. Positive paired gain means lower challenger loss. No fit or parameter adoption is performed.",
            "Paired uncertainty resamples non-overlapping calendar release blocks; reported intervals are descriptive, not sequential alarm thresholds.",
        ])
        result.tables["coverage"] = pd.DataFrame(coverage)
        result.tables["parameter_versions"] = pd.DataFrame(versions)
        if not rows:
            self._summary_artifacts(result)
            result.notes.append("No eligible released observations; inspect coverage and model activation times.")
            return result
        ledger = pd.concat(rows, ignore_index=True).sort_values(["source", "available_at", "cutoff"], kind="stable")
        result.tables["forecast_ledger"] = ledger
        self._diagnostics(result, ledger)
        self._paired(result, ledger, self.baseline or selected[0])
        self._summary_artifacts(result)
        return result

    @staticmethod
    def _summary_artifacts(result):
        for name, title in (("coverage", "Forecast coverage"), ("parameter_versions", "Parameter versions"), ("paired", "Paired score summary")):
            table = result.tables.get(name)
            if table is not None and not table.empty:
                shown = table.drop(columns=["parameters_json"], errors="ignore").copy()
                if "parameter_version" in shown:
                    shown["parameter_version"] = shown.parameter_version.str[:12]
                result.artifacts.append(Artifact("table", shown, title))

    def _diagnostics(self, result, ledger):
        go = _plotting()
        plots = {metric: go.Figure() for metric in SCORES}
        score_columns = [*SCORES, "home_goals", "away_goals", "expected_home_goals", "expected_away_goals"]
        rolling, reliability = [], []
        goal_plots = {s: go.Figure() for s in ("home", "away")}
        # Repeated CV occurrences stay in distinct folds so they do not count
        # twice in the same rolling distribution.
        split_by_fold = self.pooling == "occurrences"
        groups = ["source", "fold"] if split_by_fold else ["source"]
        for key, group in ledger.groupby(groups, sort=False):
            source = " / ".join(key) if isinstance(key, tuple) else str(key)
            if not split_by_fold and group.duplicated(KEYS).any():
                raise ValueError("Repeated fixtures require first/last pooling or separate fold occurrences.")
            daily = group.groupby("available_at", sort=True)[score_columns].sum()
            counts = group.groupby("available_at", sort=True).size()
            win = f"{self.window_days}D"
            n = counts.rolling(win).sum()
            means = daily.rolling(win).sum().div(n, axis=0).where(n >= self.min_matches)
            means["n"] = n
            means["source"] = source
            rolling.append(means.reset_index())
            for m, fig in plots.items():
                fig.add_trace(go.Scatter(x=means.index, y=means[m], name=source, mode="lines"))
            for side, fig in goal_plots.items():
                for col in (f"{side}_goals", f"expected_{side}_goals"):
                    fig.add_trace(go.Scatter(x=means.index, y=means[col], name=f"{source}: {col}", mode="lines"))
            for league, season, sub in [("All", "All", group), *[(l, s, x) for (l, s), x in group.groupby(["source_league", "season_id"], sort=False)]]:
                for label, pcol in zip(CLASSES, FIELDS[:3]):
                    bins = np.minimum((sub[pcol].to_numpy() * self.n_bins).astype(int), self.n_bins-1)
                    for b in np.unique(bins):
                        chosen = sub.loc[bins == b]
                        reliability.append(dict(source=source, league=league, season=str(season), label=label, bin=int(b),
                            n=len(chosen), mean_probability=chosen[pcol].mean(), observed_frequency=chosen.outcome.eq(label).mean()))
        result.tables["rolling"] = pd.concat(rolling, ignore_index=True)
        table = pd.DataFrame(reliability)
        result.tables["reliability"] = table
        for m, fig in plots.items():
            title = "Rolling log loss" if m == "log_loss" else "Rolling ranked probability score"
            result.artifacts.append(Artifact("plotly", _style(fig, title, "Result release", m), title))
        for side, fig in goal_plots.items():
            title = f"Rolling observed vs expected {side} goals"
            result.artifacts.append(Artifact("plotly", _style(fig, title, "Result release", "Goals per match"), title))
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect calibration", mode="lines"))
        selections = []
        for (league, season), sub in table.groupby(["league", "season"], sort=False):
            start = len(fig.data)
            for (source, label), g in sub.groupby(["source", "label"], sort=False):
                fig.add_trace(go.Scatter(x=g.mean_probability, y=g.observed_frequency, customdata=g.n,
                    hovertemplate="%{x:.3f}, %{y:.3f}<br>n=%{customdata}<extra></extra>", name=f"{source}: {label}",
                    mode="lines+markers", visible=start == 1))
            selections.append((f"{league} / {season}", start, len(fig.data)))
        fig.update_layout(updatemenus=[dict(buttons=[dict(label=label, method="update",
            args=[{"visible": [i == 0 or start <= i < end for i in range(len(fig.data))]}])
            for label, start, end in selections], active=0, x=0, y=1.18,
            bgcolor="#29384a", font=dict(color="#ffffff"))])
        result.artifacts.append(Artifact("plotly", _style(fig, "H/D/A reliability by league and season",
            "Mean predicted probability", "Observed frequency"), "H/D/A reliability"))

    def _paired(self, result, ledger, baseline):
        reference = ledger.loc[ledger.source.eq(baseline)]
        rows = []
        rng = np.random.default_rng(self.seed)
        for challenger in ledger.source.unique():
            if challenger == baseline:
                continue
            other = ledger.loc[ledger.source.eq(challenger)]
            paired = reference.merge(other, on=PAIR_KEYS, suffixes=("_base", "_challenger"), validate="one_to_one")
            for field in ("available_at", "home_goals", "away_goals", "score_basis", "kickoff_at"):
                if not paired[f"{field}_base"].eq(paired[f"{field}_challenger"]).all():
                    raise ValueError(f"Paired Bayesian forecasts disagree on {field}.")
            for metric in SCORES:
                delta = paired[f"{metric}_base"] - paired[f"{metric}_challenger"]
                day = paired.available_at_base.astype("datetime64[ns, UTC]").astype("int64") // (86400 * 10**9 * self.block_days)
                blocks = delta.groupby(day).agg(["sum", "size"])
                lo = hi = np.nan
                if len(blocks) >= 2:
                    sampled = rng.integers(0, len(blocks), size=(self.bootstrap_samples, len(blocks)))
                    effects = blocks["sum"].to_numpy()[sampled].sum(1) / blocks["size"].to_numpy()[sampled].sum(1)
                    lo, hi = np.quantile(effects, [(1-self.interval)/2, (1+self.interval)/2])
                rows.append(dict(baseline=baseline, challenger=challenger, metric=metric,
                    n=len(paired), baseline_unmatched=len(reference)-len(paired),
                    challenger_unmatched=len(other)-len(paired), blocks=len(blocks),
                    gain=delta.mean(), lower=lo, upper=hi))
        table = pd.DataFrame(rows)
        result.tables["paired"] = table
        if table.empty:
            return
        go = _plotting()
        for metric, sub in table.groupby("metric", sort=False):
            fig = go.Figure()
            for row in sub.itertuples():
                if np.isfinite(row.lower) and np.isfinite(row.upper):
                    fig.add_trace(go.Scatter(x=[row.lower, row.upper], y=[row.challenger]*2,
                        mode="lines", line=dict(color="#8bc6f2", width=4), showlegend=False))
                fig.add_trace(go.Scatter(x=[row.gain], y=[row.challenger], mode="markers", showlegend=False,
                    marker=dict(color="#ffffff", size=8)))
            fig.add_vline(x=0, line_dash="dash")
            title = f"Paired {metric} gain against {baseline}"
            result.artifacts.append(Artifact("plotly", _style(fig, title, "Incumbent loss minus challenger loss", ""), title))
