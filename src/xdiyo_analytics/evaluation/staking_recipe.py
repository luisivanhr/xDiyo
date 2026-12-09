"""Version-one offline staking recipes, run on shared chronological offers."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .bankroll import replay_bankroll
from .staking import UnitImpact, fraction
from .staking_stream import (
    SideSelection,
    odds_matched_scale,
    select_tickets,
    sizing_diagnostic,
    ticket_settlements,
    utc,
)
from .staking_review import ScaleReview


def read_table(path):
    if str(path).startswith("example:"):
        from importlib.resources import files

        name = path.removeprefix("example:")
        if name not in ("forecasts.csv", "outcomes.csv", "earlier.csv", "earlier-results.csv"):
            raise ValueError("Unknown bundled staking example table.")
        with files(__package__).joinpath("example_data", name).open("rb") as handle:
            return pd.read_csv(handle, dtype={"query_id": str, "event_id": str})
    path = Path(path)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={"query_id": str, "event_id": str})
    raise ValueError("Use a CSV or Parquet archive.")


@dataclass(frozen=True)
class InitialScale:
    method: str = "reference_price"
    target_units: float = 1.0
    reference_odds: float = 2.0
    forecasts_path: str | None = None
    outcomes_path: str | None = None
    proxy_population: str | None = None
    calibration: ScaleReview | None = None

    def choose(self, policy, config, rule, activation, limits):
        if (
            not isinstance(policy, UnitImpact)
            or self.target_units < 0
            or not np.isfinite(self.target_units)
        ):
            raise ValueError("Initial scale needs unit impact and a finite nonnegative target.")
        if self.method == "reference_price":
            if self.reference_odds <= 1 or not np.isfinite(self.reference_odds):
                raise ValueError("Reference price must be finite and above one.")
            return fraction(
                self.target_units * self.reference_odds / config.initial_capital, "reference b"
            ), pd.DataFrame()
        if self.method not in ("selected_odds", "odds_only_proxy", "selected_outcomes"):
            raise ValueError("Unknown scale calibration method.")
        if not self.forecasts_path:
            return policy.b, pd.DataFrame(
                [dict(reason="no earlier archive; used explicit b", new_b=policy.b)]
            )
        archive = read_table(self.forecasts_path)
        if self.method == "odds_only_proxy":
            if not self.proxy_population or not self.proxy_population.strip():
                raise ValueError("Declare the odds-only proxy league, period and outcome-side population.")
            matched = archive
        else:
            if "probability_provenance" not in archive or archive.probability_provenance.isna().any():
                raise ValueError("Historical selection requires forecast provenance.")
            issued = utc(archive.probability_issued_at, "forecast issue")
            if self.method == "selected_outcomes":
                if (
                    not {"prediction_origin", "trained_through"} <= set(archive)
                    or not archive.prediction_origin.isin(["issued", "chronological_oof"]).all()
                ):
                    raise ValueError(
                        "Outcome calibration requires issued or chronological OOF predictions."
                    )
                if (utc(archive.trained_through, "training cutoff") >= issued).any():
                    raise ValueError("Historical forecast training must end before issue.")
            decisions = utc(archive.decision_at, "historical decision")
            quotes = utc(archive.quote_at, "historical quote")
            if (issued > decisions).any() or (quotes > decisions).any() or (decisions >= activation).any():
                raise ValueError("Historical forecasts, quotes and decisions must precede activation.")
            offers = select_tickets(archive, rule)
            matched = offers.frame
        if matched.empty:
            return policy.b, pd.DataFrame(
                [dict(reason="empty historical selection; used explicit b", new_b=policy.b)]
            )
        if self.method != "selected_outcomes":
            b = odds_matched_scale(matched, config.initial_capital, self.target_units, activation)
            return b, pd.DataFrame(
                [
                    dict(
                        reason=self.method,
                        proxy_population=self.proxy_population,
                        eligible=len(matched),
                        cutoff_exclusive=activation,
                        new_b=b,
                    )
                ]
            )
        if self.calibration is None or not self.outcomes_path:
            raise ValueError("Outcome calibration needs an earlier result archive and a declared grid.")
        results = read_table(self.outcomes_path)
        times = utc(results.available_at.dropna(), "result availability")
        earlier = results.loc[times.index[times < activation]]
        settlements = ticket_settlements(offers, earlier)
        review = replace(
            self.calibration, boundaries=(activation,), first_review=None, interval_months=None
        )
        fit = replay_bankroll(
            offers,
            settlements,
            policy,
            initial_capital=config.initial_capital,
            currency=config.currency,
            risk_limits=limits,
            review=review,
            evaluation_end=activation,
        )
        return float(fit.reviews.new_b.iloc[-1]), fit.reviews


@dataclass(frozen=True)
class StakingVariant:
    policy: object
    replay_setting: str = "native"
    initial_scale: InitialScale | None = None
    review: ScaleReview | None = None
    risk_limits: object = None


@dataclass(frozen=True)
class StakingReplay:
    forecasts_path: str
    outcomes_path: str
    variants: dict
    selection: SideSelection | None = None
    initial_capital: float = 250.0
    currency: str = "u"
    paired_samples: int = 0
    seed: int = 0
    pool_streams: bool = False

    def run(self, name):
        if Path(self.forecasts_path).suffix.lower() == ".zip":
            from .staking_euro13 import read_compact46

            if self.outcomes_path:
                raise ValueError(
                    "The pinned Euro13 ZIP includes its result table. Leave outcomes_path empty."
                )
            return self.run_tables(name, *read_compact46(self.forecasts_path))
        return self.run_tables(name, read_table(self.forecasts_path), read_table(self.outcomes_path))

    def run_tables(self, name, forecasts, outcomes):
        from .temporal_provenance import dependency_hash
        from ..reporting.contracts import AnalysisReport, Artifact, StudyRun

        if not self.pool_streams:
            mixed = any(
                forecasts[k].nunique(dropna=False) > 1
                for k in ("model_id", "model_name", "strategy_id", "veto_threshold")
                if k in forecasts
            )
            if mixed or forecasts["event_id"].duplicated().any():
                raise ValueError("Use one forecast stream per replay or explicitly pool the streams.")
        rule = self.selection or SideSelection()
        offers = select_tickets(forecasts, rule)
        settlements = ticket_settlements(offers, outcomes)
        activation = utc(forecasts.decision_at, "decision_at").min()
        diag = sizing_diagnostic(offers, settlements, samples=self.paired_samples, seed=self.seed)
        report = AnalysisReport(title=name)
        if not self.variants:
            raise ValueError("Declare at least one staking variant.")
        for title, variant in self.variants.items():
            policy = variant.policy
            calibration = pd.DataFrame()
            if variant.initial_scale:
                b, calibration = variant.initial_scale.choose(
                    policy, self, rule, activation, variant.risk_limits
                )
                policy = replace(policy, b=b)
                if calibration.empty:
                    calibration = pd.DataFrame([dict(reason=variant.initial_scale.method, new_b=b)])
                if "review_id" not in calibration:
                    calibration["review_id"] = dependency_hash({
                        "initializer": variant.initial_scale, "policy": policy,
                        "activation": activation, "evidence": calibration.to_dict("records"),
                    })
            result = replay_bankroll(
                offers,
                settlements,
                policy,
                initial_capital=self.initial_capital,
                currency=self.currency,
                risk_limits=variant.risk_limits,
                review=variant.review,
                replay_setting=variant.replay_setting,
            )
            if not calibration.empty:
                initial_id = calibration.review_id.iloc[-1]
                if "review_id" in result.allocations:
                    result.allocations["review_id"] = result.allocations.review_id.fillna(initial_id)
                else:
                    result.allocations["review_id"] = initial_id
            study = result.report()
            sizes = result.allocations.reindex(offers.frame.index)
            if sizes.empty:
                sizes = sizes.reindex(columns=["decision_at", "desired_stake", "actual_stake"])
            detail = offers.frame[["event_id", "query_id", "side", "odds", "decision_at"]].join(settlements)
            for k in ("desired_stake", "actual_stake", "b", "review_id"):
                if k in sizes:
                    detail[k] = sizes[k]
            detail["net_pnl"] = detail.actual_stake * (detail.return_multiplier - 1)
            detail["settled_stake"] = detail.actual_stake.where(detail.available_at.notna(), 0.0)
            groups = []
            for label, frame in [
                ("Sides", detail.loc[detail.side.ne("D")]),
                ("Bought draws", detail.loc[detail.side.eq("D")]),
                ("Combined", detail),
            ]:
                turn = frame.settled_stake.sum()
                groups.append(
                    dict(
                        selection=label,
                        eligible=len(frame),
                        funded=int(frame.actual_stake.gt(0).sum()),
                        settled_turnover=turn,
                        net_pnl=frame.net_pnl.sum(),
                        roi=frame.net_pnl.sum() / turn if turn else None,
                    )
                )
            study.tables.update(
                ticket_stakes=detail,
                selection_summary=pd.DataFrame(groups),
                sizing_diagnostic=pd.DataFrame([diag]),
            )
            if not calibration.empty:
                study.tables["initial_calibration"] = calibration
            import plotly.graph_objects as go

            plot = go.Figure()
            if len(result.ledger):
                marks = result.ledger.groupby("time", sort=True).last()
                plot.add_scatter(
                    x=marks.index, y=marks.realized_net_pnl, name="Settled PnL", line_shape="hv"
                )
            if "b" in sizes:
                scales = sizes.groupby("decision_at").b.first()
                if not result.reviews.empty:
                    switches = result.reviews.groupby("review_at").new_b.first()
                    scales = switches.combine_first(scales).sort_index()
                plot.add_scatter(
                    x=scales.index, y=scales, name="Impact scale b", yaxis="y2", line_shape="hv"
                )
            plot.update_layout(
                showlegend=True,
                yaxis_title=f"Net PnL ({self.currency})",
                yaxis2=dict(title="b", overlaying="y", side="right"),
            )
            study.artifacts = [Artifact("plotly", plot, title)]
            for k in (
                "bankroll_summary",
                "selection_summary",
                "sizing_diagnostic",
                "initial_calibration",
                "scale_reviews",
                "ticket_stakes",
            ):
                if k in study.tables:
                    study.artifacts.append(
                        Artifact(
                            "table", study.tables[k].reset_index(drop=True), k.replace("_", " ").title()
                        )
                    )
            report.studies.append(
                StudyRun(
                    title, "overall", "archive", None, "match", np.arange(len(detail)), len(detail), study
                )
            )
        return report
