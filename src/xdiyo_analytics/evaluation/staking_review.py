"""Predeclared unit-impact scale choices; each shadow owns a closed ledger."""

from dataclasses import dataclass, replace
from zoneinfo import ZoneInfo
import math

import numpy as np
import pandas as pd

from .bankroll import BankrollLedger
from .staking import UnitImpact, fraction


@dataclass(frozen=True)
class ScaleReview:
    candidates: tuple
    boundaries: tuple = ()
    timezone: str = "UTC"
    interval_months: int | None = None
    first_review: str | None = None
    window: str = "expanding"
    minimum_settled: int = 1
    minimum_improvement: float = 0.0
    max_drawdown: float | None = None
    max_exposure_fraction: float | None = None

    def __post_init__(self):
        ZoneInfo(self.timezone)
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Declare a nonempty distinct candidate grid.")
        for b in self.candidates:
            fraction(b, "candidate")
        if self.window not in ("expanding", "last_window"):
            raise ValueError("Unknown review window.")
        if self.minimum_settled < 1 or not isinstance(self.minimum_settled, int):
            raise ValueError("Review needs a positive minimum settled sample.")
        if not math.isfinite(self.minimum_improvement) or self.minimum_improvement < 0:
            raise ValueError("Minimum improvement must be finite and nonnegative.")
        for limit in (self.max_drawdown, self.max_exposure_fraction):
            if limit is not None:
                fraction(limit, "risk constraint")
        periodic = self.interval_months is not None
        if periodic != (self.first_review is not None) or (self.boundaries and periodic):
            raise ValueError("Declare dated reviews or a first review and monthly interval.")
        if periodic and (not isinstance(self.interval_months, int) or self.interval_months < 1):
            raise ValueError("Monthly interval must be a positive integer.")

    def schedule(self, start, end):
        def local(v):
            t = pd.Timestamp(v)
            if pd.isna(t):
                raise ValueError("Missing review boundary.")
            return t.tz_localize(self.timezone) if t.tz is None else t.tz_convert(self.timezone)

        if self.boundaries:
            dates = list(map(local, self.boundaries))
            if dates != sorted(set(dates)):
                raise ValueError("Review boundaries must be unique and ordered.")
        else:
            if self.first_review is None:
                raise ValueError(
                    "Ongoing review requires explicit boundaries or a first review and interval."
                )
            first = local(self.first_review)
            dates = []
            i = 0
            while (stamp := first + pd.DateOffset(months=i * self.interval_months)) <= end:
                dates.append(stamp)
                i += 1
        return {t.tz_convert("UTC") for t in dates if start <= t <= end}


def score_book(book, config):
    # Measure settled-group marks, avoiding fictitious intrabatch win/loss peaks.
    marks = {e["time"]: e["wealth"] for e in book.events}
    wealth = np.array([book.initial_capital, *marks.values()])
    peak = np.maximum.accumulate(wealth)
    dd = float(np.max((peak - wealth) / peak))
    exposure = max(
        (e["reserve"] / e["wealth"] for e in book.events if e["kind"] == "place" and e["wealth"] > 0),
        default=0.0,
    )
    score = math.log(book.wealth / book.initial_capital) if book.wealth > 0 else None
    reason = "feasible"
    if score is None:
        reason = "insolvent"
    elif config.max_drawdown is not None and dd > config.max_drawdown:
        reason = "drawdown"
    elif config.max_exposure_fraction is not None and exposure > config.max_exposure_fraction:
        reason = "exposure"
    return dict(
        score=score,
        status=reason,
        drawdown=dd,
        exposure_fraction=exposure,
        cash=book.cash,
        reserve=book.reserve,
        funded_settled=sum(e["kind"] == "settle" for e in book.events),
    )


class ReviewController:
    def __init__(self, config, policy, ledger, start, end):
        if not isinstance(policy, UnitImpact) or policy.b not in config.candidates:
            raise ValueError("Scale review requires unit impact and the initial b in the grid.")
        self.config = config
        self.boundaries = config.schedule(start, end)
        self.capital, self.currency = ledger.initial_capital, ledger.currency
        self.policies = {b: replace(policy, b=b) for b in config.candidates}
        self.records = []
        self.reset(start)

    def reset(self, start):
        self.start = start
        self.books = {b: BankrollLedger(self.capital, self.currency) for b in self.policies}
        self.settled = set()
        self.offered = set()

    def advance(self, advance):
        for b, book in self.books.items():
            advance(book, self.policies[b])

    def choose(self, time, policy):
        from .temporal_provenance import dependency_hash

        coverage = dict(
            eligible_ids_hash=dependency_hash(sorted(self.offered, key=repr)),
            settled_ids_hash=dependency_hash(sorted(self.settled, key=repr)),
            window_opening_capital=self.capital,
            window=self.config.window,
            objective="net_log_growth",
            review_timezone=self.config.timezone,
        )
        scores = {b: score_book(book, self.config) for b, book in self.books.items()}
        feasible = [b for b, record in scores.items() if record["status"] == "feasible"]
        chosen = policy.b
        if len(self.settled) < self.config.minimum_settled:
            reason = "insufficient settled sample"
        elif not feasible:
            reason = "no feasible candidate"
        else:
            best = max(scores[b]["score"] for b in feasible)
            winners = [b for b in feasible if best - scores[b]["score"] <= 1e-14]
            if chosen in feasible and best - scores[chosen]["score"] <= max(
                1e-14, self.config.minimum_improvement
            ):
                reason = "incumbent within minimum improvement"
            else:
                chosen = min(winners)
                reason = "switched"
        for candidate, record in scores.items():
            self.records.append(
                dict(
                    review_at=time,
                    window_start=self.start,
                    cutoff_exclusive=time,
                    eligible=len(self.offered),
                    available=len(self.settled),
                    old_b=policy.b,
                    new_b=chosen,
                    candidate=candidate,
                    reason=reason,
                    **coverage,
                    **record,
                )
            )
        if self.config.window == "last_window":
            # Independent window replay from initial capital, no pre-window positions.
            self.reset(time)
        return self.policies[chosen]
