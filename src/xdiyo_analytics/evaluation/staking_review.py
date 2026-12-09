"""Predeclared unit-impact scale choices; each shadow owns a closed ledger."""

from dataclasses import dataclass, replace
from zoneinfo import ZoneInfo
import math
from numbers import Real

import pandas as pd

from .bankroll import BankrollLedger
from .staking import UnitImpact, fraction


@dataclass(frozen=True)
class ScaleStressGrid:
    """Bound compounded unit-impact candidates using a sequential loss scenario."""

    min_stake_fraction: float
    min_remaining_fraction: float
    reference_odds: float = 2.0
    loss_streak: int = 10
    points: int = 5

    def __post_init__(self):
        for value, name in (
            (self.min_stake_fraction, "minimum stake fraction"),
            (self.min_remaining_fraction, "minimum remaining fraction"),
        ):
            if not isinstance(value, Real):
                raise ValueError(f"{name} must be a number in [0, 1].")
            fraction(value, name)
        if (not isinstance(self.reference_odds, Real) or isinstance(self.reference_odds, bool)
                or not math.isfinite(self.reference_odds) or self.reference_odds <= 1):
            raise ValueError("Stress-grid reference odds must be finite and above one.")
        if type(self.loss_streak) is not int or self.loss_streak < 1:
            raise ValueError("Stress-grid loss streak must be a positive integer.")
        if type(self.points) is not int or not 2 <= self.points <= 51:
            raise ValueError("Stress-grid points must be an integer from 2 to 51.")
        lower, upper = self.bounds()
        if lower > upper:
            raise ValueError("Minimum useful stake exceeds the maximum allowed by the loss stress test.")

    def bounds(self):
        odds = self.reference_odds
        lower = odds * self.min_stake_fraction
        remaining = self.min_remaining_fraction
        # With sequential settlement, remaining equity is (1 - b / odds)**loss_streak.
        upper = 1.0 if remaining == 0 else min(
            1.0, odds * -math.expm1(math.log(remaining) / self.loss_streak)
        )
        return lower, upper

    def values(self):
        lower, upper = self.bounds()
        span = upper - lower
        # Keep the exact endpoints; narrow or collapsed intervals can round to duplicates.
        return tuple(dict.fromkeys((lower, *(
            lower + span * (i / (self.points - 1)) for i in range(1, self.points - 1)
        ), upper)))


@dataclass(frozen=True)
class ScaleReview:
    candidates: tuple = ()
    boundaries: tuple = ()
    timezone: str = "UTC"
    interval_months: int | None = None
    first_review: str | None = None
    window: str = "expanding"
    minimum_settled: int = 1
    minimum_improvement: float = 0.0
    max_drawdown: float | None = None
    max_exposure_fraction: float | None = None
    stress_grid: ScaleStressGrid | None = None

    def __post_init__(self):
        ZoneInfo(self.timezone)
        if self.stress_grid is not None and not isinstance(self.stress_grid, ScaleStressGrid):
            raise ValueError("Stress grid must be a ScaleStressGrid component.")
        if self.stress_grid is None and not self.candidates:
            raise ValueError("Declare a nonempty distinct candidate grid.")
        if len(set(self.candidates)) != len(self.candidates):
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

    def candidate_values(self, policy):
        if self.stress_grid is None:
            return tuple(dict.fromkeys((*self.candidates, policy.b)))
        if policy.amount_basis != "realized_wealth":
            raise ValueError("The loss stress grid requires compounded unit impact.")
        lower, upper = self.stress_grid.bounds()
        if not lower <= policy.b <= upper:
            raise ValueError(
                f"Initial unit-impact b={policy.b:g} is outside the stress grid "
                f"[{lower:.10g}, {upper:.10g}]. Adjust the starting scale or stress inputs."
            )
        return tuple(sorted(set((*self.stress_grid.values(), policy.b))))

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
    dd = book.drawdowns()["max_drawdown"]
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
        if not isinstance(policy, UnitImpact):
            raise ValueError("Scale review requires unit impact.")
        self.config = config
        self.boundaries = config.schedule(start, end)
        self.capital, self.currency = ledger.initial_capital, ledger.currency
        self.policies = {b: replace(policy, b=b) for b in config.candidate_values(policy)}
        self.active_review_id = None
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
        if (stress := self.config.stress_grid) is not None:
            lower, upper = stress.bounds()
            coverage.update(candidate_grid="sequential_loss_stress", stress_b_min=lower,
                            stress_b_max=upper, stress_reference_odds=stress.reference_odds,
                            stress_loss_streak=stress.loss_streak,
                            stress_min_stake_fraction=stress.min_stake_fraction,
                            stress_min_remaining_fraction=stress.min_remaining_fraction)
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
        rows = [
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
            for candidate, record in scores.items()
        ]
        review_id = dependency_hash({"policy": policy, "review": self.config, "candidates": rows})
        self.records.extend(dict(row, review_id=review_id) for row in rows)
        if reason in ("switched", "incumbent within minimum improvement"):
            self.active_review_id = review_id
        if self.config.window == "last_window":
            # Independent window replay from initial capital, no pre-window positions.
            self.reset(time)
        return self.policies[chosen]
