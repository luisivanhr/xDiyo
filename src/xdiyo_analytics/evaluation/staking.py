"""Research sizing rules. Policies consume decision-time inputs only."""

from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np
import pandas as pd

from .stake_policy import _amounts


def fraction(value, name):
    if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1].")
    return value


@dataclass(frozen=True)
class UnitImpact:
    b: float
    currency: str = "u"
    amount_basis: str = "realized_wealth"

    def __post_init__(self):
        fraction(self.b, "b")
        if self.amount_basis not in ("initial_capital", "realized_wealth"):
            raise ValueError("Unknown unit-impact amount basis.")

    def allocate(self, selected_tickets, context):
        frame = selected_tickets.frame
        if (
            self.currency != context.currency
            or "payoff" not in frame
            or not frame.payoff.eq("binary").all()
        ):
            raise ValueError("Unit impact requires matching currency and declared binary payoffs.")
        odds = pd.to_numeric(frame.odds, errors="raise")
        if not np.isfinite(odds).all() or (odds <= 1).any():
            raise ValueError("Unit impact requires finite decimal odds above one.")
        capital = context.initial_capital if self.amount_basis == "initial_capital" else context.bankroll
        if capital is None or not math.isfinite(capital) or capital < 0:
            raise ValueError("Missing or invalid unit-impact bankroll basis.")
        result = _amounts(selected_tickets, capital * self.b / odds, "unit_impact")
        result.audit["b"] = self.b
        return result


@dataclass(frozen=True)
class DiscreteLadder:
    currency: str = "u"
    base_stake: float = 1.0
    first_threshold: float = 10.0
    cap: float | None = 64.0
    stepback: bool = True

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in (self.base_stake, self.first_threshold)):
            raise ValueError("Base stake and first threshold must be positive and finite.")
        if self.cap is not None and (not math.isfinite(self.cap) or self.cap < self.base_stake):
            raise ValueError("Cap must be finite and at least the base stake.")

    def _threshold_ratio(self, profit):
        # Native ledger profits and configured thresholds use decimal monetary inputs.
        threshold = Fraction(str(self.first_threshold)) if isinstance(profit, Fraction) else Fraction(self.first_threshold)
        return Fraction(profit) / threshold

    def _rung(self, profit):
        return int(max(0, self._threshold_ratio(profit))).bit_length()

    def _plateau(self, rung):
        amount = Fraction(self.base_stake) * (1 << rung)
        if self.cap is not None:
            amount = min(self.cap, amount)
        try:
            return float(amount)
        except OverflowError as exc:
            raise ValueError("Ladder stake overflow before funding.") from exc

    def target(self, profit):
        return self._plateau(self._rung(profit))

    def allocate(self, selected_tickets, context):
        profit = context.settled_profit if self.stepback else context.peak_settled_profit
        if self.currency != context.currency or profit is None or not math.isfinite(profit):
            raise ValueError("Ladder requires matching currency and settled ledger profit state.")
        return _amounts(selected_tickets, self.target(profit), type(self).__name__)


@dataclass(frozen=True)
class CubicLadder(DiscreteLadder):
    width: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.width <= 0.5:
            raise ValueError("Cubic width must be in (0, 0.5].")

    def target(self, profit):
        rung = self._rung(profit)
        lower = self._plateau(rung)
        if profit <= 0 or lower == self.cap:
            return lower
        ratio = float(self._threshold_ratio(profit) / (1 << rung))
        if ratio <= 1 - self.width:
            return lower
        x = (ratio - (1 - self.width)) / self.width
        return lower + (self._plateau(rung + 1) - lower) * x * x * (3 - 2 * x)
