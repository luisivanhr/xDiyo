"""December discrete archive clock. Unconstrained research can require external capital."""

from math import fsum, isfinite, log
import numpy as np
import pandas as pd

from .bankroll import BankrollResult, _replay_metrics
from .staking import DiscreteLadder, CubicLadder


def replay_ladder_archive(table, decision, settlements, available, policy, capital, currency, mode):
    if mode not in ("archive_discrete_funded", "archive_discrete_unconstrained", "archive_cubic_funded"):
        raise ValueError("Unknown replay setting.")
    cubic = mode == "archive_cubic_funded"
    if (
        type(policy) is not (CubicLadder if cubic else DiscreteLadder)
        or policy.currency != currency
        or capital <= 0
        or not isfinite(capital)
    ):
        raise ValueError("Archive requires the matching ladder, positive capital and matching currency.")
    funded = mode != "archive_discrete_unconstrained"
    if not funded and (
        int(policy.base_stake) != policy.base_stake
        or policy.cap is not None
        and int(policy.cap) != policy.cap
    ):
        raise ValueError("Exact-cent archive requires integer unit stakes.")
    if "fee" in settlements and not settlements.fee.eq(0).all():
        raise ValueError("Archive rules do not include fees.")
    decisions, releases = decision.groupby(decision).groups, available.groupby(available).groups
    cash, profit, peak, cents = float(capital), 0.0, 0.0, 0
    stakes, desired, live = {}, {}, {}
    events = []

    def record(keys, kind, amounts, stamp):
        reserve = fsum(live.values())
        for key, amount in zip(keys, amounts):
            events.append(
                dict(
                    time=stamp,
                    kind="unfunded" if kind == "place" and not amount else kind,
                    ticket_id=key,
                    amount=amount,
                    realized_net_pnl=profit,
                    wealth=capital + profit,
                    cash=capital + profit - reserve,
                    reserve=reserve,
                )
            )

    for time in sorted(set(decisions) | set(releases)):
        keys = decisions.get(time, ())
        if len(keys):
            state = profit if policy.stepback else peak
            target = policy.target(round(state * 100, 7) / 100 if funded and not cubic else state)
            amount = min(target, max(0.0, cash) / len(keys)) if funded else target
            for key in keys:
                stakes[key], desired[key] = amount, target
                if amount:
                    live[key] = amount
            if funded:
                cash = 0.0 if amount < target else max(0.0, cash - amount * len(keys))
            record(keys, "place", (amount for _ in keys), time)
        keys = [key for key in releases.get(time, ()) if key in live]
        if keys:
            returns = [float(settlements.at[k, "return_multiplier"]) - 1.0 for k in keys]
            if funded:
                net = [stakes[k] * r for k, r in zip(keys, returns)]
                cash += fsum(stakes[k] * (r + 1) for k, r in zip(keys, returns))
            else:
                if any(abs(r * 100 - round(r * 100)) > 1e-7 for r in returns):
                    raise ValueError("Unconstrained archive requires exact-cent unit returns.")
                gains = [int(stakes[k]) * round(r * 100) for k, r in zip(keys, returns)]
                cents += sum(gains)
                net = [g / 100 for g in gains]
            for key in keys:
                del live[key]
            profit = cash + fsum(live.values()) - capital if funded else cents / 100
            peak = max(peak, profit)
            record(keys, "settle", net, time)
    wealth = capital + profit
    frame = pd.DataFrame(events)
    marks = np.r_[capital, frame.get("wealth", [])]
    peaks = np.maximum.accumulate(marks)
    result = BankrollResult(
        frame,
        pd.DataFrame(
            dict(
                decision_at=decision,
                desired_stake=pd.Series(desired, dtype=float),
                actual_stake=pd.Series(stakes, dtype=float),
            )
        ),
        dict(
            accounting=mode,
            comparison_eligible=False,
            temporal_status="unverified",
            realized_profit=profit,
            ending_wealth=wealth,
            available_cash=wealth - fsum(live.values()),
            outstanding_reserve=fsum(live.values()),
            log_growth=log(wealth / capital) if wealth > 0 else None,
            max_drawdown=float(np.max((peaks - marks) / peaks)),
            max_drawdown_units=float((peaks - marks).max()),
            currency=currency,
        ),
    )
    return _replay_metrics(result)
