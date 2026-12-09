"""Selection and calibration inputs for archived H/D/A replay."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .decision_layer import FrozenTable
from .temporal_provenance import guard_candidates, validate_frame
from .staking import fraction


@dataclass(frozen=True)
class SideSelection:
    draw_veto: float | None = 0.24
    ev_floor: float = 0.0
    replace_with_draw: bool = False
    draw_minimum: float = 0.30

    def __post_init__(self):
        if self.draw_veto is not None:
            fraction(self.draw_veto, "draw veto")
        fraction(self.draw_minimum, "draw minimum")
        if not np.isfinite(self.ev_floor) or self.ev_floor < 0:
            raise ValueError("EV floor must be finite and nonnegative.")


def utc(values, name):
    if any(pd.isna(v) or pd.Timestamp(v).tzinfo is None for v in values):
        raise ValueError(f"{name} requires explicit timezone-aware timestamps.")
    return pd.to_datetime(values, utc=True, format="mixed")


def select_tickets(forecasts, rule):
    required = {"event_id", "query_id", "decision_at", "kickoff_at", "p_H", "p_D", "p_A", "o_H", "o_A"}
    if (
        not required <= set(forecasts)
        or forecasts[["event_id", "query_id"]].isna().any().any()
        or forecasts.query_id.duplicated().any()
    ):
        raise ValueError(
            "Forecasts need unique query IDs, event IDs, UTC times, H/D/A probabilities and opening prices."
        )
    validate_frame(forecasts)
    frame = forecasts.reset_index(drop=True).copy()
    frame["decision_at"] = utc(frame.decision_at, "decision_at")
    frame["kickoff_at"] = utc(frame.kickoff_at, "kickoff_at")
    for column in ("quote_at", "probability_issued_at"):
        if column in frame:
            observed = utc(frame[column].dropna(), column)
            later = observed > frame.loc[observed.index, "decision_at"]
            if later.any():
                row = frame.loc[later.index[later][0]]
                raise ValueError(
                    f"{row.query_id}: {column}={row[column]} is after decision_at={row.decision_at}."
                )
    if (frame.decision_at >= frame.kickoff_at).any():
        raise ValueError("An archived decision reaches or follows kickoff.")
    # Each query is a complete, independent selection across its three prices and forecasts.
    # Run the temporal guard before filtering even a single losing candidate.
    probs = frame[["p_H", "p_D", "p_A"]].to_numpy(float)
    if (
        not np.isfinite(probs).all()
        or (probs < 0).any()
        or (probs > 1).any()
        or not np.allclose(probs.sum(1), 1, atol=2e-7, rtol=0)
    ):
        raise ValueError("Invalid archived H/D/A probabilities.")
    home = frame.p_H >= frame.p_A
    side = pd.Series(np.where(home, "H", "A"), index=frame.index)
    price = frame.o_H.where(home, frame.o_A)
    prob = frame.p_H.where(home, frame.p_A)
    eligible = np.isfinite(price) & (price > 1) & (prob * price - 1 > rule.ev_floor)
    if rule.draw_veto is not None:
        vetoed = frame.p_D >= rule.draw_veto
        draw = pd.Series(False, index=frame.index)
        if rule.replace_with_draw:
            if "o_D" not in frame:
                raise ValueError("Draw replacement requires aligned draw prices.")
            draw = (
                vetoed
                & np.isfinite(frame.o_D)
                & (frame.o_D > 1)
                & (frame.p_D * frame.o_D - 1 > rule.ev_floor)
                & (frame.p_D >= rule.draw_minimum)
            )
            side, prob, price = (
                side.mask(draw, "D"),
                prob.mask(draw, frame.p_D),
                price.mask(draw, frame.o_D),
            )
        eligible &= ~vetoed | draw
    frame = frame.assign(
        side=side,
        odds=price,
        probability=prob,
        nominal_stake=1.0,
        payoff="binary",
        ticket_id=frame.query_id,
        take=eligible,
    )
    selected_groups = []
    for _, group in frame.groupby("decision_at", sort=False):
        guarded = guard_candidates(group, rule, ("event_id", "query_id"))
        selected_groups.append(guarded.loc[guarded["take"]])
    selected = pd.concat(selected_groups).sort_index() if selected_groups else frame
    selected = selected.set_index("ticket_id")
    return FrozenTable(selected)


def ticket_settlements(tickets, results):
    offers = tickets.frame
    if (
        not {"event_id", "available_at", "outcome"} <= set(results)
        or results.event_id.isna().any()
        or results.event_id.duplicated().any()
    ):
        raise ValueError("Outcomes require distinct event IDs, outcome and availability.")
    joined = offers[["event_id", "kickoff_at", "side", "odds"]].join(
        results.set_index("event_id"), on="event_id", validate="many_to_one"
    )
    known = joined.available_at.notna()
    times = utc(joined.loc[known, "available_at"], "result availability")
    if (times < joined.loc[known, "kickoff_at"]).any() or not joined.loc[known, "outcome"].isin(
        ["H", "D", "A", "void", "push"]
    ).all():
        raise ValueError("A released outcome predates kickoff or has an unsupported payout.")
    multiplier = np.where(
        joined.outcome.isin(["void", "push"]),
        1.0,
        np.where(joined.side.eq(joined.outcome), joined.odds, 0.0),
    )
    return pd.DataFrame(
        dict(
            available_at=times.reindex(joined.index),
            return_multiplier=np.where(known, multiplier, np.nan),
            outcome=joined.outcome.where(known),
        ),
        index=offers.index,
    )


def odds_matched_scale(archive, capital, target, activation):
    if not np.isfinite([capital, target]).all() or capital <= 0 or target < 0:
        raise ValueError("Odds matching requires positive initial capital and nonnegative target units.")
    required = {"odds", "quote_at", "decision_at"}
    if not required <= set(archive):
        raise ValueError("Odds calibration requires price, quote time and decision time.")
    cutoff = utc(pd.Series([activation]), "activation").iloc[0]
    issued = utc(archive.decision_at, "historical decision")
    quotes = utc(archive.quote_at, "historical quote")
    if (quotes > issued).any() or (issued >= cutoff).any():
        raise ValueError("Odds archive contains a late quote or a decision at/after activation.")
    odds = archive.odds.to_numpy(float)
    if not len(odds) or not np.isfinite(odds).all() or (odds <= 1).any():
        raise ValueError("Odds archive needs finite decimal prices above one.")
    return fraction(target / (capital * np.mean(1 / odds)), "odds-matched scale")


def sizing_diagnostic(offers, settlements, *, samples=0, seed=0):
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
        raise ValueError("Bootstrap sample count must be a nonnegative integer.")
    view = offers.frame[["odds", "decision_at"]].join(settlements)
    complete = view.loc[view.available_at.notna()]
    refund = complete.return_multiplier.eq(1)
    binary = complete.loc[~refund].copy()
    if not (binary.return_multiplier.eq(0) | binary.return_multiplier.eq(binary.odds)).all():
        raise ValueError("Sizing diagnostic requires complete binary outcomes.")

    def scores(rows):
        n, flat, wins, inverse = rows.sum(axis=0)
        return flat / n, (wins - inverse) / inverse

    result = dict(binary=len(binary), refunds=int(refund.sum()), pending=len(view) - len(complete))
    if "outcome" in complete:
        result.update(
            voids=int(complete.outcome.eq("void").sum()), pushes=int(complete.outcome.eq("push").sum())
        )
    if binary.empty:
        return result
    binary = binary.assign(
        n=1,
        flat=binary.return_multiplier - 1,
        wins=binary.return_multiplier.gt(0).astype(int),
        inv=1 / binary.odds,
    )
    blocks = binary.groupby("decision_at")[["n", "flat", "wins", "inv"]].sum().to_numpy()
    flat, impact = scores(blocks)
    result.update(flat_roi=flat, unit_impact_roi=impact)
    if samples:
        rng = np.random.default_rng(seed)
        diffs = []
        for _ in range(samples):
            a, b = scores(blocks[rng.integers(len(blocks), size=len(blocks))])
            diffs.append(b - a)
        result["paired_block_difference_95pct"] = np.quantile(diffs, [0.025, 0.975]).tolist()
    return result
