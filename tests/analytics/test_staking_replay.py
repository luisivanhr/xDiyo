from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.evaluation import FrozenTable, FixedStake, RiskLimits, replay_bankroll
from xdiyo_analytics.evaluation.staking import UnitImpact, DiscreteLadder, CubicLadder
from xdiyo_analytics.evaluation.staking_review import ScaleReview, ScaleStressGrid
from xdiyo_analytics.evaluation.staking_stream import (
    SideSelection,
    odds_matched_scale,
    select_tickets,
    ticket_settlements,
    sizing_diagnostic,
)
from xdiyo_analytics.ui.recipe import run_recipe, validate_recipe, export_python, export_notebook
from xdiyo_analytics.ui.staking_examples import examples


def day(n):
    return pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=n)


def stream(rows):
    frame = pd.DataFrame(rows, columns=["id", "start", "end", "odds", "multiplier"]).set_index("id")
    frame.index.name = "ticket_id"
    offers = pd.DataFrame(
        dict(odds=frame.odds, decision_at=frame.start.map(day), nominal_stake=1.0, payoff="binary"),
        index=frame.index,
    )
    settlements = pd.DataFrame(
        dict(
            available_at=frame.end.map(lambda v: day(v) if pd.notna(v) else pd.NaT),
            return_multiplier=frame.multiplier,
        ),
        index=frame.index,
    )
    return FrozenTable(offers), settlements


def run(rows, policy, capital=100, **kw):
    return replay_bankroll(*stream(rows), policy, initial_capital=capital, currency="u", **kw)


def test_initial_scale_odds_and_bases():
    data = pd.DataFrame(dict(odds=[1.5, 3.0], quote_at=[day(0)] * 2, decision_at=[day(1)] * 2))
    b = odds_matched_scale(data, 250, 1, day(2))
    assert b == pytest.approx(0.008)
    for times in ([day(2)] * 2, [pd.NaT] * 2, ["2024-01-01"] * 2):
        with pytest.raises(ValueError):
            odds_matched_scale(data.assign(quote_at=times), 250, 1, day(2))
    with pytest.raises(ValueError):
        odds_matched_scale(data, 250, 1, day(1))
    rows = [("a", 0, 1, 1.5, 1.5), ("b", 2, 3, 3.0, 0.0)]
    control = run(rows, UnitImpact(b, amount_basis="initial_capital"), 250)
    np.testing.assert_allclose(control.allocations.desired_stake, [4 / 3, 2 / 3])
    compound = run(rows, UnitImpact(b), 250)
    assert compound.allocations.desired_stake.iloc[1] == pytest.approx((250 + 1.33 * 0.5) * b / 3)
    assert compound.summary["settled_turnover"] == pytest.approx(compound.allocations.actual_stake.sum())


@pytest.mark.parametrize(
    "p,s", [(-3, 1), (0, 1), (9, 1), (9.5, 1.5), (10, 2), (18, 2), (19, 3), (20, 4), (320, 64), (640, 64)]
)
def test_cubic_grid(p, s):
    assert CubicLadder().target(p) == pytest.approx(s)


def test_discrete_exact_boundary_and_validation():
    s = DiscreteLadder(cap=None)
    for i in range(10):
        t = 10.0 * 2**i
        assert s.target(t) == 2 ** (i + 1)
        assert s.target(np.nextafter(t, 0)) == 2**i
        assert CubicLadder(cap=None).target(t - 1e-7) == pytest.approx(2 ** (i + 1))
    with pytest.raises(ValueError):
        CubicLadder(width=0.51)
    with pytest.raises(ValueError):
        DiscreteLadder(base_stake=0)
    with pytest.raises(ValueError):
        DiscreteLadder(base_stake=1e308, cap=None).target(100)
    with pytest.raises(ValueError):
        UnitImpact(np.nan)
    with pytest.raises(ValueError):
        run([("x", 0, 1, 2, 1.5)], UnitImpact(0.1))


@pytest.mark.parametrize("setting", ["native", "archive_discrete_funded", "archive_discrete_unconstrained"])
def test_tie_clock_and_peak(setting):
    rows = [("a", 0, 1, 10, 10), ("b", 2, 3, 2, 2), ("c", 3, 4, 2, 0), ("d", 4, 5, 2, 1)]
    r = run(rows, DiscreteLadder(), replay_setting=setting)
    assert r.allocations.loc["c", "desired_stake"] == (2 if setting == "native" else 1)
    assert r.allocations.loc["d", "desired_stake"] == (1 if setting == "native" else 2)
    rows = [
        ("base", 0, 1, 9, 9),
        ("win", 2, 3, 5, 5),
        *[(str(i), 2, 3, 2, 0) for i in range(4)],
        ("last", 5, None, 2, np.nan),
    ]
    for delayed in (False, True):
        cases = [(i, d, (4 if delayed and i.isdigit() else end), o, m) for i, d, end, o, m in rows]
        for sticky in (False, True):
            r = run(cases, DiscreteLadder(stepback=not sticky), replay_setting=setting)
            assert r.allocations.loc["last", "desired_stake"] == (2 if sticky and delayed else 1)


def test_equity_caps_and_pending_cash():
    rows = [("prior", 0, None, 2, np.nan), ("a", 1, None, 2, np.nan), ("b", 1, None, 2, np.nan)]
    from xdiyo_analytics.evaluation import StakeContext, allocate_batch

    batch = stream(rows[1:])[0]
    limits = RiskLimits(per_ticket_fraction=0.02, reserve_fraction=0.15)
    allocation = allocate_batch(batch, FixedStake(10, "u"), StakeContext(400, 350, "u", day(1)), limits)
    assert allocation.amounts.tolist() == [5.0, 5.0]
    assert allocation.audit.desired_stake.tolist() == [10.0, 10.0]
    assert not allocate_batch(
        batch, FixedStake(10, "u"), StakeContext(400, 300, "u", day(1)), limits
    ).amounts.any()
    r = run(rows, FixedStake(100, "u"))
    assert (r.summary["eligible"], r.summary["funded"], r.summary["outstanding_reserve"]) == (3, 1, 100.0)
    assert r.summary["roi"] is None


@pytest.mark.parametrize("stepback", [True, False])
@pytest.mark.parametrize("last_odds,stake", [(1.94, 2), (np.nextafter(1.94, 0), 1)])
def test_native_ladder_decimal_settlements(stepback, last_odds, stake):
    odds = [4.02, 4.02, 4.02, last_odds]
    rows = [(str(i), 0, i + 1, price, price) for i, price in enumerate(odds)]
    rows.append(("next", 4, None, 2, np.nan))
    result = run(rows, DiscreteLadder(stepback=stepback))
    assert result.allocations.at["next", "desired_stake"] == stake
    if last_odds == 1.94:
        assert result.summary["realized_profit"] == 10


@pytest.mark.parametrize("win,loss", [("a", "b"), ("b", "a")])
def test_drawdown_uses_timestamp_closes(win, loss):
    rows = [(win, 0, 1, 2, 2), (loss, 0, 1, 2, 0), ("later", 2, 3, 2, 0)]
    for n, units in [(2, 0), (3, 50)]:
        result = run(rows[:n], FixedStake(50, "u"))
        assert result.summary["max_drawdown"] == units / 100
        assert result.summary["max_drawdown_units"] == units
        assert result.ledger.groupby("time").wealth.last().min() == 100 - units


def test_ladder_uses_decimal_stake_multiplier_and_fee_at_fractional_threshold():
    offers, settlements = stream([("win", 0, 1, 3.2, 3.2), ("next", 2, None, 2, np.nan)])
    settlements["fee"] = [0.01, 0]
    # 0.1 * (3.2 - 1) - 0.01 = 0.21 exactly.
    policy = DiscreteLadder(base_stake=0.1, first_threshold=0.21)
    result = replay_bankroll(offers, settlements, policy, initial_capital=10, currency="u")
    assert result.summary["realized_profit"] == 0.21
    assert result.allocations.at["next", "desired_stake"] == 0.2


def test_shadows_match_prefix_and_preserve_active_stakes():
    rows = [
        ("win", 0, 1, 2, 2),
        ("late", 2, 6, 2, 2),
        ("same", 2, 3, 2, 0),
        ("next", 3, 4, 2, 2),
        ("pending", 4, None, 2, np.nan),
    ]
    review = ScaleReview((0.1, 0.2, 0.4), boundaries=(day(0), day(3)), minimum_settled=1)
    r = run(rows, UnitImpact(0.1), review=review)
    early = r.reviews[r.reviews.review_at == day(0)]
    assert set(early.reason) == {"insufficient settled sample"}
    scores = r.reviews[r.reviews.review_at == day(3)]
    assert scores.available.eq(1).all() and scores.eligible.eq(3).all()
    for score in scores.itertuples():
        prefix = run(
            [rows[0], ("late", 2, None, 2, np.nan), ("same", 2, None, 2, np.nan)],
            UnitImpact(score.candidate),
        )
        assert score.cash == pytest.approx(prefix.summary["available_cash"])
        assert score.reserve == pytest.approx(prefix.summary["outstanding_reserve"])
        assert score.score == pytest.approx(prefix.summary["log_growth"])
    assert r.allocations.loc["late", "b"] == 0.1 and r.allocations.loc["next", "b"] == 0.4
    assert pd.isna(r.allocations.loc["late", "review_id"])
    assert scores.review_id.unique().tolist() == [r.allocations.loc["next", "review_id"]]
    assert early.review_id.iloc[0] != scores.review_id.iloc[0]
    changed = run([*rows, ("future", 10, 11, 2, 2)], UnitImpact(0.1), review=review)
    pd.testing.assert_frame_equal(r.reviews, changed.reviews)
    limits = replace(review, max_exposure_fraction=0.0)
    blocked = run(rows, UnitImpact(0.1), review=limits)
    assert blocked.reviews.iloc[-1].reason == "no feasible candidate"
    tie = run(
        [("x", 0, 1, 2, 0), ("y", 2, 4, 2, 2)],
        UnitImpact(0.002),
        capital=1,
        review=ScaleReview((0.001, 0.002), boundaries=(day(2),)),
    )
    assert tie.reviews.new_b.eq(0.002).all()


def test_stress_grid_bounds_and_advanced_settings():
    grid = ScaleStressGrid(.002, .90)
    lower, upper = grid.bounds()
    assert lower == .004
    assert upper == pytest.approx(.0209614835875704)
    assert (1 - upper / 2) ** 10 == pytest.approx(.90)
    values = grid.values()
    assert len(values) == 5 and values[0] == lower and values[-1] == upper
    np.testing.assert_allclose(np.diff(values), (upper - lower) / 4)

    grid = ScaleStressGrid(.003, .80, reference_odds=3, loss_streak=7, points=3)
    lower, upper = grid.bounds()
    assert lower / 3 == pytest.approx(.003)
    assert (1 - upper / 3) ** 7 == pytest.approx(.80)
    assert grid.values() == (lower, lower + (upper - lower) / 2, upper)
    assert ScaleStressGrid(0, 1).values() == (0,)
    assert ScaleStressGrid(0, 0).bounds() == (0, 1)


@pytest.mark.parametrize('args', [
    {'min_stake_fraction': -.01}, {'min_stake_fraction': .02},
    {'min_stake_fraction': True}, {'min_remaining_fraction': 1.01},
    {'min_remaining_fraction': np.nan}, {'min_remaining_fraction': '0.9'},
    {'reference_odds': 1}, {'reference_odds': np.inf},
    {'loss_streak': True}, {'loss_streak': 0}, {'loss_streak': 10.5},
    {'points': 1}, {'points': 52}, {'points': 3.5},
])
def test_stress_grid_rejects_invalid_or_conflicting_bounds(args):
    with pytest.raises(ValueError):
        ScaleStressGrid(**{'min_stake_fraction': .002, 'min_remaining_fraction': .90, **args})


def test_monthly_stress_grid_only_changes_candidates():
    rows = [
        ('prior_win', 0, 1, 2, 2),
        ('open', 2, 40, 2, 2),
        ('tied_loss', 2, 31, 2, 0),
        ('new', 31, 32, 2, 2),
    ]
    stress = ScaleStressGrid(.002, .90)
    review = ScaleReview((.05, .1), first_review='2024-02-01', interval_months=1, stress_grid=stress)
    start = UnitImpact(.008)
    generated = run(rows, start, 250, review=review)
    manual = run(rows, start, 250, review=replace(review, candidates=stress.values(), stress_grid=None))
    pd.testing.assert_series_equal(generated.allocations.actual_stake, manual.allocations.actual_stake)
    pd.testing.assert_series_equal(generated.allocations.b, manual.allocations.b)
    assert generated.summary == manual.summary
    assert generated.reviews.available.eq(1).all()   # The tied loss was not used to choose b.
    assert set(generated.reviews.candidate) == {*stress.values(), start.b}
    assert generated.reviews.new_b.eq(stress.bounds()[1]).all()
    assert generated.reviews.candidate_grid.eq('sequential_loss_stress').all()
    assert generated.reviews.stress_b_min.eq(.004).all()
    assert generated.reviews.stress_b_max.eq(stress.bounds()[1]).all()
    assert generated.allocations.at['open', 'b'] == start.b
    assert generated.allocations.at['new', 'review_id'] == generated.reviews.review_id.iloc[0]
    assert pd.isna(generated.allocations.at['open', 'review_id'])
    with pytest.raises(ValueError, match='outside the stress grid'):
        run(rows, UnitImpact(.024), review=review)
    with pytest.raises(ValueError, match='requires compounded'):
        run(rows, UnitImpact(.008, amount_basis='initial_capital'), review=review)


def test_manual_review_dependency_hash_preserves_original_recipe_identity():
    from dataclasses import fields
    from xdiyo_analytics.evaluation.temporal_provenance import dependency_hash

    review = ScaleReview((.004, .008, .016), first_review='2024-02-01', interval_months=1)
    old = {'type': 'ScaleReview', 'parameters': {
        f.name: getattr(review, f.name) for f in fields(review) if f.name != 'stress_grid'
    }}
    assert dependency_hash(review) == dependency_hash(old)
    assert 'candidate_grid' not in run(
        [('a', 0, 1, 2, 2), ('b', 31, 33, 2, 2)], UnitImpact(.008), review=review
    ).reviews


def test_last_window_restarts_shadows_only_and_review_timezone():
    rows = [("a", 0, 1, 2, 2), ("open", 1, 5, 2, 2), ("b", 2, 3, 2, 0), ("c", 4, None, 2, np.nan)]
    cfg = ScaleReview((0.1, 0.2), boundaries=(day(2), day(4)), window="last_window")
    r = run(rows, UnitImpact(0.1), review=cfg)
    record = r.reviews.iloc[-1]
    assert record.eligible == record.available == 1 and record.reserve == 0 and record.cash == 90
    assert r.allocations.loc["open", "b"] == 0.1
    monthly = ScaleReview(
        (0.1,), first_review="2024-01-31 12:00", interval_months=1, timezone="America/New_York"
    )
    assert pd.Timestamp("2024-03-31 16:00Z") in monthly.schedule(day(0), day(130))


def test_skipped_last_window_review_keeps_previous_scale_link():
    cfg = ScaleReview((0.1, 0.2), boundaries=(day(2), day(3)), window="last_window")
    rows = [("win", 0, 1, 2, 2), ("pending", 2, None, 2, np.nan), ("next", 3, None, 2, np.nan)]
    replay = run(rows, UnitImpact(0.1), review=cfg)
    reviews = replay.reviews.groupby("review_at").first()
    assert reviews.at[day(2), "reason"] == "switched"
    assert reviews.at[day(3), "reason"] == "insufficient settled sample"
    assert reviews.review_id.is_unique
    assert replay.allocations.loc[["pending", "next"], "review_id"].eq(reviews.at[day(2), "review_id"]).all()


def test_unfunded_offer_can_pay_a_shadow_while_previous_bets_reserve_cash():
    rows = [
        ("late", 0, 8, 2, 2),
        ("pending", 0, None, 2, np.nan),
        ("winner", 1, 2, 2, 2),
        ("next", 3, 5, 2, 0),
    ]
    cfg = ScaleReview((0.2, 1.0), boundaries=(day(3),))
    replay = run(rows, UnitImpact(1.0), review=cfg)
    assert replay.allocations.loc["winner", "actual_stake"] == 0
    scores = replay.reviews.set_index("candidate")
    assert scores.at[0.2, "funded_settled"] == 1 and scores.at[1.0, "funded_settled"] == 0
    assert scores.at[0.2, "reserve"] == 20 and scores.at[1.0, "reserve"] == 100
    assert (
        replay.allocations.loc["next", "b"] == 0.2 and replay.allocations.loc["next", "actual_stake"] == 0
    )
    changed = run([("late", 0, 8, 2, 0), *rows[1:]], UnitImpact(1.0), review=cfg)
    pd.testing.assert_frame_equal(changed.reviews, replay.reviews)


def test_lower_feasible_tie_wins_and_empty_grid_history_fallback():
    rows = [("loss", 0, 1, 2, 0), ("next", 2, None, 2, np.nan)]
    # Cent rounding makes the two small candidates identical; incumbent breaks the risk constraint.
    review = ScaleReview((0.0003, 0.0001, 1.0), boundaries=(day(2),), max_drawdown=0.1)
    result = run(rows, UnitImpact(1.0), capital=1, review=review)
    assert result.reviews.new_b.eq(0.0001).all()


def test_empty_selection_and_missing_outcomes():
    from xdiyo_analytics.evaluation.staking_recipe import StakingReplay, StakingVariant, read_table

    frame = read_table("example:forecasts.csv").assign(o_H=1.2)
    outcomes = read_table("example:outcomes.csv")
    config = StakingReplay("", "", {"flat": StakingVariant(FixedStake(1, "u"))})
    report = config.run_tables("empty", frame, outcomes)
    summary = report.studies[0].result.tables["bankroll_summary"].iloc[0]
    assert summary.eligible == 0 and summary.ending_wealth == 250
    frame.loc[0, "probability_issued_at"] = "2033-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="after decision_at"):
        select_tickets(frame, SideSelection())


def test_odds_matched_incumbent_and_saved_review_links(tmp_path):
    from xdiyo_analytics.evaluation import InitialScale, StakingReplay, StakingVariant
    from xdiyo_analytics.evaluation.staking_recipe import read_table

    initializer = InitialScale("selected_odds", forecasts_path="example:earlier.csv")
    review = ScaleReview((0.01, 0.02), boundaries=("2023-08-02", "2024-07-01"))
    variant = StakingVariant(UnitImpact(0.008), initial_scale=initializer, review=review)
    config = StakingReplay("", "", {"adaptive": variant})
    forecasts, outcomes = map(read_table, ("example:forecasts.csv", "example:outcomes.csv"))
    tables = config.run_tables("adaptive", forecasts, outcomes).studies[0].result.tables
    initial = tables["initial_calibration"].iloc[0]
    assert initial.new_b not in review.candidates
    reviews = tables["scale_reviews"]
    for _, candidates in reviews.groupby("review_at"):
        assert set(candidates.candidate) == {*review.candidates, initial.new_b}
        assert candidates.review_id.nunique() == 1
    assert reviews.groupby("review_at").review_id.first().is_unique
    destination = tmp_path / "stakes.csv"
    tables["ticket_stakes"].to_csv(destination)
    exported = pd.read_csv(destination, index_col="ticket_id")
    choices = {initial.review_id: initial.new_b, **dict(zip(reviews.review_id, reviews.new_b))}
    for row in exported.itertuples():
        eligible = reviews.loc[reviews.review_at <= pd.Timestamp(row.decision_at)]
        expected_id = initial.review_id if eligible.empty else eligible.iloc[-1].review_id
        assert row.review_id == expected_id
        assert row.b == pytest.approx(choices[expected_id])
        assert row.review_id == tables["allocation_audit"].at[row.Index, "review_id"]
    reordered = config.run_tables("adaptive", forecasts.iloc[::-1], outcomes.iloc[::-1]).studies[0].result
    pd.testing.assert_series_equal(
        tables["ticket_stakes"].review_id.sort_index(), reordered.tables["ticket_stakes"].review_id.sort_index()
    )


def test_forecast_stream_and_refunds():
    f = pd.DataFrame(
        dict(
            event_id=["a", "b", "c", "d"],
            query_id=["q1", "q2", "q3", "q4"],
            decision_at=[day(0)] * 4,
            kickoff_at=[day(1)] * 4,
            p_H=[0.4, 0.34, 0.34, 0.6],
            p_D=[0.2, 0.33, 0.33, 0.2],
            p_A=[0.4, 0.33, 0.33, 0.2],
            o_H=[3, 3, 2, 2],
            o_D=[7, 4, 5, 3],
            o_A=[3, 4, 4, 4],
        )
    )
    offers = select_tickets(f, SideSelection(replace_with_draw=True))
    assert offers.frame.side.to_dict() == {"q1": "H", "q2": "D", "q4": "H"}
    with pytest.raises(ValueError):
        select_tickets(f.assign(quote_at=[day(0), day(0), day(1), day(0)]), SideSelection())
    s = ticket_settlements(
        offers,
        pd.DataFrame(dict(event_id=["a", "b", "d"], outcome=["H", "A", "void"], available_at=[day(2)] * 3)),
    )
    d = sizing_diagnostic(offers, s, samples=30)
    assert d["flat_roi"] == 0.5 and d["unit_impact_roi"] == pytest.approx(5 / 7)
    assert d["refunds"] == 1 and d["binary"] == 2


def test_initial_proxy_fallback_and_model_pooling(tmp_path):
    from xdiyo_analytics.evaluation import InitialScale, StakingReplay, StakingVariant
    from xdiyo_analytics.evaluation.staking_recipe import read_table

    scale = InitialScale(method="odds_only_proxy", proxy_population="Example league 2021/22; equal H/A")
    fixed = UnitImpact(0.1)
    config = StakingReplay("", "", {"flat": StakingVariant(FixedStake(1, "u"))})
    b, audit = scale.choose(fixed, config, SideSelection(), day(3), None)
    assert b == 0.1 and "no earlier archive" in audit.reason.iloc[0]
    file = tmp_path / "proxy.csv"
    pd.DataFrame(dict(odds=[1.5, 3], quote_at=[day(0)] * 2, decision_at=[day(1)] * 2)).to_csv(
        file, index=False
    )
    b, audit = replace(scale, forecasts_path=str(file)).choose(fixed, config, SideSelection(), day(3), None)
    assert b == pytest.approx(0.008) and audit.proxy_population.iloc[0] == scale.proxy_population
    frame = read_table("example:forecasts.csv")
    outcomes = read_table("example:outcomes.csv")
    frame["model_id"] = ["a"] + ["b"] * (len(frame) - 1)
    with pytest.raises(ValueError, match="pool"):
        config.run_tables("separate", frame, outcomes)
    assert len(replace(config, pool_streams=True).run_tables("pooled", frame, outcomes).studies) == 1


def test_outcome_calibration_rejects_in_sample_and_late_training(tmp_path):
    from xdiyo_analytics.evaluation import InitialScale, StakingReplay
    from xdiyo_analytics.evaluation.staking_recipe import read_table

    archive = read_table("example:earlier.csv")
    p = tmp_path / "history.csv"
    cfg = StakingReplay("", "", {})
    fit = InitialScale(
        "selected_outcomes",
        forecasts_path=str(p),
        outcomes_path="example:earlier-results.csv",
        calibration=ScaleReview((0.008, 0.016)),
    )
    for invalid, reason in [
        (archive.assign(prediction_origin="in_sample"), "chronological OOF"),
        (archive.assign(trained_through=archive.decision_at), "before issue"),
    ]:
        invalid.to_csv(p, index=False)
        with pytest.raises(ValueError, match=reason):
            fit.choose(UnitImpact(0.008), cfg, SideSelection(), day(0), None)


def test_development_recipe_rejects_changed_archive(tmp_path):
    from zipfile import ZipFile
    path = tmp_path / "development.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("data/fixtures.js", 'window.E13.fixture={"rows":[]};')
    recipe = json.loads(Path("examples/recipes/staking/euro13-development.json").read_text())
    recipe["replay"]["params"]["forecasts_path"] = str(path)
    with pytest.raises(ValueError, match="pinned development source"):
        run_recipe(recipe)


@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.25])
def test_native_kelly_path_through_replay_recipe(alpha):
    from xdiyo_analytics.evaluation import FractionalKelly, StakingReplay, StakingVariant
    from xdiyo_analytics.evaluation.staking_recipe import read_table

    config = StakingReplay("", "", {"Kelly": StakingVariant(FractionalKelly("u", alpha=alpha))})
    forecasts = read_table("example:forecasts.csv").iloc[:1]
    outcomes = read_table("example:outcomes.csv")
    audit = config.run_tables("Kelly", forecasts, outcomes).studies[0].result.tables["ticket_stakes"]
    expected = 250 * min(0.05, alpha * (0.6 * 2 - 1))
    assert audit.desired_stake.iloc[0] == pytest.approx(expected)
    assert audit.actual_stake.iloc[0] == np.floor(expected / 0.01) * 0.01


@pytest.mark.parametrize("name", examples().keys())
def test_example_recipe_roundtrip(name):
    recipe = examples()[name]
    path = Path("examples/recipes/staking") / (name.lower().replace(" ", "-") + ".json")
    assert validate_recipe(json.loads(path.read_text())) == recipe
    assert "run_recipe" in export_python(recipe)
    assert "prepared.dataset" not in str(export_notebook(recipe))
    report = run_recipe(recipe)
    assert all(s.result.tables["selection_summary"].eligible.iloc[-1] == 7 for s in report.studies)
