import numpy as np
import pandas as pd
import pytest

from examples.verify_first_xgb_zoo import (
    PRICES,
    check_order,
    check_probabilities,
    compare_inputs,
    forecast_comparison,
    same_keys,
    ticket_selections,
)


def test_input_receipt_distinguishes_float32_differences_and_missing_positions(
    tmp_path,
):
    keys = pd.DataFrame(
        {
            "competition_id": [1, 1],
            "season_id": [2, 2],
            "event_id": [3, 4],
            "query_at": pd.date_range("2024-08-01", periods=2, tz="UTC"),
        }
    )
    folder = tmp_path / "features"
    folder.mkdir()
    (tmp_path / "calendar").mkdir()
    keys.to_parquet(tmp_path / "calendar/fixture-query-calendar.parquet", index=False)
    original = pd.DataFrame({"x": [1.0, np.nan]})
    original.to_parquet(folder / "compact-base-X.parquet", index=False)
    for name in (
        "frozen-bayesian-core",
        "geometry-and-rolling-penetration",
        "possession-rolling",
        "scoring-low-bin",
        "scoring-terciles",
        "scoring-historical-diagnostics",
    ):
        keys.iloc[::-1].to_parquet(folder / (name + ".parquet"), index=False)
    args = tmp_path, keys.assign(feature_eligible=True)
    recipe = [{"catalogue_id": "example", "columns": ["x"]}]
    for values, unequal, missing in (
        ([1 + 1e-12, np.nan], 0, 0),
        ([1.01, np.nan], 1, 0),
        ([1.0, 0.0], 1, 1),
        ([np.nan, 1.0], 2, 2),
    ):
        row = compare_inputs(*args, pd.DataFrame({"x": values}), recipe).iloc[0]
        assert (row.unequal_float32, row.missingness_differences) == (unequal, missing)


def book(n):
    return pd.DataFrame(np.full((n, 3), 3.0), columns=PRICES).assign(
        schedule_exception=False
    )


def test_absolute_probability_gate_and_exact_diagnostics():
    archived = np.array([[0.5, 0.30, 0.20]] * 3)
    native = archived.copy()
    for row, diff in [(1, 1.99e-7), (2, 2.01e-7)]:
        native[row, :2] += [diff, -diff]
    result = forecast_comparison(native, archived, book(3))
    assert result["exact_rows"] == 1
    assert result["outside_atol"] == 1
    assert result["max_abs"] == pytest.approx(2.01e-7)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="probabilities"):
            check_probabilities(np.array([[bad, 0.30, 0.20]]))


def test_tolerance_does_not_mask_pick_or_ticket_flips():
    archived = np.array([[0.40, 0.20, 0.40], [0.45, 0.25, 0.30]])
    native = archived + [[-1e-8, 0, 1e-8], [0, -1e-8, 1e-8]]
    prices = book(2)
    prices.loc[1, "schedule_exception"] = True
    r = forecast_comparison(native, archived, prices)
    assert r["outside_atol"] == 0 and r["pick_flips"] == 1
    assert r["priced_rows"] == r["extra_priced_rows"] == 1
    assert r["ticket_flips"] > 0 and r["extra_ticket_flips"] == 2
    prices.loc[:, "o_D"] = np.nan
    r = forecast_comparison(native, archived, prices)
    assert r["priced_rows"] == r["extra_priced_rows"] == 0 and r["pick_flips"] == 1


def test_veto_equality_replacement_and_strict_ev():
    # Home wins H/A ties. Draw replacement requires an eligible H/A ticket first.
    p = np.array([[0.35, 0.30, 0.35], [0.5, 0.30, 0.20], [0.5, 0.25, 0.25]])
    odds = np.array([[3.0, 4.0, 4.0], [2.0, 4.0, 9.0], [3.0, 4.0, 9.0]])
    tickets = list(ticket_selections(p, odds))
    assert len(tickets) == 23
    np.testing.assert_equal(tickets[0], [0, -1, 0])
    np.testing.assert_equal(tickets[-2], [-1, -1, 0])
    np.testing.assert_equal(tickets[-1], [1, -1, 0])


def test_fixture_query_identity_and_ordered_features():
    idx = pd.MultiIndex.from_tuples([(5, 1), (5, 2)])
    same_keys(idx[::-1], idx, "fixture")
    for other in (idx[[0, 0]], idx[:1], pd.MultiIndex.from_tuples([(5, 2), (5, 3)])):
        with pytest.raises(ValueError, match="keys"):
            same_keys(other, idx, "fixture")
    for columns in (["b", "a"], ["a", "a"], ["a"]):
        with pytest.raises(ValueError, match="order"):
            check_order(pd.DataFrame(columns=columns), ["a", "b"])
