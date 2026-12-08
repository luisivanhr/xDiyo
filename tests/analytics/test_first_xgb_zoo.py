import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from xdiyo_analytics.zoo.booster import ZooBooster
from xdiyo_analytics.zoo.history import CELLS, DEPTH, peaks, releases
from xdiyo_analytics.zoo.scoring import scoring
from xdiyo_analytics.zoo.sources import grids


def test_load_and_roundtrip_catalogue_and_reject_mutations():
    from xdiyo_analytics.ui.recipe import catalog_for_ui, read_recipe, validate_recipe

    files = sorted(
        (Path(__file__).resolve().parents[2] / "examples/recipes/first-xgb-zoo").glob(
            "*.json"
        )
    )
    assert len(files) == 20
    catalog = catalog_for_ui()
    for path in files:
        recipe = read_recipe(path)
        assert recipe == json.loads(path.read_text("utf8"))
        marker = catalog.build(recipe["features"]["first_xgb_zoo"])
        contract = recipe["config"]["first_xgb_zoo"]
        assert marker.catalogue_id == contract["catalogue_id"]
        contract["folds"][0]["num_boost_round"] += 1
        with pytest.raises(ValueError, match="modified"):
            validate_recipe(recipe)


def test_grid_identity_orientation_and_missing():
    ids = pd.DataFrame({"slot": [0, 1, 2], "event_id": [1, 1, 2], "team_id": [3, 4, 3]})
    p = pd.DataFrame(
        {
            "event_id": [1, 1, 1, 2],
            "team_id": [3, 4, 3, 3],
            "kind": ["player", "player", "player", "goalkeeper"],
            "point_order": [0, 0, 0, 0],
            "x": [93.3] * 4,
            "y": [61.3] * 4,
        }
    )
    mass, _ = grids(p, ids)
    np.testing.assert_equal(mass[0], mass[1])
    assert mass[0].sum() == 1 and mass[2].sum() == 0
    location = mass[0] @ CELLS
    assert location[0] != 93.3 / 100 and mass[0] @ DEPTH > 0
    np.testing.assert_allclose(peaks(mass[0])[0, :2], location)
    assert np.isnan(peaks(mass[0])[1:]).all()
    p.loc[2, "x"] = 91
    with pytest.raises(ValueError, match="Conflicting"):
        grids(p, ids)


def test_strict_release_and_frozen_bin_equality():
    clock = pd.date_range("2020-08-01", periods=5, tz="UTC")
    m = pd.DataFrame(
        {
            "query_at": clock,
            "result_available_at": clock + pd.Timedelta(days=1),
            "home_id": 1,
            "away_id": 2,
            "competition_id": 3,
            "sporting_outcome_valid": True,
            "home_goals": [2, 2, 2, 4, 99],
            "away_goals": 0,
        }
    )
    assert [rows.tolist() for _, rows in releases(m)] == [[], [], [0], [1], [2]]
    raw = np.ones((5, 2))
    expected = np.ones((5, 2))
    out = scoring(m, raw, expected)
    assert np.isnan(out.loc[3, "home_goals_low"])
    # The two released sides have a pooled mean of one goal.
    assert out.loc[4, "home_goals_low"] == (2 + 5 * 1) / 6
    assert np.isnan(out.loc[4, "home_resid_high"])
    raw[-1] = 100
    pd.testing.assert_frame_equal(out, scoring(m, raw, expected))


def test_fit_only_median_and_native_missingness():
    x = pd.DataFrame(
        {
            "absent": [np.nan] * 3,
            "value": [2.0, 4.0, 100.0],
            "map": [5.0, np.nan, np.nan],
        }
    )
    model = ZooBooster(
        {"columns": list(x), "median_impute_columns": ["value", "absent"]}
    )
    model.imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(
        x.loc[:1, ["value", "absent"]]
    )
    x.loc[2, "value"] = np.nan
    matrix = model.matrix(x)
    np.testing.assert_equal(matrix[2], [0, 3, np.nan])
    assert matrix.dtype == np.float32 and matrix.flags.c_contiguous
    with pytest.raises(ValueError, match="order"):
        model.matrix(x[x.columns[::-1]])


def test_late_previous_season_result_keeps_schedule_only_anchors():
    from xdiyo_analytics.zoo.opening import suffix_with_schedule

    frontier = pd.Timestamp("2020-08-01", tz="UTC")
    warm = pd.DataFrame(
        {
            "event_id": [1, 2],
            "competition_id": [3, 3],
            "season_id": [18, 19],
            "goals_for": [3, 2],
            "goals_against": [1, 0],
            "status": "finished",
            "release": [frontier, frontier],
        }
    )
    late = warm.iloc[[1]].assign(event_id=3, release=frontier + pd.Timedelta(days=1))
    joined = suffix_with_schedule(warm, late, frontier).set_index("event_id")
    assert list(joined.index) == [2, 3]
    assert joined.loc[2, ["goals_for", "goals_against", "release"]].isna().all()
    assert joined.loc[2, "status"] == "scheduled"
    assert joined.loc[3, "status"] == "finished" and joined.loc[3, "goals_for"] == 2
    with pytest.raises(ValueError, match="suffix release"):
        suffix_with_schedule(warm, late.assign(release=frontier), frontier)


def test_retune_uses_inner_rows_and_tie_breaks():
    from types import SimpleNamespace

    xgb = pytest.importorskip("xgboost")
    x = pd.DataFrame({"constant": [1.0] * 18}, index=np.arange(10, 28))
    y = pd.DataFrame({"hda": list("HDA") * 6}, index=x.index)
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "nthread": 1,
    }
    receipt = {
        "test_season": "s",
        "train_rows": 18,
        "booster_params": params,
        "num_boost_round": 2,
    }
    contract = {
        "xgboost": xgb.__version__,
        "folds": [receipt],
        "columns": list(x),
        "median_impute_columns": list(x),
        "tuning": {
            "num_boost_round_checkpoints": [1, 2],
            "grid": [{"max_depth": 1}, {"max_depth": 2}],
        },
    }
    model = ZooBooster(contract, retune=True)
    model.fit(
        SimpleNamespace(
            X=x,
            y=y,
            fold_metadata={
                "test_season": "s",
                "inner_train": x.index[:9],
                "validation": x.index[9:],
            },
        )
    )
    assert (
        model.selection_["grid_index"] == 0 and model.selection_["num_boost_round"] == 1
    )
    np.testing.assert_allclose(
        model.predict(SimpleNamespace(X=x))["predict_proba"], 1 / 3
    )
