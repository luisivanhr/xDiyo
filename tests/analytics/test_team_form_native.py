"""Native-only recipe checks. No research snapshot or CUDA device required."""

import json
import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.data import IncompleteTimeline
from xdiyo_analytics.data import regulation_exposure as exposure
from xdiyo_analytics.features import game_state_summary
from xdiyo_analytics.neural import TeamFormHistory
from xdiyo_analytics.neural.form_data import data_options
from xdiyo_analytics.neural.form_native import _form_fields, _windows
from xdiyo_analytics.neural.form_sources import DAY, _fill, overlay_options
from xdiyo_analytics.ratings import daily_bayesian_means
from xdiyo_analytics.ratings.bayesian_core import BayesianParameters
from xdiyo_analytics.ui import catalog_for_ui
from xdiyo_analytics.ui.recipe import _preparation_settings

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/recipes/nn-architectures"


def test_shipping_menu_matches_builder_and_has_no_array_dependency():
    generator = runpy.run_path(str(EXAMPLES / "build.py"))
    specs = dict(generator["recipes"](EXAMPLES))
    assert len(specs) == 19
    assert set(specs) == {p.name for p in EXAMPLES.glob("NN_native_*.json")}
    catalog = catalog_for_ui()
    for name, recipe in specs.items():
        assert json.loads((EXAMPLES / name).read_bytes()) == recipe
        split = catalog.build(recipe["split"])
        assert recipe["data"] == data_options(split.population)
        assert set(recipe["data"]["tables"]) == {"matches", "statistics", "incidents", "team_seasons"}
        assert recipe["statistics_overlay"] == (overlay_options() if split.population == 48 else None)
        assert catalog.build(recipe["native_preprocessing"]) == TeamFormHistory()
        assert (
            recipe["native_preprocessing"]["params"]["ratings"]["component"] == "ratings.BayesianParameters"
        )
        assert not any(
            t in json.dumps(recipe).lower() for t in (".npz", "prepared_v2", "fixed-refit", "archive.zip")
        )
    # Training-only changes can reuse the panel. Feature changes cannot.
    base = next(iter(specs.values()))
    other = deepcopy(base)
    other["native_preprocessing"]["params"]["appearance_window"] = 15
    assert _preparation_settings(base, catalog) != _preparation_settings(other, catalog)
    other = deepcopy(base)
    other["native_preprocessing"]["params"]["ratings"]["params"]["team_discount"] = 0.9
    assert _preparation_settings(base, catalog) != _preparation_settings(other, catalog)
    other["native_preprocessing"]["params"]["query"] = "kickoff"
    with pytest.raises(ValueError, match="query"):
        catalog.build(other["model"]).validate_recipe(other)


@pytest.mark.parametrize("size,minimum", [(0, 0), (10, 11), (61, 10), (True, 1), (20, 1.5)])
def test_window_guard(size, minimum):
    with pytest.raises(ValueError, match="minimum_context"):
        TeamFormHistory(appearance_window=size, minimum_context=minimum)


def test_time_leading_and_down_use_regulation_and_net_red_cards():
    rows = [
        (1, dict(incidentType="goal", id=1, time=45, addedTime=2, isHome=True, homeScore=1, awayScore=0)),
        (2, dict(incidentType="period", text="HT", time=45, homeScore=1, awayScore=0)),
        (
            3,
            dict(
                incidentType="card",
                incidentClass="red",
                rescinded=False,
                time=55,
                player={"id": 5},
                isHome=False,
            ),
        ),
        (4, dict(incidentType="goal", id=2, time=72, isHome=False, homeScore=1, awayScore=1)),
        (
            5,
            dict(
                incidentType="card",
                incidentClass="yellowRed",
                rescinded=False,
                time=80,
                player={"id": 8},
                isHome=True,
            ),
        ),
        (6, dict(incidentType="period", text="FT", time=90, homeScore=1, awayScore=1)),
    ]
    assert exposure(rows[::-1], [1, 1], [1, 1]) == [[27, 0], [0, 25]]
    with pytest.raises(IncompleteTimeline):
        exposure(rows, [1, 0], [1, 1])
    with pytest.raises(IncompleteTimeline):
        exposure(rows, [1, 1], [0, 1])
    with pytest.raises(IncompleteTimeline):
        exposure(rows[:-1], [1, 1])


def test_history_omits_same_day_and_keeps_missing_slots():
    d = dict(
        teams=np.array([[1, 2], [2, 1], [1, 2], [2, 1]]),
        league=np.ones(4, int),
        issue=np.array([1, 3, 2, 4]) * DAY,
        kick=np.array([1, 3, 2, 4]) * DAY + 2,
        event=np.arange(4),
        goals=np.zeros((4, 2)),
    )
    d["release"] = d["kick"] + 120 * 60_000_000_000
    slots = _windows(d, width=2).positions
    np.testing.assert_array_equal(slots[2], [5, 1])
    np.testing.assert_array_equal(slots[7], [3, 4])
    raw = {
        name: np.ones((4, 2))
        for name in (
            "finalThirdEntries",
            "totalShotsInsideBox",
            "passes",
            "accuratePasses",
            "accurateLongBalls__total",
            "accurateCross__total",
            "bigChanceCreated",
            "totalShotsOnGoal",
            "shotsOnGoal",
            "cornerKicks",
        )
    }
    raw["ballPossession"] = np.array([[60, 40], [55, 45], [0, 0], [30, 70]])
    raw["finalThirdEntries"][2, 1] = np.nan

    def build():
        return _form_fields(
            d, raw, np.zeros((4, 2)), np.ones((4, 2, 2)), np.zeros((4, 2, 9)), _windows(d, 2)
        )

    initial = build()
    assert initial["p"][1, 0, 0] == 0.40
    assert initial["access"][1, 0, 0] == 1
    assert initial["signals"]["counts"][1, 0, 0] == 1
    raw["finalThirdEntries"][1] = 100
    changed = build()
    np.testing.assert_array_equal(initial["access"][:3], changed["access"][:3])
    assert changed["access"][3, 0, 0] == 100
    d["issue"][-1] = 3 * DAY
    np.testing.assert_array_equal(_windows(d, width=2).positions[7], [4, 0])


def test_context_is_prior_and_requires_valid_incidents_and_attempts():
    d = dict(
        teams=np.tile([1, 2], (4, 1)),
        kick=np.arange(4) * DAY + 1,
        league=np.ones(4, int),
        raw=np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
    )
    d.update(event=np.arange(4), issue=np.arange(4) * DAY)
    d["release"] = d["kick"] + 120 * 60_000_000_000
    windows = _windows(d, 3)
    minutes = np.zeros((4, 2, 2))
    minutes[1] = -1
    attempts = np.ones((4, 2))
    out, support = game_state_summary(windows, d["raw"], attempts, minutes, 2)
    np.testing.assert_array_equal(support, [False, False, False, True])
    np.testing.assert_array_equal(out[3, :, :2], [[3, 4], [4, 3]])
    attempts[2, 0] = np.nan
    assert not game_state_summary(windows, d["raw"], attempts, minutes, 2)[1].any()


def test_native_rating_state_updates_after_all_daily_queries():
    d = dict(
        membership=np.array([[0, t, 1, 0] for t in range(1, 5)]),
        member_year=np.full(4, 2020),
        year=np.full(3, 2020),
        issue=np.array([0, 0, DAY]),
        league=np.ones(3, int),
        kick=np.array([5, 10, DAY + 1]),
        teams=np.array([[1, 2], [3, 4], [1, 3]]),
        goals=np.array([[1, 0], [1, 1], [0, 0]]),
    )
    d.pop("issue")
    first = daily_bayesian_means(**d, parameters=BayesianParameters())
    d["goals"][0] = [0, 6]
    changed = daily_bayesian_means(**d, parameters=BayesianParameters())
    np.testing.assert_array_equal(first[:2], changed[:2])
    assert not np.array_equal(first[2], changed[2])


def test_statistics_overlay_only_fills_missing_expansion_observations(monkeypatch):
    from xdiyo_analytics.data import statistics_overlay

    matches = pd.DataFrame(
        dict(
            competition_id=[1, 2],
            season_id=[8, 9],
            event_id=[40, 41],
            league=[1, 20],
            home_id=[5, 7],
            away_id=[6, 8],
        )
    )
    cells = [
        dict(
            competition_id=c,
            season_id=s,
            event_id=e,
            team_id=t,
            period="ALL",
            key="cornerKicks",
            value=7,
            source_ref="test",
        )
        for c, s, e, t in [(1, 8, 40, 5), (2, 9, 41, 7), (2, 9, 41, 8)]
    ]

    def release(*args, **kwargs):
        return "test", "hash", [({"keys": ["cornerKicks"]}, "\n".join(map(json.dumps, cells)).encode())]

    monkeypatch.setattr(statistics_overlay, "_read_release", release)
    graph = np.full((2, 2, 3), np.nan)
    graph[1, 0, 2] = 0
    _fill(matches, graph, overlay_options())
    assert np.isnan(graph[0, 0, 2])
    np.testing.assert_array_equal(graph[1, :, 2], [0, 7])
    cells[2]["team_id"] = 100
    with pytest.raises(ValueError, match="backfill"):
        _fill(matches, graph, overlay_options())
