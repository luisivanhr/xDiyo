"""Builder feature tests stop at preparation, with no model fits."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from test_ui_workflow import ui_recipe  # noqa: F401

from xdiyo_analytics.features import (
    AppearanceWindow,
    DailyBayesianMeans,
    DecayedTeamHistory,
    GameStateSummary,
    LaggedCUSUM,
    OpponentWalk,
    ProjectedTable,
    RegulationExposure,
    RegulationGoals,
    ScorePoints,
    SeasonalCountContrast,
    TeamSpells,
    evaluate_features,
)
from xdiyo_analytics.features.form import FORM_FEATURES, required_tables
from xdiyo_analytics.ui import catalog_for_ui, prepare_recipe
from xdiyo_analytics.ui.recipe import node, read_recipe


def test_independent_widgets_and_portable_example():
    catalog = catalog_for_ui()
    specs = {entry["id"]: entry for entry in catalog.schema()}
    path = Path(__file__).resolve().parents[2] / "examples/recipes/team-form-features/team-form.json"
    recipe = read_recipe(path)
    assert recipe["native_preprocessing"] is None
    assert recipe["model"]["component"].startswith("sklearn.")
    expressions = recipe["features"]
    assert required_tables(expressions) == {"matches", "statistics", "team_seasons", "incidents"}
    assert required_tables({"test": node("features.RegulationGoals")}) == {"matches"}
    assert required_tables({"test": node("features.Stat")}) == set()
    for op in FORM_FEATURES:
        key = "features." + op.__name__
        assert key in json.dumps(expressions)
        entry = specs[key]
        assert entry["category"] == "feature"
        for field in entry["fields"]:
            assert field["primary"]
            if field["name"] == "source":
                assert "features.RegulationGoals" in field["components"]
            if field["name"] in getattr(op, "choices", {}):
                assert field["choices"] == list(op.choices[field["name"]])
    assert catalog.build(json.loads(json.dumps(expressions))) == catalog.build(expressions)


def test_regular_recipe_and_model_switch(ui_recipe):  # noqa: F811
    source = node("features.RegulationGoals")
    ui_recipe["features"] = {
        "points": node(
            "features.RollingMean", source=node("features.ScorePoints"), window=2, min_periods=1
        ),
        "goals": node("features.AppearanceWindow", source=source),
        "contrast": node("features.SeasonalCountContrast", source=source),
        "flag": node("features.LaggedCUSUM", source=source, scope="league", threshold=2.0),
    }
    ds = prepare_recipe(ui_recipe).dataset
    assert len(ds.X) == 23
    assert ds.X.shape[1] == 6
    assert ds.X["home::points"].iloc[1] == 3
    assert ds.X["away::goals"].iloc[1] == 1
    ui_recipe["model"] = node("sklearn.ensemble.HistGradientBoostingRegressor")
    other = prepare_recipe(ui_recipe).dataset
    pd.testing.assert_frame_equal(other.X, ds.X, check_exact=True)


def _history():
    rows = []
    matches = []
    for i in range(6):
        time = pd.Timestamp("2025-02-01 14:00", tz="UTC") + pd.Timedelta(days=i)
        fixture = dict(
            event_id=2**63 + i + 1,
            competition_id=17,
            season_id=101,
            round=i + 1,
            kickoff_at=time,
            status="finished" if i < 5 else "notstarted",
            is_awarded=False,
        )
        matches.append(dict(fixture, home_id=101, away_id=102, home_score_current=2, away_score_current=1))
        for side, team, other in [("home", 101, 102), ("away", 102, 101)]:
            rows.append(dict(fixture, side=side, team_id=team, opponent_id=other))
    return pd.DataFrame(rows), SimpleNamespace(matches=pd.DataFrame(matches), tables={})


@pytest.mark.parametrize("raw", [RegulationGoals(), RegulationExposure(), ScorePoints()])
def test_current_results_cannot_enter_predictors(raw):
    h, data = _history()
    with pytest.raises(ValueError, match="historical operator"):
        evaluate_features(h, {"bad": raw}, form_data=data)


def test_window_and_regime_handle_delay_and_queued_fixture():
    h, data = _history()
    release = h.kickoff_at.copy()
    release.iloc[:2] += pd.Timedelta(days=2, hours=1)
    expressions = {
        "goals": AppearanceWindow(RegulationGoals(), window=2),
        "flag": LaggedCUSUM(RegulationGoals(), period="day", threshold=3),
    }
    v = evaluate_features(h, expressions, form_data=data, available_at=release)
    assert v["goals"].iloc[:4].isna().all()
    assert v["goals"].iloc[-2:].tolist() == [2, 1]
    assert v["flag"].iloc[::2].tolist() == [0, 0, 0, 1, 1, 1]
    shuffled = h.sample(frac=1, random_state=12)
    other = evaluate_features(
        shuffled, expressions, form_data=data, available_at=release.loc[shuffled.index]
    )
    pd.testing.assert_frame_equal(v, other.loc[v.index], check_exact=True)


def test_validate_parameters():
    with pytest.raises(ValueError):
        GameStateSummary(minimum=5, window=4)
    with pytest.raises(ValueError):
        LaggedCUSUM(RegulationGoals(), scale=0)
    with pytest.raises(ValueError):
        ProjectedTable(field="target")


def test_daily_states_exclude_target_and_pending_results():
    h, data = _history()
    roster = pd.DataFrame(
        dict(competition_id=17, season_id=101, team_id=range(101, 109), movement="retained")
    )
    nodes = {
        "table": ProjectedTable(field="points_form"),
        "attack": DailyBayesianMeans(),
        "memory": DecayedTeamHistory(RegulationGoals()),
        "seen": TeamSpells(),
        "walk": OpponentWalk(RegulationGoals()),
        "contrast": SeasonalCountContrast(RegulationGoals()),
    }

    def evaluate(frame):
        return evaluate_features(frame, nodes, form_data=data, team_seasons=roster)

    reference = evaluate(h)
    assert reference["seen"].iloc[-2:].tolist() == [5, 5]
    shuffled = h.sample(frac=1, random_state=40)
    pd.testing.assert_frame_equal(reference, evaluate(shuffled).loc[h.index], check_exact=True)
    data.matches.loc[2:, "home_score_current"] = 9
    changed = evaluate(h)
    pd.testing.assert_frame_equal(reference.iloc[:6], changed.iloc[:6], check_exact=True)
    assert changed["memory"].iloc[6] != reference["memory"].iloc[6]
    h["result_available_at"] = h.kickoff_at.copy()
    h.loc[:1, "result_available_at"] += pd.Timedelta(days=2, hours=1)
    delayed = evaluate(h)
    assert delayed["seen"].iloc[::2].tolist() == [0, 0, 1, 3, 4, 5]
    assert delayed["memory"].iloc[2] == 0


def test_game_state_uses_verified_minutes_and_consistent_shot_aliases():
    h, data = _history()
    event = int(h.event_id.iloc[0])
    timeline = [
        dict(incidentType="goal", id=10, isHome=True, time=10, homeScore=1, awayScore=0),
        dict(incidentType="period", text="HT", time=45, homeScore=1, awayScore=0),
        dict(incidentType="goal", id=11, isHome=False, time=50, homeScore=1, awayScore=1),
        dict(incidentType="goal", id=12, isHome=True, time=70, homeScore=2, awayScore=1),
        dict(incidentType="period", text="FT", time=90, homeScore=2, awayScore=1),
    ]
    data.tables["incidents"] = pd.DataFrame(
        [
            dict(
                event_id=event,
                source_key="sofascore|timeline",
                source_order=len(timeline) - i,
                incident_type=row["incidentType"],
                incident_class="",
                source_item_json=json.dumps(row),
            )
            for i, row in enumerate(timeline)
        ]
    )
    shots = pd.DataFrame(
        [
            dict(
                event_id=event,
                source_key="sofascore|stats",
                period="ALL",
                key="totalShotsOnGoal",
                side=side,
                team_id=team,
                value=value,
            )
            for side, team, value in [("home", 101, 12), ("away", 102, 7), ("home", 101, 12)]
        ]
    )
    data.tables["statistics"] = shots
    expr = {
        "lead": GameStateSummary(window=1, minimum=1),
        "shots": GameStateSummary(field="attempts", window=1, minimum=1),
    }
    result = evaluate_features(h, expr, form_data=data)
    assert result["shots"].iloc[2:4].tolist() == [12, 7]
    assert result["lead"].iloc[2:4].tolist() == pytest.approx([60 / 90, 0])
    assert result.iloc[4:].isna().all().all()
    shots.loc[2, "value"] = 42
    with pytest.raises(ValueError, match="Conflicting full-time aliases"):
        evaluate_features(h, expr, form_data=data)

def test_form_default_applies_inside_reducers_and_honors_explicit_later_bounds():
    from xdiyo_analytics.features import RollingMean

    h, data = _history()
    h.loc[:1, "kickoff_at"] += pd.Timedelta(hours=9, minutes=30)
    data.matches.loc[0, "kickoff_at"] = h.kickoff_at.iloc[0]
    features = {"mean": RollingMean(RegulationGoals(), window=2, min_periods=1)}
    def read(**options):
        return evaluate_features(h, features, form_data=data,
                                 cutoffs=h.kickoff_at.dt.floor("D"), **options)["mean"]
    assert read().iloc[2:4].isna().all()
    assert read(result_delay_minutes=30).iloc[2:4].tolist() == [2, 1]
    later = h.kickoff_at + pd.Timedelta(hours=4)
    assert read(result_delay_minutes=0, available_at=later).iloc[2:4].isna().all()


def test_regular_builder_accepts_a_custom_result_delay(ui_recipe):  # noqa: F811
    ui_recipe["features"] = {
        "prior": node("features.AppearanceWindow", source=node("features.RegulationGoals"))
    }
    baseline = prepare_recipe(ui_recipe).dataset.X
    ui_recipe.setdefault("feature_options", {})["result_delay_minutes"] = 60 * 24 * 365
    delayed = prepare_recipe(ui_recipe).dataset.X
    assert delayed.isna().sum().sum() > baseline.isna().sum().sum()
