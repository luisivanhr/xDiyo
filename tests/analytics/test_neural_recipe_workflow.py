"""No network, live fixtures or optional PyTorch installation required."""

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.datasets import ModelDataset
from xdiyo_analytics.experiments.football import PreparedExperiment
from xdiyo_analytics.neural import (
    HeatmapCNNModel, PreparedRecipeModel, RecipeModel, TeamFormHistory, TeamFormModel, TeamFormWindows,
)
from xdiyo_analytics.neural.form_data import _check_calendar, _plan
from xdiyo_analytics.data import regulation_scores
from xdiyo_analytics.graphs import decayed_team_history
from xdiyo_analytics.neural.form_signals import inner_windows
from xdiyo_analytics.features import lagged_cusum as alarm
from xdiyo_analytics.splits import Fold, SplitPlan
from xdiyo_analytics.ui import catalog_for_ui, default_recipe, prepare_recipe, run_recipe
from xdiyo_analytics.ui.recipe import ModelFactory, _grid_candidates, _preparation_settings, node
from xdiyo_analytics.ui.server import BuilderState


class ExampleAdapter:
    """Only a contract double. It should never reach training in these tests."""

    def fit(self, context):
        raise AssertionError("Should fail before fitting.")

    def predict(self, context):
        raise AssertionError("Should fail before prediction.")


@dataclass(frozen=True)
class ExampleModel(RecipeModel):
    width: int = 2

    def build(self):
        return ExampleAdapter()


@dataclass(frozen=True)
class ExampleSequenceModel(PreparedRecipeModel):
    history: int = 2
    width: int = 8

    def build(self):
        return ExampleAdapter()

    def preparation_key(self, recipe):
        return {"history": self.history}

    def prepare_recipe(self, recipe, *, catalog, prediction, preparation_state):
        x = pd.DataFrame({"history": [0, self.history, self.history]})
        meta = pd.DataFrame({"event_id": [10, 11, 12]})
        dataset = ModelDataset(x, pd.DataFrame({"y": [0, 1, 0]}), meta, "match",
                               ("event_id",), ("event_id",), "home")
        if prediction:
            return meta, dataset, {"state": preparation_state}
        test = np.array([2])
        plan = SplitPlan([Fold(np.arange(2), test, test)], 3, np.arange(3))
        return PreparedExperiment(dataset, plan)


@pytest.fixture(scope="module")
def catalog():
    c = catalog_for_ui()
    c.register("local.Declaration", ExampleModel, category="model")
    c.register("local.Sequence", ExampleSequenceModel, category="model")
    return c


def configuration(catalog, declaration):
    recipe = default_recipe()
    recipe.update(model=catalog.encode(declaration), preprocessors=[], post_reporters={})
    return json.loads(json.dumps(recipe))


def test_registered_models_create_fresh_adapters(catalog):
    recipe = configuration(catalog, ExampleModel(12))
    factory = ModelFactory(recipe, catalog)
    assert isinstance(factory(), ExampleAdapter)
    assert factory() is not factory()
    assert catalog.build(recipe["model"]) == ExampleModel(12)
    with pytest.raises(ValueError, match="Unknown registered component"):
        ModelFactory(dict(recipe, model=node("unregistered.module.Model")), catalog)()
    for wrapper, value in {"adapter": {}, "preprocessors": [{}], "target_transformer": {}}.items():
        with pytest.raises(ValueError, match="disable top-level"):
            ModelFactory({**recipe, wrapper: value}, catalog)()
    assert isinstance(HeatmapCNNModel(), RecipeModel)
    assert ModelFactory(configuration(catalog, HeatmapCNNModel()), catalog)() is not None


def test_custom_preparation_keys_and_prediction_contract(catalog):
    recipe = configuration(catalog, ExampleSequenceModel())
    schema = {s["id"]: s for s in catalog.schema()}
    assert schema["local.Sequence"]["prepares_data"]
    assert schema["neural.TeamFormModel"]["training_parameters"] == ["starts", "cuda_graphs"]
    assert schema["neural.TeamFormModel"]["replay_only"]
    assert not schema["local.Sequence"].get("replay_only")
    assert not schema["local.Declaration"].get("prepares_data")
    prepared = prepare_recipe(recipe, catalog=catalog)
    assert prepared.dataset.X.history.tolist() == [0, 2, 2]
    assert prepared.config["recipe"] == recipe
    assert prepared.config["recipe"] is not recipe
    saved = {"state": 7}
    _, dataset, context = prepare_recipe(recipe, catalog=catalog, prediction=True, preparation_state=saved)
    assert dataset.X.equals(prepared.dataset.X) and context["state"] == saved
    grid = {"grid": {"width": [8, 16]}}
    assert len(_grid_candidates(recipe, grid, catalog, {})) == 2
    with pytest.raises(ValueError, match="changes prepared model inputs"):
        _grid_candidates(recipe, {"grid": {"history": [3]}}, catalog, {})
    recipe["model"]["params"]["history"] = 3
    with pytest.raises(ValueError, match="Prepared recipe inputs changed"):
        run_recipe(recipe, prepared=prepared, catalog=catalog)


@pytest.fixture(scope="module")
def generator():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] /
                              "examples/recipes/nn-architectures/build.py"))


def test_native_menu_is_portable_and_safe_to_regenerate(generator, tmp_path, catalog):
    files = generator["write_recipes"](tmp_path)
    assert len(files) == len(set(files)) == 19
    assert files == generator["write_recipes"](tmp_path)
    server = BuilderState(tmp_path, catalog)
    try:
        for (architecture, train, score), path in zip(generator["CASES"], files, strict=True):
            recipe = json.loads(path.read_text(encoding="utf8"))
            model, split = catalog.build(recipe["model"]), catalog.build(recipe["split"])
            assert model.key == architecture and model.starts == 3
            assert (split.population, split.scoring) == (train, score)
            assert recipe["execution"]["params"]["device"] == "cuda"
            assert "npz" not in json.dumps(recipe)
            assert "prepared_v2" not in json.dumps(recipe)
            assert catalog.build(recipe["native_preprocessing"])==TeamFormHistory()
            resolved=server.recipe_paths(recipe)
            assert Path(resolved["data"]["data_root"])==tmp_path / "data/xDiyo_data"
            if train==48:
                assert Path(resolved["statistics_overlay"]["manifest_path"])==tmp_path / recipe["statistics_overlay"]["manifest_path"]
            assert server.dispatch("open", {"file": path.name})["recipe"] == recipe
    finally:
        server.executor.shutdown()
    files[-1].write_text('{"edited": true}', encoding="utf8")
    with pytest.raises(FileExistsError):
        generator["write_recipes"](tmp_path)
    assert json.loads(files[-1].read_bytes()) == {"edited": True}


def test_historical_model_guardrails(generator, catalog):
    recipe = generator["build_recipe"]("ext", 48, 13, data={})
    model = catalog.build(recipe["model"])
    assert model == TeamFormModel("S48 + 30 Extra updates", 3)
    assert catalog.encode(model) == recipe["model"]
    model.validate_recipe(recipe)
    with pytest.raises(ValueError, match="historical evaluation"):
        prepare_recipe(recipe, catalog=catalog, prediction=True)
    with pytest.raises(ValueError, match="CUDA"):
        model.build().configure_device("cpu")
    with pytest.raises(ValueError, match="CUDA"):
        model.validate_recipe(dict(recipe, execution=node("training.ExecutionPolicy", device="cpu")))
    with pytest.raises(ValueError, match="features"):
        model.validate_recipe(dict(recipe, features={"x": node("features.IsHome")}))
    with pytest.raises(ValueError, match="cannot train"):
        TeamFormModel("J13").validate_recipe(recipe)
    with pytest.raises(ValueError, match="does not include"):
        TeamFormWindows("Euro 13", "All 48")
    for value in (True, -1, 0, 4, 1.0):
        with pytest.raises(ValueError, match="starts"):
            TeamFormModel(starts=value)
    modified = deepcopy(recipe)
    modified["model"]["params"]["starts"] = 1
    key = _preparation_settings(recipe, catalog)
    assert key == _preparation_settings(modified, catalog)
    modified["split"]["params"]["score"] = "All 48"
    assert key != _preparation_settings(modified, catalog)


def test_fixed_replay_reports_without_deployment(generator, catalog, tmp_path):
    recipe = generator["build_recipe"]("direct", 13, 13, data={"data_root": "data"})
    model = catalog.build(recipe["model"])
    assert catalog.replay_only(recipe["model"])
    assert not catalog.replay_only(catalog.encode(ExampleSequenceModel()))
    for key in ("checkpoint", "search", "refit"):
        with pytest.raises(ValueError, match=key):
            model.validate_recipe(dict(recipe, **{key: {}}))
    with pytest.raises(ValueError, match="tables only"):
        model.validate_recipe(dict(recipe, artifact_export=node("experiments.ArtifactExport")))
    tables = node("experiments.ArtifactExport", save_models=False, verify_reload=False)
    model.validate_recipe(dict(recipe, artifact_export=tables))
    server = BuilderState(tmp_path, catalog)
    try:
        # Missing inputs should be reported without trying to fit on the GPU.
        job = server.start("run", recipe)
        server.jobs[job["id"]]["future"].result(timeout=30)
        status = server.dispatch("job", job)
        assert status["replay_only"] and "native" in status["message"]
        with pytest.raises(ValueError, match="results and reports"):
            server.dispatch("save_model", job)
    finally:
        server.executor.shutdown()


def test_shared_calendar_keeps_warmup_out_of_all_training_targets():
    days = np.array(["2017-07-27", "2017-07-28", "2022-05-29", "2022-05-30",
                     "2023-06-05", "2024-06-03", "2025-06-02", "2026-05-31"],
                    dtype="datetime64[D]").astype(int)
    panel = dict(days=days, kick=days, release=(days + 1) * 86_400_000_000_000, league=np.ones(len(days)))
    for i in range(4):
        panel[f"dev{i}_tr"] = [1, 3+i]
        panel[f"dev{i}_te"] = [3+i, 4+i if i < 3 else 8]
    _check_calendar(panel)
    for i, fold in enumerate(_plan(panel, TeamFormWindows(), None).folds):
        assert fold.metadata["train_start"] == "2017-07-28"
        assert fold.metadata["timezone"] == "UTC"
        assert fold.metadata["window"] == i
        assert 0 not in fold.train
    panel["dev1_tr"] = [0, 4]
    with pytest.raises(ValueError, match="calendar"):
        _check_calendar(panel)


def test_score_subset_keeps_training_and_issued_rows():
    panel = dict(league=np.array([1, 2, 14, 3, 1, 47]), days=np.arange(6), kick=np.arange(6), release=np.arange(6),
                 dev0_tr=[0, 2], dev0_te=[2, 6])
    all48, euro = [_plan(panel, TeamFormWindows("All 48", score), [0]).folds[0]
                   for score in ("All 48", "Euro 13")]
    np.testing.assert_array_equal(all48.train, euro.train)
    np.testing.assert_array_equal(all48.test, euro.test)
    np.testing.assert_array_equal(all48.score, [2, 3, 4, 5])
    np.testing.assert_array_equal(euro.score, [3, 4])
    for ids in ([], [0, 0], [-1], [True], [4]):
        with pytest.raises(ValueError, match="fold"):
            _plan(panel, TeamFormWindows(), ids)
    panel["days"][1] = panel["days"][2]
    with pytest.raises(ValueError, match="before"):
        _plan(panel, TeamFormWindows(), [0])


def test_regulation_shootouts():
    f = pd.DataFrame({"status_code": [100, 120]})
    for side, goals, penalties in (("home", 2, 4), ("away", 1, 5)):
        for field in ("extra1", "extra2", "overtime"):
            f[side + "_score_" + field] = np.nan
        f[side + "_score_penalties"] = [np.nan, penalties]
        f[side + "_score_current"] = [goals, 1 + penalties]
        f[side + "_score_period1"] = [goals, 1]
        f[side + "_score_period2"] = 0
    np.testing.assert_array_equal(regulation_scores(f), [[2, 1], [1, 1]])
    f.loc[1, "home_score_period2"] = 1
    with pytest.raises(ValueError, match="disagree"):
        regulation_scores(f)


def test_history_and_residuals_are_pregame_only():
    # Storage order is deliberately different from kickoff order.
    day = 86_400_000_000_000
    days = np.array([1, 3, 2])
    panel = dict(n=2, days=days, admission=(days + 1) * day, kick=days * day + 1, teams=np.tile([0, 1], (3, 1)),
                 membership=np.array([[1, 0, 1, 0], [1, 1, 1, 0]]), step=np.ones(6, int))
    values = np.ones((6, 13))
    original = decayed_team_history(panel, values)[0]
    values[4:] *= 10  # second chronological match
    changed = decayed_team_history(panel, values)[0]
    np.testing.assert_array_equal(original[[0, 2]], changed[[0, 2]])
    assert (original[0] == 0).all() and (changed[1] > original[1]).all()
    days = np.repeat(np.arange(24), 2)
    blocks = list(inner_windows(days, np.arange(len(days)), (days + 1) * day))
    assert len(blocks) == 4
    for train, held in blocks:
        assert days[train].max() < days[held].min()
    np.testing.assert_array_equal(np.concatenate([held for _, held in blocks]), np.arange(16, 48))
    flags = alarm([1, 1, 1, 1, 2], [8, np.nan, -8, 8, 8])
    np.testing.assert_array_equal(flags, [False, True, True, False, False])


def test_verification_preserves_class_order_and_denominators():
    path = Path(__file__).resolve().parents[2] / "examples/recipes/nn-architectures/verify.py"
    evaluate = runpy.run_path(str(path))["metrics"]
    p = np.array([[0.25, 0.60, 0.15], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]])
    row = evaluate([0, 1, 2], p)
    assert row["games"] == 3 and row["correct"] == 2
    assert row["non_draw_pct"] == 50 and row["forced_ha_pct"] == 100
    assert row["log_loss"] == pytest.approx(-np.log([0.25, 0.8, 0.7]).mean())
    assert row["rps"] == pytest.approx((0.75**2 + 0.15**2 + 2*0.1**2 + 0.1**2 + 0.3**2) / 6)
    with pytest.raises(ValueError, match="probability"):
        evaluate([0, 1, 2], p / 2)


def test_delay_is_configurable_and_older_recipes_use_two_hours(generator, catalog):
    recipe = generator["build_recipe"]("direct", 13, 13, data={"data_root": "data"})
    component = recipe["native_preprocessing"]
    model = catalog.build(recipe["model"])
    assert component["params"].pop("result_delay_minutes") == 120
    model.validate_recipe(recipe)
    assert catalog.build(component).result_delay_minutes == 120
    for delay in (0, 90, 180):
        component["params"]["result_delay_minutes"] = delay
        model.validate_recipe(recipe)
        assert catalog.build(component).result_delay_minutes == delay
    component["params"]["result_delay_minutes"] = -30
    with pytest.raises(ValueError, match="result_delay_minutes"):
        model.validate_recipe(recipe)
