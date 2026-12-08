"""Validate the historical v1 experiment definition before materializing data."""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS = Path(__file__).with_name("assets")
KEYS = ["competition_id", "season_id", "event_id", "query_at"]
SIDES = ("home", "away")


@dataclass(frozen=True)
class FirstXGBZoo:
    catalogue_id: str


def _json_numbers(value):
    """JavaScript round trips integral JSON numbers without the decimal point."""
    if isinstance(value, dict):
        return {k: _json_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_numbers(v) for v in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def recipe_digest(frozen):
    payload = json.dumps(
        _json_numbers(frozen), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def validate(recipe):
    config = recipe.get("config") or {}
    features = recipe.get("features") or {}
    marked = any(
        isinstance(node, dict) and node.get("component") == "features.FirstXGBZoo"
        for node in features.values()
    )
    if "first_xgb_zoo" not in config and not marked:
        return
    marker = features.get("first_xgb_zoo")
    if not isinstance(config.get("first_xgb_zoo"), dict):
        raise TypeError("FirstXGBZoo requires its complete frozen recipe contract")
    contract = config.get("first_xgb_zoo", {})
    identity = contract.get("catalogue_id")
    if marker != {
        "component": "features.FirstXGBZoo",
        "params": {"catalogue_id": identity},
    }:
        raise ValueError("FirstXGBZoo marker and catalogue_id must agree")
    # The shared catalogue pins the full fold winners, scope and ordered inputs.
    # Paths and display names remain portable.
    from ..ui.recipe import default_recipe

    frozen = deepcopy(recipe)
    if type(frozen["config"].pop("zoo_retune", False)) is not bool:
        raise ValueError("zoo_retune must be a boolean")
    defaults = default_recipe()
    required = {
        "version",
        "config",
        "data",
        "features",
        "labels",
        "target",
        "assembly",
        "split",
        "split_options",
        "model",
        "preprocessors",
        "prediction_methods",
        "execution",
        "run",
        "post_reporters",
    }
    for key in set(frozen) - required - {"name", "output_dir"}:
        if key not in defaults or frozen[key] != defaults[key]:
            raise ValueError(f"Unsupported FirstXGBZoo override: {key}")
        del frozen[key]
    frozen.pop("name", None)
    frozen.pop("output_dir", None)
    frozen["data"].pop("data_root", None)
    digest = recipe_digest(frozen)
    if json.loads((ASSETS / "recipes.json").read_text()).get(identity) != digest:
        raise ValueError(
            f"Unrecognized or modified Euro13 v1 recipe {identity!r}; verify scope, columns and fold winners"
        )


def plan(calendar, contract):
    from ..splits import Fold, SplitPlan

    if calendar.duplicated(KEYS).any():
        raise ValueError("Duplicate fixture/query identity")
    eligible = calendar.feature_eligible & calendar.sporting_outcome_valid
    if "label_hda" in calendar:
        eligible = eligible & calendar.label_hda.isin(list("HDA"))
    folds = []
    for receipt in contract["folds"]:
        test, prior = receipt["test_season"], receipt["validation_season"]

        def train_before(season, origin):
            cutoff = pd.Timestamp(origin)
            if (
                calendar.loc[calendar.source_season.eq(season), "decision_at"].min()
                != cutoff
            ):
                raise ValueError(f"Unexpected decision origin for {season}")
            return (
                eligible
                & calendar.source_season.lt(season)
                & calendar.decision_at.lt(cutoff)
                & calendar.result_available_at.lt(cutoff)
            )

        train = train_before(test, receipt["fit_origin_utc"])
        inner = train_before(prior, receipt["inner_fit_origin_utc"])
        valid = train & calendar.source_season.eq(prior)
        score = eligible & calendar.source_season.eq(test)
        for mask, key in [
            (train, "train_rows"),
            (inner, "inner_train_rows"),
            (valid, "validation_rows"),
            (score, "test_rows"),
        ]:
            if mask.sum() != receipt[key]:
                raise ValueError(
                    f"{test} {key}: expected {receipt[key]}, found {mask.sum()}"
                )
        if calendar.loc[train, "result_available_at"].max() != pd.Timestamp(
            receipt["latest_train_result_available_at"]
        ):
            raise ValueError(
                f"{test} latest training release differs from the saved receipt"
            )
        positions = np.flatnonzero(score)
        folds.append(
            Fold(
                np.flatnonzero(train),
                positions,
                positions.copy(),
                {
                    "test_season": test,
                    "inner_train": np.flatnonzero(inner),
                    "validation": np.flatnonzero(valid),
                },
            )
        )
    return SplitPlan(folds, len(calendar), np.arange(len(calendar)))
