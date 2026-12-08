"""Compare the native Euro13 recipes against the unmodified development reference.

Run from an installed checkout with the euro13 extra. Exits nonzero on forecast
disagreement and writes every fold before returning the status.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from xdiyo_analytics.zoo.booster import ZooBooster
from xdiyo_analytics.zoo.contract import KEYS, plan
from xdiyo_analytics.zoo.preparation import build_features
from xdiyo_analytics.zoo.sources import load, load_calendar

from xdiyo_analytics.ui.recipe import read_recipe


def compare_inputs(reference, matches, features, recipes):
    """Use the historical compact row order and explicit joins for every other layer."""
    calendar = pd.read_parquet(
        reference / "calendar/fixture-query-calendar.parquet", columns=KEYS
    )
    if not matches[KEYS].equals(calendar):
        raise ValueError(
            "The unkeyed Compact matrix requires the original calendar order"
        )
    folder = reference / "features"
    observed = pd.read_parquet(folder / "compact-base-X.parquet")
    if len(observed) != len(calendar):
        raise ValueError("Compact row count differs from the original calendar")
    idx = pd.MultiIndex.from_frame(calendar)
    for filename in (
        "frozen-bayesian-core",
        "geometry-and-rolling-penetration",
        "possession-rolling",
        "scoring-low-bin",
        "scoring-terciles",
        "scoring-historical-diagnostics",
    ):
        layer = pd.read_parquet(folder / (filename + ".parquet")).set_index(
            KEYS, verify_integrity=True
        )
        if not layer.index.isin(idx).all() or (
            filename != "frozen-bayesian-core" and len(layer) != len(idx)
        ):
            raise ValueError(f"Unexpected reference identities in {filename}")
        layer = layer.reindex(idx).reset_index(drop=True)
        if filename == "scoring-historical-diagnostics":
            layer = layer.rename(
                columns={
                    f"{s}_expected_goals": f"fixture::bayesian_fixture::expected_{s}_goals"
                    for s in ("home", "away")
                }
            )
        for column in layer.columns.intersection(features.columns):
            observed[column] = layer[column]
    rows = []
    for contract in recipes:
        for column in contract["columns"]:
            row = {
                "model": contract["catalogue_id"],
                "column": column,
                "has_reference": column in observed,
            }
            if column in observed:
                left = features[column].to_numpy("float32")
                right = observed[column].to_numpy("float32")
                row["unequal_float32"] = int(
                    (~((left == right) | (np.isnan(left) & np.isnan(right)))).sum()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def compare(reference, data_root, feature_receipt=None):
    matches, maps = load(data_root, load_calendar())
    recipes = [
        read_recipe(path)["config"]["first_xgb_zoo"]
        for path in sorted((reference / "recipes").glob("*.json"))
    ]
    if len(recipes) != 20 or len({r["catalogue_id"] for r in recipes}) != 20:
        raise ValueError("Expected all 20 distinct Euro13 recipe files")
    columns = sorted({column for recipe in recipes for column in recipe["columns"]})
    features = build_features(matches, maps, columns)
    if feature_receipt:
        compare_inputs(reference, matches, features, recipes).to_csv(
            feature_receipt, index=False
        )
    labels = matches[["label_hda"]].rename(columns={"label_hda": "hda"})
    forecasts = pd.read_parquet(
        reference / "forecasts/archived-development-probabilities.parquet"
    )
    other = pd.read_csv(
        reference / "forecasts/M423-selected-fold-receipts.csv"
    ).set_index("fold")
    rows = []
    for contract in recipes:
        identity = contract["catalogue_id"]
        inputs = features[contract["columns"]]
        for fold, receipt in zip(
            plan(matches, contract).folds, contract["folds"], strict=True
        ):
            season = receipt["test_season"]
            model = ZooBooster(contract)
            model.fit(
                SimpleNamespace(
                    X=inputs.iloc[fold.train],
                    y=labels.iloc[fold.train],
                    fold_metadata=fold.metadata,
                )
            )
            predicted = model.predict(SimpleNamespace(X=inputs.iloc[fold.test]))[
                "predict_proba"
            ].to_numpy(float)
            truth = labels.iloc[fold.test].hda.map({"H": 0, "D": 1, "A": 2}).to_numpy()
            loss = -np.log(predicted[np.arange(len(truth)), truth]).mean()
            expected_loss = (
                other.loc[season, "test_loss"]
                if identity == "M423"
                else receipt["reference_test_log_loss"]
            )
            row = {
                "model": identity,
                "season": season,
                "rows": len(truth),
                "loss": loss,
                "reference_loss": expected_loss,
            }
            if identity != "M423":
                saved = forecasts.loc[
                    forecasts.model_id.eq(identity) & forecasts.source_season.eq(season)
                ]
                keyed = saved.set_index(KEYS, verify_integrity=True)
                idx = pd.MultiIndex.from_frame(matches.iloc[fold.test][KEYS])
                if len(keyed) != len(idx) or not idx.isin(keyed.index).all():
                    raise ValueError(f"{identity} {season} forecast identities differ")
                expected = keyed.loc[idx, ["pH", "pD", "pA"]].to_numpy()
                row.update(
                    exact_rows=int((predicted == expected).all(axis=1).sum()),
                    max_abs=float(np.abs(predicted - expected).max()),
                )
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--feature-receipt", type=Path)
    args = parser.parse_args()
    result = compare(args.reference, args.data_root, args.feature_receipt)
    result.to_csv(args.receipt, index=False)
    vectors = result.dropna(subset=["exact_rows"])
    print(
        f"{int(vectors.exact_rows.sum()):,} / {vectors.rows.sum():,} exact H/D/A vectors"
    )
    raise SystemExit(
        int(
            (vectors.exact_rows != vectors.rows).any()
            or not np.allclose(result.loss, result.reference_loss, rtol=0, atol=1e-12)
        )
    )
