"""Compare the native Euro13 recipes against the unmodified development reference.

Run from an installed checkout with the euro13 extra. Exits nonzero on forecast
disagreement and writes every fold before returning the status.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from xdiyo_analytics.odds import load_odds, read_crosswalk
from xdiyo_analytics.ui.recipe import read_recipe
from xdiyo_analytics.zoo.booster import ZooBooster
from xdiyo_analytics.zoo.contract import KEYS, plan
from xdiyo_analytics.zoo.preparation import build_features
from xdiyo_analytics.zoo.sources import load, load_calendar

PROBABILITY_ATOL = 2e-7
M423_LOSS_ATOL = 1e-8
FOLD_SIZES = {"22_23": 4767, "23_24": 4605, "24_25": 4603, "25_26": 4499}
PROBABILITIES = ["pH", "pD", "pA"]
PRICES = ["o_H", "o_D", "o_A"]


def same_keys(actual, expected, description):
    if (
        not actual.is_unique
        or not expected.is_unique
        or len(actual) != len(expected)
        or actual.to_frame(index=False).isna().any().any()
        or not expected.isin(actual).all()
    ):
        raise ValueError(
            f"{description}: missing, duplicate, or unexpected fixture/query keys"
        )


def check_order(frame, columns):
    if not frame.columns.is_unique or list(frame.columns) != list(columns):
        raise ValueError("Euro13 feature order differs from the pinned recipe")


def recipe_contracts(directory):
    contracts = [
        read_recipe(path)["config"]["first_xgb_zoo"]
        for path in sorted(directory.glob("*.json"))
    ]
    by_id = {c["catalogue_id"]: c for c in contracts}
    if len(contracts) != 20 or len(by_id) != 20:
        raise ValueError("Expected all 20 distinct Euro13 recipe files")
    return by_id


def opening_prices(data_root, fixtures):
    """Rebuild the development opening book from the published Footiqo snapshot."""
    root = Path(data_root).parent / "odds"
    snapshot = "29a84259c0b8a53578d8b6bc"
    mapping = read_crosswalk(root / "mappings/2d830f97d6799add94b50663", snapshot)
    mapping = mapping.loc[mapping.status.eq("matched")].copy()
    for key in KEYS[:3]:
        mapping[key] = mapping[key].astype("int64")
    mapping["schedule_exception"] = mapping.reason.str.startswith(
        "Reviewed schedule exception:"
    )
    tables = []
    for (league, season), group in fixtures.groupby(["source_league", "source_season"]):
        quotes = load_odds(
            root / "footiqo" / snapshot, league=league, season=season, sheet="Odds"
        )
        quotes = quotes.loc[
            quotes.market.eq("1x2")
            & quotes.period.eq("FT")
            & quotes.quote_type.eq("opening")
            & quotes.status.eq("valid")
        ]
        wide = quotes.pivot(
            index="match_id", columns="selection", values="decimal_odds"
        ).rename(columns={"home": "o_H", "draw": "o_D", "away": "o_A"})
        crosswalk = mapping.loc[
            mapping.source_league.eq(league) & mapping.source_season.eq(season)
        ]
        mapped = crosswalk.merge(
            wide[PRICES],
            left_on="vendor_match_id",
            right_index=True,
            validate="one_to_one",
        )
        tables.append(
            group[KEYS[:3]].merge(
                mapped[KEYS[:3] + PRICES + ["schedule_exception"]],
                how="left",
                on=KEYS[:3],
                validate="one_to_one",
            )
        )
    return pd.concat(tables).set_index(KEYS[:3], verify_integrity=True)


def ticket_selections(prob, odds):
    """Archived flat selection. -1 is no ticket and 0/1/2 are home/draw/away."""
    side = np.where(prob[:, 0] >= prob[:, 2], 0, 2)
    row = np.arange(len(side))
    take = prob[row, side] * odds[row, side] > 1
    base = np.where(take, side, -1)
    yield base
    draw = take & (prob[:, 1] >= 0.30) & (prob[:, 1] * odds[:, 1] > 1)
    for cutoff in range(20, 31):
        veto = prob[:, 1] >= cutoff / 100
        dropped = np.where(veto, -1, base)
        yield dropped
        yield np.where(veto & draw, 1, dropped)


def check_probabilities(prob):
    if (
        prob.ndim != 2
        or prob.shape[1] != 3
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
        or not np.allclose(prob.sum(axis=1), 1, atol=2e-7, rtol=0)
    ):
        raise ValueError("Invalid H/D/A probabilities")


def forecast_comparison(predicted, expected, prices):
    check_probabilities(predicted)
    check_probabilities(expected)
    if predicted.shape != expected.shape or len(prices) != len(expected):
        raise ValueError("Unaligned forecast and price populations")
    delta = np.abs(predicted - expected)
    odds = prices[PRICES].to_numpy(float)
    complete = (np.isfinite(odds) & (odds > 1)).all(axis=1)
    exceptions = prices.loc[complete, "schedule_exception"].to_numpy(dtype=bool)
    ticket_flips = np.zeros(complete.sum(), dtype=int)
    for a, b in zip(
        ticket_selections(predicted[complete], odds[complete]),
        ticket_selections(expected[complete], odds[complete]),
        strict=True,
    ):
        ticket_flips += a != b
    return {
        "exact_rows": int((delta == 0).all(axis=1).sum()),
        "outside_atol": int((delta > PROBABILITY_ATOL).any(axis=1).sum()),
        "max_abs": float(delta.max()),
        "pick_flips": int((predicted.argmax(axis=1) != expected.argmax(axis=1)).sum()),
        "priced_rows": int((~exceptions).sum()),
        "extra_priced_rows": int(exceptions.sum()),
        "ticket_flips": int(ticket_flips[~exceptions].sum()),
        "extra_ticket_flips": int(ticket_flips[exceptions].sum()),
    }


def compare_inputs(reference, matches, features, recipes):
    """Use the historical compact row order and explicit joins for every other layer."""
    calendar = pd.read_parquet(
        reference / "calendar/fixture-query-calendar.parquet", columns=KEYS
    )
    if (
        not matches[KEYS].equals(calendar)
        or not features.index.equals(matches.index)
        or calendar.duplicated(KEYS).any()
        or calendar.isna().any().any()
    ):
        raise ValueError(
            "The unkeyed Compact matrix requires the original calendar order"
        )
    folder = reference / "features"
    observed = pd.read_parquet(folder / "compact-base-X.parquet")
    if len(observed) != len(calendar):
        raise ValueError("Compact row count differs from the original calendar")
    idx = pd.MultiIndex.from_frame(calendar)
    eligible_idx = pd.MultiIndex.from_frame(matches.loc[matches.feature_eligible, KEYS])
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
        same_keys(
            layer.index,
            eligible_idx if filename == "frozen-bayesian-core" else idx,
            filename,
        )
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
    recovery = reference.parent / "contrast-recovery"
    if recovery.is_dir():
        expanded = pd.read_parquet(recovery / "bayesian-expanded-reconstructed.parquet")
        indices = pd.read_parquet(recovery / "fixture-v3-reconstructed.parquet")
        for layer, required in ((expanded, eligible_idx), (indices, idx)):
            keys = pd.MultiIndex.from_frame(layer[KEYS])
            same_keys(keys, required, "Recovered feature reference")
        for a, b in (("AVI", "DVI"), ("CCI", "CPI")):
            indices[f"{a}−{b} (home minus away)"] = (
                indices["home_" + a] - indices["home_" + b]
            ) - (indices["away_" + a] - indices["away_" + b])
        for layer in (indices, expanded):
            aligned = layer.set_index(KEYS).reindex(idx).reset_index(drop=True)
            for column in aligned.columns.intersection(features.columns):
                observed[column] = aligned[column]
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
                row["missingness_differences"] = int(
                    (np.isnan(left) != np.isnan(right)).sum()
                )
                row["unequal_float32"] = int(
                    (~((left == right) | (np.isnan(left) & np.isnan(right)))).sum()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def compare(
    reference,
    data_root,
    feature_receipt=None,
    native_contrasts=None,
    native_predictions=None,
):
    matches, maps = load(data_root, load_calendar())
    archived = recipe_contracts(reference / "recipes")
    native = recipe_contracts(Path(__file__).parent / "recipes/first-xgb-zoo")
    if native.keys() != archived.keys():
        raise ValueError("Native and archived Euro13 catalogues differ")
    recipes = native.values()
    columns = sorted({column for recipe in recipes for column in recipe["columns"]})
    features = build_features(matches, maps, columns)
    check_order(features, columns)
    if native_contrasts:
        contrast_names = ["AVI−DVI (home minus away)", "CCI−CPI (home minus away)"]
        pd.concat([matches[KEYS], features[contrast_names]], axis=1).to_parquet(
            native_contrasts, index=False
        )
    checks = compare_inputs(reference, matches, features, recipes)
    if feature_receipt:
        checks.to_csv(feature_receipt, index=False)
    failures = ~checks.has_reference | checks["unequal_float32"].gt(0)
    if failures.any():
        raise ValueError(
            f"Native input mismatch: {checks.loc[failures].iloc[0].to_dict()}"
        )
    labels = matches[["label_hda"]].rename(columns={"label_hda": "hda"})
    forecasts = pd.read_parquet(
        reference / "forecasts/archived-development-probabilities.parquet"
    )
    other = pd.read_csv(
        reference / "forecasts/M423-selected-fold-receipts.csv",
        float_precision="round_trip",
    ).set_index("fold", verify_integrity=True)
    test_fixtures = pd.read_parquet(
        reference / "calendar/original-test-forecast-keys.parquet"
    )
    if test_fixtures.source_season.value_counts().to_dict() != FOLD_SIZES or set(
        other.index
    ) != set(FOLD_SIZES):
        raise ValueError("Incomplete archived development fold references")
    test_keys = test_fixtures.merge(
        matches[KEYS], on=KEYS[:3], how="left", validate="one_to_one"
    )
    models = {r["catalogue_id"] for r in recipes} - {"M423"}
    if (
        len(forecasts) != 351006
        or set(forecasts.model_id) != models
        or forecasts.duplicated(["model_id", *KEYS]).any()
    ):
        raise ValueError("Unexpected archived forecast population")
    book = opening_prices(data_root, test_fixtures)
    complete_prices = (np.isfinite(book[PRICES]) & book[PRICES].gt(1)).all(axis=1)
    if int((complete_prices & book.schedule_exception.eq(False)).sum()) != 18437:
        raise ValueError(
            "Expected 18,437 complete opening triplets in the archived replay cohort"
        )
    rows = []
    predictions = []
    for contract in recipes:
        identity = contract["catalogue_id"]
        inputs = features[contract["columns"]]
        check_order(inputs, archived[identity]["columns"])
        for fold, receipt in zip(
            plan(matches, contract).folds, contract["folds"], strict=True
        ):
            season = receipt["test_season"]
            fixture_keys = matches.iloc[fold.test][KEYS]
            idx = pd.MultiIndex.from_frame(fixture_keys)
            same_keys(
                idx,
                pd.MultiIndex.from_frame(
                    test_keys.loc[test_keys.source_season.eq(season), KEYS]
                ),
                f"{identity} {season} test fold",
            )
            model = ZooBooster(contract)
            model.fit(
                SimpleNamespace(
                    X=inputs.iloc[fold.train],
                    y=labels.iloc[fold.train],
                    fold_metadata=fold.metadata,
                )
            )
            output = model.predict(SimpleNamespace(X=inputs.iloc[fold.test]))[
                "predict_proba"
            ]
            if list(output.columns) != [
                ("hda", c) for c in "HDA"
            ] or not output.index.equals(fixture_keys.index):
                raise ValueError(
                    "Native prediction identities or H/D/A column order differ"
                )
            predicted = output.to_numpy(float)
            check_probabilities(predicted)
            truth = labels.iloc[fold.test].hda.map({"H": 0, "D": 1, "A": 2}).to_numpy()
            if native_predictions:
                frame = matches.iloc[fold.test][KEYS].copy()
                frame.insert(0, "model_id", identity)
                frame[["pH", "pD", "pA"]] = predicted
                predictions.append(frame)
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
                same_keys(keyed.index, idx, f"{identity} {season} forecast")
                expected = keyed.loc[idx, PROBABILITIES].to_numpy(float)
                row.update(
                    forecast_comparison(
                        predicted, expected, book.loc[idx.droplevel("query_at")]
                    )
                )
            rows.append(row)
    if native_predictions:
        pd.concat(predictions, ignore_index=True).to_parquet(
            native_predictions, index=False
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--feature-receipt", type=Path)
    parser.add_argument("--native-contrasts", type=Path)
    parser.add_argument("--native-predictions", type=Path)
    args = parser.parse_args()
    result = compare(
        args.reference,
        args.data_root,
        args.feature_receipt,
        args.native_contrasts,
        args.native_predictions,
    )
    result.to_csv(args.receipt, index=False)
    vectors = result.dropna(subset=["exact_rows"])
    print(
        f"{int(vectors.exact_rows.sum()):,} / {vectors.rows.sum():,} exact H/D/A vectors"
    )
    print(
        f"Maximum probability difference {vectors.max_abs.max():.12g}; "
        f"{int(vectors.outside_atol.sum())} vectors outside atol={PROBABILITY_ATOL:g}; "
        f"{int(vectors.pick_flips.sum())} H/D/A pick flips."
    )
    print(
        f"23 ticket rules on {int(vectors.priced_rows.sum())} archived priced recipe-fixtures "
        f"and {int(vectors.extra_priced_rows.sum())} schedule-exception recipe-fixtures: "
        f"{int(vectors.ticket_flips.sum() + vectors.extra_ticket_flips.sum())} flips."
    )
    losses = result.loc[result.model.eq("M423")]
    passed = np.isclose(losses.loss, losses.reference_loss, atol=M423_LOSS_ATOL, rtol=0)
    print(
        f"M423: {passed.sum()}/4 archived fold losses within atol={M423_LOSS_ATOL:g}; "
        "archived per-fixture probabilities unavailable."
    )
    raise SystemExit(
        int(
            not passed.all()
            or vectors[
                ["outside_atol", "pick_flips", "ticket_flips", "extra_ticket_flips"]
            ]
            .ne(0)
            .any()
            .any()
        )
    )
