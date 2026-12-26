"""Train a neural recipe and report scored H/D/A metrics. Historical comparisons are optional."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from xdiyo_analytics.ui import read_recipe, run_recipe


def metrics(y, p):
    """Class indices are H=0, D=1, A=2 here. Percentages are on the 0 to 100 scale."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if (not len(y) or p.shape != (len(y), 3) or not np.isin(y, [0, 1, 2]).all()
            or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-10, rtol=0)):
        raise ValueError("Expected one H/D/A probability vector per scored match.")
    y = y.astype(int)
    correct = p.argmax(1) == y
    decisive = y != 1
    if not decisive.any():
        raise ValueError("The non-draw metrics need at least one decisive result.")
    forced = np.where(p[:, 0] >= p[:, 2], 0, 2)
    error = p - np.eye(3)[y]
    return dict(games=len(y), correct=int(correct.sum()),
                log_loss=float(-np.log(p[np.arange(len(p)), y]).mean()),
                rps=float(np.square(np.cumsum(error, axis=1)[:, :2]).mean()),
                brier=float(np.square(error).sum(1).mean()),
                accuracy_pct=float(100 * correct.mean()),
                non_draw_pct=float(100 * correct[decisive].mean()),
                forced_ha_pct=float(100 * (forced[decisive] == y[decisive]).mean()))


def summarize(result):
    """Every score row counts once. A 48-league run also yields its Euro 13 subset."""
    definitions = result.prepared.dataset.definitions
    n = definitions["team_form"]["population"]
    folds = result.training.folds
    if sorted(f.fold_metadata["window"] for f in folds) != [0, 1, 2, 3]:
        raise ValueError("Reproduce all four outer windows before comparing with the benchmark.")
    rows, truth, probs, leagues = [], [], [], []
    for fold in folds:
        if fold.training_summary["seeds"] != [420, 421, 422]:
            raise ValueError("The published results average all three starts.")
        take = np.isin(fold.test_positions, fold.score_positions)
        rows.append(fold.test_positions[take])
        truth.append(1 - fold.y_true["result"].to_numpy()[take])
        frame = fold.predictions["predict_proba"]["result"]
        probs.append(frame[[1, 0, -1]].to_numpy()[take])
        leagues.append(fold.metadata["league"].to_numpy()[take])
    ids = np.concatenate(rows)
    if len(ids) != len(np.unique(ids)):
        raise ValueError("Repeated scored fixture.")
    y, p, cohort = map(np.concatenate, (truth, probs, leagues))
    for score in ([48, 13] if (cohort > 13).any() else [13]):
        keep = cohort <= score
        yield dict(model=definitions["architecture"], train=n, score=score, **metrics(y[keep], p[keep]))


def compare(row):
    """Return mismatches at exactly the precision shown on NN Architectures."""
    with Path(__file__).with_name("benchmarks.csv").open(encoding="utf8", newline="") as f:
        match = next(rec for rec in csv.DictReader(f)
                     if all(rec[k] == str(row[k]) for k in ("model", "train", "score")))
    errors = {}
    for key, expected in match.items():
        if key in ("model", "train", "score"):
            continue
        digits = len(expected.partition(".")[2])
        actual = format(row[key], f".{digits}f")
        if actual != expected:
            errors[key] = (actual, expected)
    return errors


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path, help="Path to a generated NN recipe, run from the workspace root.")
    parser.add_argument("--compare-historical", action="store_true",
                        help="Show differences from the pre-fix archive for reference only.")
    args = parser.parse_args()
    recipe = read_recipe(args.recipe)
    if (recipe["model"]["component"] != "neural.TeamFormModel" or
            recipe["model"]["params"].get("starts", 3) != 3 or
            sorted(recipe.get("fold_ids") or range(4)) != [0, 1, 2, 3]):
        parser.error("Choose a team-form recipe with four folds and three starts.")
    for row in summarize(run_recipe(recipe)):
        print(row)
        if args.compare_historical:
            print("Current versus pre-fix historical scores (informational only)", compare(row))
