"""Write the NN Architectures index as version 1 xDiyo Builder recipes."""

import json
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

from xdiyo_analytics.neural.form_data import data_options
from xdiyo_analytics.neural.form_sources import overlay_options
from xdiyo_analytics.neural.team_form import NAMES, POPULATIONS, TeamFormHistory
from xdiyo_analytics.ui.recipe import (
    catalog_for_ui,
    default_recipe,
    node,
    validate_recipe,
)

# Page order. A second scoring scope leaves training, starts and test rows intact.
CASES = (
    ("direct", 13, 13),
    ("lite", 13, 13),
    ("ab13", 13, 13),
    ("joint", 13, 13),
    ("share", 48, 48),
    ("ext", 48, 48),
    ("ext", 48, 13),
    ("mask", 48, 48),
    ("mask", 48, 13),
    ("core13", 13, 13),
    ("blend", 13, 13),
    ("core48", 48, 48),
    ("ab48", 48, 48),
    ("context", 48, 48),
    ("j48", 48, 48),
    ("blend", 48, 48),
    ("cov", 48, 48),
    ("cov", 48, 13),
    ("fitcus", 48, 48),
)
PANEL = {value: name for name, value in POPULATIONS.items()}


def build_recipe(key, train, score, *, data=None, catalog=None):
    """Also accepts score=13 for any of the 48-league fits."""
    train_name, score_name = PANEL[train], PANEL[score]
    name = f"NN · {NAMES[key]} · {train_name}"
    if train != score:
        name += f" → {score_name}"
    name += " · Native"
    recipe = default_recipe()
    recipe.update(
        name=name,
        data=deepcopy(data) if data is not None else data_options(train),
        statistics_overlay=overlay_options() if train == 48 else None,
        native_preprocessing=(catalog or catalog_for_ui()).encode(TeamFormHistory()),
        features={},
        preprocessors=[],
        target="result",
        labels={"result": node("labels.Outcome", perspective="home")},
        split=node("splits.TeamFormWindows", train=train_name, score=score_name),
        model=node("neural.TeamFormModel", architecture=NAMES[key], starts=3, cuda_graphs=True),
        prediction_methods=["predict", "predict_proba"],
        execution=node("training.ExecutionPolicy", device="cuda", n_jobs=1, gpu_jobs=1),
        candidate={"name": NAMES[key]},
        post_reporters={
            "performance": node(
                "reporting.PerformanceReporter",
                type="overall",
                partition="score",
                metrics=["log_loss", "accuracy"],
            )
        },
    )
    return validate_recipe(recipe)


def recipes(workspace):
    """Build the complete menu without reading any input tables or fit outputs."""
    catalog = catalog_for_ui()
    options = {n: data_options(n) for n in PANEL}
    for i, (key, train, score) in enumerate(CASES, 1):
        name = f"NN_native_{i:02d}_{key}_{train}_score{score}.json"
        recipe = build_recipe(key, train, score, data=options[train], catalog=catalog)
        catalog.build(recipe["model"]).validate_recipe(recipe)
        catalog.build(recipe["split"])
        catalog.build(recipe["native_preprocessing"])
        yield name, recipe


def write_recipes(workspace, output=None):
    """Create missing recipes only. Refuse to overwrite an edited recipe."""
    folder = Path(output) if output else Path(workspace) / "experiments" / "_recipes"
    files = {
        folder / name: json.dumps(recipe, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        for name, recipe in recipes(workspace)
    }
    for path, text in files.items():
        if path.exists() and json.loads(path.read_text(encoding="utf-8-sig")) != json.loads(text):
            raise FileExistsError(f"Recipe already edited: {path}. Choose another --output folder.")
    folder.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="\n") as file:
                file.write(text)
    return tuple(files)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    files = write_recipes(args.workspace, args.output)
    print(f"Verified {len(files)} recipes in {files[0].parent}")
