"""Matched development comparison with a fixed one-year lead-in to the first review."""

import argparse
import json

from pathlib import Path
from xdiyo_analytics.ui import read_recipe, run_recipe


def compare(path):
    from xdiyo_analytics.evaluation.staking_euro13 import PINS

    recipe = read_recipe(Path(__file__).parent / "recipes/staking/euro13-development.json")
    recipe["replay"]["params"]["forecasts_path"] = str(path)
    report = run_recipe(recipe)
    receipt = dict(
        development_source_sha256=PINS,
        paired_decision_blocks_seed=17,
        bootstrap_samples=2000,
        calibration_once="No earlier selected archive with observed historical quote times in this report.",
        summary={},
        reviews={},
    )
    for study in report.studies:
        tables = study.result.tables
        receipt["summary"][study.name] = json.loads(
            tables["bankroll_summary"].to_json(orient="records", double_precision=15)
        )[0]
        if "scale_reviews" in tables:
            receipt["reviews"][study.name] = json.loads(
                tables["scale_reviews"].to_json(orient="records", date_format="iso", double_precision=15)
            )
        receipt["binary_diagnostic"] = json.loads(
            tables["sizing_diagnostic"].to_json(orient="records", double_precision=15)
        )[0]
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip")
    print(json.dumps(compare(parser.parse_args().zip), indent=2))
