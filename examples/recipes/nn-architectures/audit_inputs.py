"""Hash the complete native NN recipe inputs without fitting a model.

Run this same file with each checkout's src on PYTHONPATH and the same
workspace. Use --compare to require identical values, dtypes, shapes and order.
Only the digests are written. Use --cuda to include device-side input assembly.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from xdiyo_analytics.neural.form_data import panel_for, partition
from xdiyo_analytics.neural.form_history import batch_arrays, fit_scales, upload
from xdiyo_analytics.ui import catalog_for_ui, prepare_recipe, read_recipe
from xdiyo_analytics.ui.server import BuilderState


def fingerprint(value):
    digest = hashlib.sha256()

    def visit(obj):
        if isinstance(obj, dict):
            for key, item in sorted(obj.items()):
                digest.update(repr(key).encode())
                visit(item)
        elif isinstance(obj, (tuple, list)):
            digest.update(str(len(obj)).encode())
            for item in obj:
                visit(item)
        elif isinstance(obj, (pd.DataFrame, pd.Series)):
            digest.update(repr(list(obj.columns) if obj.ndim == 2 else obj.name).encode())
            digest.update(str(obj.dtypes.to_dict() if obj.ndim == 2 else obj.dtype).encode())
            visit(pd.util.hash_pandas_object(obj, index=True).to_numpy())
        else:
            if hasattr(obj, "detach"):
                obj = obj.detach().cpu().numpy()
            a = np.ascontiguousarray(obj)
            if a.dtype.hasobject:
                raise TypeError("Unstable array digest")
            digest.update(str((a.dtype.str, a.shape)).encode())
            digest.update(memoryview(a).cast("B"))

    visit(value)
    return digest.hexdigest()


def record_panel(panel, population, cuda):
    checked = {"panel": {k: fingerprint(v) for k, v in panel.items()}}
    for fold in range(4):
        train, test = partition(panel, fold)
        scales = fit_scales(panel, train, population)
        for stage, ids in (("train", train), ("test", test)):
            host = batch_arrays(panel, ids, scales, fitting=stage == "train")
            key = f"{fold}/{stage}"
            checked[key] = {k: fingerprint(v) for k, v in host.items()}
            if cuda:
                tensors = upload(host, "cuda")
                checked[key + "/cuda"] = {k: fingerprint(v) for k, v in tensors.items()}
                del tensors
            del host
        checked[f"{fold}/scales"] = {k: fingerprint(v) for k, v in scales.items()}
        print("Checked", population, fold, flush=True)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    catalog = catalog_for_ui()
    state = BuilderState(args.workspace.resolve(), catalog)
    report = {}
    try:
        recipes = sorted(Path(__file__).parent.glob("NN_native_*.json"))
        if len(recipes) != 19:
            raise ValueError("Expected 19 neural recipes")
        for path in recipes:
            recipe = state.recipe_paths(read_recipe(path))
            prepared = prepare_recipe(recipe, catalog=catalog)
            ds = prepared.dataset
            descriptor = ds.definitions["team_form"]
            pop = descriptor["population"]
            key = str(pop)
            if key not in report:
                print("Prepared", pop, len(ds.X), flush=True)
                report[key] = record_panel(panel_for(descriptor), pop, args.cuda)
            report[path.name] = {
                "features": fingerprint(ds.X),
                "labels": fingerprint(ds.y),
                "metadata": fingerprint(ds.metadata),
                "folds": [fingerprint((f.train, f.test, f.score)) for f in prepared.split_plan.folds],
            }
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print("Checked", path.name, flush=True)
    finally:
        state.executor.shutdown()
    if args.compare:
        expected = json.loads(args.compare.read_bytes())
        if expected != report:
            for key in sorted(set(report) | set(expected)):
                if expected.get(key) != report.get(key):
                    print("Difference in", key)
            raise SystemExit("Input mismatch")
        print("Identical inputs")


if __name__ == "__main__":
    main()
