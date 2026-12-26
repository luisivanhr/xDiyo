"""Identity joins and strict historical boundaries for the team-form recipes."""

import json
from collections import OrderedDict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from threading import RLock

import numpy as np
import pandas as pd

from .form_sources import DAY as DAY
from .form_sources import LEAGUES, TABLES, read_tables, select_sources

KEYS = ("competition_id", "season_id", "event_id")
TRAIN_START = "2017-07-28"
# The last boundary is exclusive. Shared UTC dates keep summer leagues
# aligned with the Euro benchmarks even when seasons start in other months.
BOUNDARIES = ("2022-05-30", "2023-06-05", "2024-06-03", "2025-06-02", "2026-06-01")


def data_options(population, data_root="data/xDiyo_data"):
    """Describe the native publications without reading a feature archive."""
    leagues = set(LEAGUES[:population])
    seasons = [f"{i:02}_{i + 1:02}" for i in range(17, 26)]
    if population == 48:
        leagues.remove("Liga_MX")
        leagues.update(
            (
                "Colombia_Primera_A_Apertura",
                "Colombia_Primera_A_Clausura",
                "J1_Transition",
                "Liga_MX_Apertura",
                "Liga_MX_Clausura",
                "Liga_Profesional_Apertura",
                "Liga_Profesional_Clausura",
            )
        )
        seasons.extend(f"{i:02}_{i:02}" for i in range(17, 27))
    return dict(
        data_root=str(data_root),
        seasons=sorted(seasons),
        leagues=sorted(leagues),
        tables=list(TABLES),
        include_awarded=False,
    )


def _date_ranges(panel):
    days = panel["days"].astype("datetime64[D]")
    start = days >= np.datetime64(TRAIN_START)
    for i, (left, right) in enumerate(zip(BOUNDARIES, BOUNDARIES[1:])):
        past = days < np.datetime64(left)
        for tag, mask in (("tr", start & past), ("te", ~past & (days < np.datetime64(right)))):
            rows = np.flatnonzero(mask)
            if not len(rows) or not (np.diff(rows) == 1).all():
                raise ValueError(f"Empty or noncontiguous {tag} population in fold {i}")
            panel[f"dev{i}_{tag}"] = np.array([rows[0], rows[-1] + 1])
    _check_calendar(panel)


def _check_calendar(panel):
    """Audit the stored index ranges independently using the actual UTC dates."""
    days = panel["days"].astype("datetime64[D]")
    start = np.datetime64(TRAIN_START)
    for w, (left, right) in enumerate(zip(BOUNDARIES, BOUNDARIES[1:])):
        issued = np.datetime64(left)
        train, test = partition(panel, w)
        if not (
            np.array_equal(train, np.flatnonzero((days >= start) & (days < issued)))
            and np.array_equal(test, np.flatnonzero((days >= issued) & (days < np.datetime64(right))))
        ):
            raise ValueError(f"Historical fold {w} differs from the common UTC calendar.")


def regulation_scores(matches):
    """Use completed regulation goals. In the J1 transition, current includes shootouts."""
    shootout = matches.status_code.eq(120).to_numpy(dtype=bool)
    scores = []
    for side in ("home", "away"):
        prefix = side + "_score_"

        def col(name, prefix=prefix):
            return matches[prefix + name].to_numpy(dtype=float, na_value=np.nan)

        if any(np.isfinite(col(k)).any() for k in ("overtime", "extra1", "extra2")):
            raise ValueError("The frozen cohort excludes extra time.")
        penalties = col("penalties")
        if not np.array_equal(np.isfinite(penalties), shootout):
            raise ValueError("Inconsistent shootout fields.")
        net = col("current") - np.where(shootout, penalties, 0)
        periods = col("period1") + col("period2")
        if not np.array_equal(net[shootout], periods[shootout]):
            raise ValueError("Regulation and period scores disagree in a shootout.")
        if not np.isfinite(net).all() or (net < 0).any() or (net != np.rint(net)).any():
            raise ValueError("Missing or invalid regulation score.")
        scores.append(net)
    if np.any(scores[0][shootout] != scores[1][shootout]):
        raise ValueError("A shootout requires a regulation draw.")
    return np.column_stack(scores)


# Reuse only in memory across fits in the same process. A new process needs
# the raw library and the recipe settings, never a prepared tensor file.
_PANELS = OrderedDict()
_LOCK = RLock()


def _freeze(values):
    for item in values:
        if isinstance(item, np.ndarray):
            item.flags.writeable = False
        elif isinstance(item, dict):
            _freeze(item.values())
        elif isinstance(item, list):
            _freeze(item)


def _inputs(root, n, overlay, window, minimum, ratings):
    publications = select_sources(root, n)
    expected = data_options(n, root)
    if {name[:-6] for name, _ in publications} != set(expected["leagues"]) or {
        name[-5:] for name, _ in publications
    } != set(expected["seasons"]):
        raise ValueError("Expected the native team-form league and season publications")
    digest = sha256()
    for stem, item in publications:
        digest.update(stem.encode())
        digest.update(item.path.read_bytes())
        for k in TABLES:
            if k in item.manifest["tables"]:
                stat = item.table_path(k).stat()
                digest.update(f"{k} {stat.st_size} {stat.st_mtime_ns}".encode())
    if overlay:
        from ..data.statistics_overlay import verify_overlay_selection

        verify_overlay_selection(overlay, Path.cwd())
    descriptor = dict(
        schema=2,
        data_root=root,
        population=n,
        digest=digest.hexdigest(),
        overlay=overlay,
        window=window,
        minimum=minimum,
        ratings=ratings,
    )
    return descriptor, publications


def _key(descriptor):
    return json.dumps(descriptor, sort_keys=True, separators=(",", ":"))


def _from_sources(descriptor, publications):
    from .form_native import construct

    with _LOCK:
        key = _key(descriptor)
        if key in _PANELS:
            _PANELS.move_to_end(key)
            return _PANELS[key]
        n = descriptor["population"]
        matches, d, raw, minutes = read_tables(publications, n, descriptor["overlay"])
        panel = construct(
            d, raw, minutes, n, descriptor["window"], descriptor["minimum"], descriptor["ratings"]
        )
        _date_ranges(panel)
        _freeze(panel.values())
        _PANELS[key] = (panel, matches)
        while len(_PANELS) > 2:
            _PANELS.popitem(last=False)
        return panel, matches


def panel_for(descriptor):
    with _LOCK:
        cached = _PANELS.get(_key(descriptor))
        if cached is not None:
            return cached[0]
    current, publications = _inputs(
        descriptor["data_root"],
        descriptor["population"],
        descriptor["overlay"],
        descriptor["window"],
        descriptor["minimum"],
        descriptor["ratings"],
    )
    if current != descriptor:
        raise ValueError("Native data changed. Prepare the recipe again.")
    return _from_sources(current, publications)[0]


def _matrix(panel, key, n):
    """Public pregame fields only. Event sequences are gathered by the adapter."""
    cols = {"league": panel["league"]}
    for i, side in enumerate(("home", "away")):
        cols[f"{side}::entry"] = panel["roles"][:, i]
        for name, value in (("walk", panel["walk"]), ("rating", panel["means"])):
            for j in range(value.shape[-1]):
                cols[f"{side}::{name}_{j + 1}"] = value[:, i, j]
        if key not in ("direct", "core13", "core48"):
            for name in ["access", "pass"] if n == 13 else ["mask", "access", "p", "pass"]:
                for j in range(panel[name].shape[-1]):
                    cols[f"{side}::{name}_{j + 1}"] = panel[name][:, i, j]
        if key in ("context", "joint", "j48", "share", "ext", "mask", "cov", "blend", "fitcus"):
            for j in range(8):
                cols[f"{side}::context_{j + 1}"] = panel["summary"][:, i, j]
            cols["context_available"] = panel["context"]
            if key != "context":
                for j in range(9):
                    cols[f"{side}::season_{j + 1}"] = panel["race"][:, i, j]
                cols["season_available"] = panel["standing"]
    cols["fixture::on_target_for"] = panel["shots"][:, 0]
    cols["fixture::on_target_against"] = panel["shots"][:, 1]
    return pd.DataFrame(cols)


def partition(panel, window):
    train = np.arange(*panel[f"dev{window}_tr"], dtype=np.int64)
    test = np.arange(*panel[f"dev{window}_te"], dtype=np.int64)
    if panel["days"][train].max() >= panel["days"][test].min():
        raise ValueError("Training must end before the first evaluation day.")
    return train, test


def _plan(panel, split, ids):
    from ..splits import Fold, SplitPlan

    if ids is None:
        ids = list(range(4))
    if not ids or any(type(w) is not int or not 0 <= w < 4 for w in ids) or len(set(ids)) != len(ids):
        raise ValueError("Select distinct outer fold indices from 0 through 3.")
    folds = []
    for w in ids:
        train, test = partition(panel, w)
        score = test[panel["league"][test] <= split.scoring]
        last_train = str(np.datetime64(BOUNDARIES[w]) - np.timedelta64(1, "D"))
        last_test = str(np.datetime64(BOUNDARIES[w + 1]) - np.timedelta64(1, "D"))
        label = (
            f"Train {split.train} through {last_train} · test {BOUNDARIES[w]} to {last_test}"
            f" · score {split.score} ({len(score):,})"
        )
        folds.append(
            Fold(
                train,
                test,
                score,
                {
                    "window": w,
                    "season": f"{2022 + w}/{23 + w}",
                    "description": label,
                    "train_population": split.train,
                    "score_population": split.score,
                    "train_start": TRAIN_START,
                    "train_end": last_train,
                    "test_start": BOUNDARIES[w],
                    "test_end": last_test,
                    "timezone": "UTC",
                    "retrospective": True,
                },
            )
        )
    return SplitPlan(folds, len(panel["kick"]), np.argsort(panel["kick"], kind="stable"))


def prepare(architecture, recipe, split, settings):
    from ..datasets import ModelDataset
    from ..experiments.football import PreparedExperiment
    from ..reporting import TeamCatalog

    n = split.population
    data = recipe["data"]
    root = str(Path(data["data_root"]).resolve())
    if data != data_options(n, data["data_root"]):
        raise ValueError("Select the native team-form tables, leagues and seasons in the recipe")
    overlay = recipe.get("statistics_overlay")
    if overlay is not None:
        overlay = dict(overlay, manifest_path=str(Path(overlay["manifest_path"]).resolve()))
    descriptor, publications = _inputs(
        root, n, overlay, settings.appearance_window, settings.minimum_context, asdict(settings.ratings)
    )
    panel, matches = _from_sources(descriptor, publications)
    meta = matches[[*KEYS, "home_id", "away_id", "home_name", "away_name"]].copy()
    meta["kickoff_at"] = pd.to_datetime(panel["kick"], utc=True, unit="ns")
    meta["feature_cutoff_at"] = meta.kickoff_at.dt.floor("D")
    meta["panel_row"] = np.arange(len(matches))
    meta["league"] = panel["league"]
    meta["source_league"] = panel["league"]
    y = pd.DataFrame({"result": np.sign(panel["goals"][:, 0] - panel["goals"][:, 1]).astype(int)})
    x = _matrix(panel, architecture, n)
    defs = {"team_form": descriptor, "labels": recipe["labels"], "architecture": architecture}
    if overlay:
        defs["statistics_overlay"] = dict(
            manifest_sha256=overlay["manifest_sha256"], applied_keys=sorted(overlay["keys"])
        )
    defs["native_preprocessing"] = recipe["native_preprocessing"]
    dataset = ModelDataset(x, y, meta, "match", KEYS, KEYS, "home", definitions=defs)
    return PreparedExperiment(
        dataset,
        _plan(panel, split, recipe.get("fold_ids")),
        outputs={"team_catalog": TeamCatalog.from_matches(matches)},
        config={"recipe": recipe},
    )
