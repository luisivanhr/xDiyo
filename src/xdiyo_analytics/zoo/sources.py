"""Read only the declared development publications at the historical revision."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .contract import ASSETS, KEYS, SIDES

CONTRASTS = {
    "AVI": (
        ("totalShotsInsideBox", "for"),
        ("bigChanceScored", "for"),
        ("shotsOnGoal", "for"),
        ("totalShotsOnGoal", "for"),
    ),
    "CCI": (
        ("fouledFinalThird", "for"),
        ("bigChanceCreated", "for"),
        ("cornerKicks", "for"),
    ),
    "DVI": (
        ("shotsOnGoal", "against"),
        ("totalShotsOnGoal", "against"),
        ("finalThirdEntries", "against"),
    ),
    "CPI": (
        ("blockedScoringAttempt", "against"),
        ("totalClearance", "for"),
        ("interceptionWon", "for"),
        ("fouledFinalThird", "against"),
    ),
}


def grids(points, identities):
    points = points.loc[
        points.kind.eq("player") & points.x.between(0, 100) & points.y.between(0, 100)
    ]
    points = points.merge(
        identities, on=["event_id", "team_id"], validate="many_to_one"
    )
    points = points.drop_duplicates(["slot", "point_order", "x", "y"])
    if points.duplicated(["slot", "point_order"]).any():
        raise ValueError("Conflicting heatmap point identity")
    x = np.minimum((points.x * 48 / 100).astype(int), 47)
    y = np.minimum((points.y * 32 / 100).astype(int), 31)
    counts = np.bincount(
        points.slot * 1536 + y * 48 + x, minlength=len(identities) * 1536
    )
    mass = counts.reshape(len(identities), 1536).astype(np.float32)
    total = mass.sum(axis=1, keepdims=True)
    np.divide(mass, total, out=mass, where=total > 0)
    group = points.assign(
        xy=points.x * points.y, xx=points.x**2, yy=points.y**2
    ).groupby("slot")
    moments = group[["x", "y", "xx", "yy", "xy"]].mean().reindex(range(len(identities)))
    cov = moments.xy - moments.x * moments.y
    xx = (moments.xx - moments.x**2).clip(lower=0)
    yy = (moments.yy - moments.y**2).clip(lower=0)
    axis = np.hypot(xx - yy, 2 * cov)
    axis = axis.where(axis > 64 * np.finfo(float).eps * (xx + yy))
    geometry = np.column_stack([cov, abs(cov), (xx - yy) / axis, 2 * cov / axis])
    return mass, geometry


def load_calendar():
    clock = ASSETS / "development-clock.parquet"
    if (
        hashlib.sha256(clock.read_bytes()).hexdigest()
        != "4f5838217d837e69147ab0e7b248b534d5d5527ed68255bb6e926308dd933b30"
    ):
        raise ValueError("Euro13 development clock hash mismatch")
    return pd.read_parquet(clock)


def read_table(root, publication, name, cols=None):
    record = publication["tables"].get(name)
    if record is None:
        return pd.DataFrame(columns=cols)
    path = Path(root) / publication["directory"] / record["file"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen Euro13 {name} at {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
            # A reviewed Bundesliga repair retained the version directory.
            # Read its original Git blob without changing the working data.
            import io
            import subprocess

            revision = "0cb13cac57255f5e2f8e0eeb692e2b6f22344381"
            relative = Path(publication["directory"], record["file"]).as_posix()
            blob = subprocess.run(
                ["git", "-C", str(root), "show", f"{revision}:./{relative}"],
                capture_output=True,
                check=False,
            )
            if (
                blob.returncode
                or hashlib.sha256(blob.stdout).hexdigest() != record["sha256"]
            ):
                raise ValueError(f"Euro13 {name} requires {path} at {revision}")
            import pyarrow.parquet as pq

            return (
                pq.ParquetFile(io.BytesIO(blob.stdout)).read(columns=cols).to_pandas()
            )
        stream.seek(0)
        import pyarrow.parquet as pq

        return pq.ParquetFile(stream).read(columns=cols).to_pandas()


def statistic_columns(stats, ids):
    """Keep native-only contrast inputs separate from the archived mixed Compact bank."""
    team_slots = ids.set_index(["event_id", "team_id"], verify_integrity=True).index
    frames = []
    for prefix, selected, keys in (
        (
            "contrast_",
            stats.source_key.str.startswith("sofascore|", na=False),
            sorted({key for terms in CONTRASTS.values() for key, _ in terms}),
        ),
        (
            "",
            np.ones(len(stats), dtype=bool),
            ["shotsOnGoal", "totalShotsOnGoal", "ballPossession"],
        ),
    ):
        cells = (
            stats.loc[
                selected & stats.period.eq("ALL") & stats.key.isin(keys),
                ["event_id", "team_id", "key", "value"],
            ]
            .dropna(subset=["value"])
            .drop_duplicates()
        )
        wide = cells.pivot(index=["event_id", "team_id"], columns="key", values="value")
        aligned = wide.reindex(index=team_slots, columns=keys)
        frames.append(aligned.reset_index(drop=True).add_prefix(prefix))
    return pd.concat(frames, axis=1)


def load(root, calendar):
    pins = json.loads((ASSETS / "native-pins.json").read_text())
    observations, maps = [], np.zeros((len(calendar), 2, 1536), np.float32)
    for (league, season), group in calendar.groupby(
        ["source_league", "source_season"], sort=False
    ):
        publication = pins[f"{league}_{season}"]

        matches = group.merge(
            read_table(root, publication, "matches"),
            on=KEYS[:3],
            suffixes=("", "_native"),
            validate="one_to_one",
            how="left",
        )
        matches.index = group.index
        native_time = pd.to_datetime(matches.kickoff_utc, unit="s", utc=True)
        resumed = matches.event_id.isin(
            [11401868, 11401909, 11401878, 11369417, 12451233, 11406783, 12504676]
        )
        same = matches.kickoff_at.eq(native_time)
        if not (
            same
            | (
                resumed
                & native_time.gt(matches.kickoff_at)
                & native_time.le(matches.result_available_at)
            )
        ).all():
            raise ValueError(f"{league} {season} kickoff or fixture identity changed")
        ids = []
        for i, side in enumerate(SIDES):
            if not matches[f"{side}_id"].eq(matches[f"{side}_id_native"]).all():
                raise ValueError(f"{league} {season} {side} identity changed")
            ids.append(
                pd.DataFrame(
                    {
                        "event_id": group.event_id,
                        "team_id": group[f"{side}_id"],
                        "slot": 2 * np.arange(len(group)) + i,
                    }
                )
            )
        ids = pd.concat(ids).sort_values("slot")
        points, geom = grids(
            read_table(
                root,
                publication,
                "heatmap_points",
                ["event_id", "team_id", "kind", "point_order", "x", "y"],
            ),
            ids,
        )
        maps[group.index] = points.reshape(-1, 2, 1536)
        stats = read_table(
            root,
            publication,
            "statistics",
            ["period", "key", "source_key", "event_id", "team_id", "value"],
        )
        wide = statistic_columns(stats, ids)
        for i, side in enumerate(SIDES):
            for key in wide:
                matches[f"{side}_{key}"] = wide[key].to_numpy()[i::2]
            for j, key in enumerate(
                (
                    "activity_cov_xy",
                    "activity_abs_cov_xy",
                    "activity_axis_cos2",
                    "activity_axis_sin2",
                )
            ):
                matches[f"{side}_{key}"] = geom[i::2, j]
            matches[f"{side}_goals"] = matches[f"{side}_score_current"].where(
                matches.sporting_outcome_valid
            )
            # The archived sporting review records two played 0–0 draws.
            # The pinned provider score is the subsequent administrative score.
            corrected = matches.event_id.isin((8970316, 8967110))
            if not matches.loc[corrected, "is_awarded"].all():
                raise ValueError(
                    "Euro13 played-score correction disagrees with native awarded flag"
                )
            matches.loc[corrected, f"{side}_goals"] = 0
        observations.append(matches)
    m = pd.concat(observations).sort_index()
    m["label_hda"] = pd.Series(
        np.select(
            [m.home_goals > m.away_goals, m.home_goals < m.away_goals],
            ["H", "A"],
            default="D",
        ),
        index=m.index,
    ).where(m.home_goals.notna() & m.away_goals.notna())
    return m, maps
