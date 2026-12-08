"""Resume the shared Euro13 opening posterior under the original release clock."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ..ratings import BayesianModel, BayesianRatingRun
from .contract import ASSETS

OPENING_SHA256 = "558b96548623a5957e0ec56a40ec144f0cb34072873ec189b784ba5e8be348a0"


def suffix_with_schedule(warmup, suffix, frontier):
    """Retain old-season entry anchors without re-assimilating their results."""
    if not suffix.release.gt(frontier).all() or suffix.release.max() > pd.Timestamp(
        "2026-05-30T13:14:59.999999999Z"
    ):
        raise ValueError(
            "Euro13 suffix release falls outside the frozen replay interval"
        )
    season = ["competition_id", "season_id"]
    shared = pd.MultiIndex.from_frame(warmup[season]).isin(
        pd.MultiIndex.from_frame(suffix[season])
    )
    context = warmup.loc[shared].assign(
        status="scheduled", goals_for=np.nan, goals_against=np.nan
    )
    context["release"] = pd.Series(
        pd.NaT, index=context.index, dtype="datetime64[ns, UTC]"
    )
    return pd.concat([context, suffix], ignore_index=True)


def resume():
    with (ASSETS / "opening.zip").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != OPENING_SHA256:
            raise ValueError(
                "Euro13 opening checkpoint archive differs from its verified pin"
            )
        stream.seek(0)
        with ZipFile(stream) as archive, TemporaryDirectory() as tmp:
            for name in archive.namelist():
                if name.startswith("native-opening/"):
                    archive.extract(name, tmp)
            base = BayesianRatingRun.load(Path(tmp) / "native-opening")

            def table(name):
                with archive.open(name + ".parquet") as file:
                    return pd.read_parquet(file)

            frontier = pd.Timestamp(base.checkpoint["processed_through"])
            if frontier != pd.Timestamp(
                "2020-08-01T00:00:00Z"
            ) or base.model != BayesianModel.load(ASSETS / "calibration.json"):
                raise ValueError(
                    "Euro13 opening frontier or frozen calibration mismatch"
                )
            history = suffix_with_schedule(
                table("warmup-history"), table("development-suffix-history"), frontier
            )
            return base.update(
                history,
                available_at="release",
                team_seasons=table("development-team-seasons"),
            )
