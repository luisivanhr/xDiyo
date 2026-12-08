"""Build Euro13 matrices from native event observations and the frozen clock."""

import hashlib
import json

import numpy as np
import pandas as pd

from .contract import ASSETS, KEYS, SIDES, plan
from .history import histories
from .scoring import scoring
from .sources import CONTRASTS, load, load_calendar


def perspectives(matches):
    keys = sorted({key for terms in CONTRASTS.values() for key, _ in terms})
    frames = []
    for side, other in zip(SIDES, reversed(SIDES)):
        frame = matches[
            KEYS
            + [
                "result_available_at",
                "kickoff_at",
                "round",
                "source_season",
                "source_league",
            ]
        ].copy()
        frame["side"] = side
        frame["team_id"] = matches[f"{side}_id"]
        frame["opponent_id"] = matches[f"{other}_id"]
        frame["goals_for"] = matches[f"{side}_goals"]
        frame["goals_against"] = matches[f"{other}_goals"]
        frame["status"] = matches.status
        for role, perspective in [("team", side), ("opponent", other)]:
            for key in keys:
                frame[f"{role}_{key}"] = matches[f"{perspective}_contrast_{key}"]
        frames.append(frame)
    h = pd.concat(frames, ignore_index=True)
    h.attrs["stat_columns"] = {
        f"{role}_{k}": {
            "role": role,
            "group_name": "study",
            "key": k,
            "field": "value",
            "period": "ALL",
        }
        for k in keys
        for role in ("team", "opponent")
    }
    return h


def contrasts(h, matches):
    from ..features.evaluation import evaluate_features
    from ..features.expressions import ForAgainst, RollingMean, RollingZScore, Stat
    from ..features.league import League
    from ..features.warmup import LinearFade, SeededEMA, WarmStart

    expressions = {}
    for key, side in sorted({item for parts in CONTRASTS.values() for item in parts}):
        source = ForAgainst(Stat("ALL", "study", key), side=side)
        warm = WarmStart(
            RollingMean(source, window=20, min_periods=1),
            SeededEMA(
                alpha=2 / 21, handoff=LinearFade(start=0, rounds=20), mode="legacy"
            ),
        )
        expressions[key + ":" + side] = RollingZScore(
            League(source, unit="team", schedule="kickoff", window_unit="matches"),
            window=20,
            ddof=1,
            reference=warm,
        )
    parts = []
    for _, league in h.groupby("competition_id", sort=False):
        league = league.sort_values(["kickoff_at", "event_id", "side"], kind="stable")
        scores = evaluate_features(
            league, expressions, cutoffs="query_at", available_at="result_available_at"
        )
        indices = league[KEYS + ["side"]].copy()
        for name, components in CONTRASTS.items():
            indices[name] = (
                scores[[key + ":" + side for key, side in components]]
                .mean(axis=1, skipna=False)
                .to_numpy()
            )
        indices.attrs = {}
        parts.append(indices)
    indices = pd.concat(parts).set_index(KEYS + ["side"]).unstack()
    output = matches[KEYS].copy().set_index(KEYS)
    for a, b in [("AVI", "DVI"), ("CCI", "CPI")]:
        output[f"{a}−{b} (home minus away)"] = (
            indices[a, "home"] - indices[b, "home"]
        ) - (indices[a, "away"] - indices[b, "away"])
    return output.reset_index(drop=True)


def ratings(h, m, columns):
    from .opening import resume

    run = resume()
    output = {}
    for side in SIDES:
        q = h.loc[
            h.side.eq(side) & h.event_id.isin(m.loc[m.feature_eligible, "event_id"])
        ].reset_index(drop=True)
        idx = pd.MultiIndex.from_frame(q[KEYS])
        prefix = side + "::bayesian::score::team::"
        fields = [c.removeprefix(prefix) for c in columns if c.startswith(prefix)]
        if fields:
            vals = run.features(q, cutoffs="query_at", side="for", fields=fields)
            for f in fields:
                output[prefix + f] = pd.Series(
                    vals["score::team::" + f].to_numpy(), index=idx
                )
        if side == "home":
            prefix = "fixture::bayesian_fixture::"
            fields = sorted(
                {c.removeprefix(prefix) for c in columns if c.startswith(prefix)}
                | {"expected_total_goals", "expected_goal_difference"}
            )
            vals = run.fixture_features(q, cutoffs="query_at", fields=fields)
            for f in fields:
                output[prefix + f] = pd.Series(vals[f].to_numpy(), index=idx)
    return (
        pd.DataFrame(output)
        .reindex(pd.MultiIndex.from_frame(m[KEYS]))
        .reset_index(drop=True)
    )


def build_features(m, maps, cols):
    """Build the ordered native inputs once for a recipe or a development audit."""
    core, raw = histories(m, maps, need_peaks=any("_peak_" in c for c in cols))
    h = perspectives(m)
    hashes = json.loads((ASSETS / "bayesian-core-hashes.json").read_text())
    bayes = ratings(h, m, sorted(set(cols) | set(hashes)))
    for name, expected in hashes.items():
        digest = hashlib.sha256(
            bayes[name].fillna(-999).to_numpy(dtype="<f4").tobytes()
        ).hexdigest()
        if digest != expected:
            raise ValueError(
                f"Euro13 frozen Bayesian replay differs in {name}; verify opening state and transition inputs"
            )
    layers = [core, bayes, contrasts(h, m)]
    if any(c.endswith(("_low", "_mid", "_high", "_all")) for c in cols):
        total = bayes["fixture::bayesian_fixture::expected_total_goals"].to_numpy()
        diff = bayes["fixture::bayesian_fixture::expected_goal_difference"].to_numpy()
        layers.append(
            scoring(m, raw, np.column_stack([(total + diff) / 2, (total - diff) / 2]))
        )
    return pd.concat(layers, axis=1).loc[:, cols]


def prepare(recipe):
    from ..datasets import ModelDataset
    from ..experiments.football import PreparedExperiment

    contract = recipe["config"]["first_xgb_zoo"]
    # Labels come from the hash-verified native match observations. Validate
    # the frozen population sizes and origins again after joining those labels.
    calendar = load_calendar()
    planned = plan(calendar, contract)
    m, maps = load(recipe["data"]["data_root"], calendar)
    split = plan(m, contract)
    for expected, actual in zip(planned.folds, split.folds, strict=True):
        if not np.array_equal(expected.train, actual.train) or not np.array_equal(
            expected.test, actual.test
        ):
            raise ValueError(
                "Euro13 labeled fixture positions differ from the frozen calendar"
            )
    x = build_features(m, maps, contract["columns"])
    meta = m[
        KEYS
        + [
            "kickoff_at",
            "decision_at",
            "result_available_at",
            "round",
            "home_id",
            "away_id",
            "source_league",
            "source_season",
        ]
    ].copy()
    y = m[["label_hda"]].rename(columns={"label_hda": "hda"})
    ds = ModelDataset(
        x,
        y,
        meta,
        "match",
        tuple(KEYS),
        tuple(KEYS[:3]),
        "home",
        {"first_xgb_zoo": contract["catalogue_id"]},
    )
    return PreparedExperiment(ds, split, config={"recipe": recipe})
