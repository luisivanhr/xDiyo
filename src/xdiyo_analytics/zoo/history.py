"""Euro13 strict release windows in the archived within-timestamp order."""

from bisect import insort
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter

from .contract import SIDES

CELLS = (
    np.stack(
        np.meshgrid((np.arange(48) + 0.5) / 48, (np.arange(32) + 0.5) / 32), axis=-1
    )
    .reshape(-1, 2)
    .astype(np.float32)
)
PITCH = CELLS * np.array([1, 68 / 105], np.float32)
DEPTH = np.maximum(0, 3 * ((np.arange(48) + 0.5) / 48) - 2).tolist() * 32


def peaks(mass):
    smooth = gaussian_filter(mass.reshape(32, 48), 2, mode="constant")
    maxima = (smooth == maximum_filter(smooth, 5, mode="constant")) & (
        smooth > 0.15 * smooth.max()
    )
    candidates = np.flatnonzero(maxima)
    centers = []
    for cell in candidates[np.argsort(-smooth.ravel()[candidates], kind="stable")]:
        if any(np.linalg.norm(PITCH[cell] - PITCH[other]) < 0.15 for other in centers):
            continue
        nearby = ((PITCH - PITCH[cell]) ** 2).sum(1) <= 0.13**2
        if mass[nearby].sum() >= 0.05:
            centers.append(cell)
            if len(centers) == 3:
                break
    groups = []
    if centers:
        distance = ((PITCH[:, None] - PITCH[centers]) ** 2).sum(2)
        nearest = distance.argmin(1)
        for i in range(len(centers)):
            weights = mass * ((nearest == i) & (distance.min(1) <= 0.13**2))
            share = weights.sum()
            if share >= 0.035:
                groups.append((*((weights @ CELLS) / share), share))
    out = np.full((3, 3), np.nan, np.float32)
    out[: len(groups)] = np.asarray(sorted(groups)).reshape(-1, 3)
    return out


def releases(m):
    query = pd.DatetimeIndex(m.query_at).as_unit("ns").asi8
    release = pd.DatetimeIndex(m.result_available_at).as_unit("ns").asi8
    eligible = np.flatnonzero(m.sporting_outcome_valid & m.result_available_at.notna())
    if m.query_at.isna().any() or (query[eligible] >= release[eligible]).any():
        raise ValueError("Invalid Euro13 query/release ordering")
    source = eligible[np.argsort(release[eligible], kind="stable")]
    start = 0
    for target in np.argsort(query, kind="stable"):
        end = start
        while end < len(source) and release[source[end]] < query[target]:
            end += 1
        yield target, source[start:end]
        start = end


def histories(m, maps, *, need_peaks=True):
    team = m[["home_id", "away_id"]].to_numpy()
    raw = maps @ np.asarray(DEPTH)
    observed = maps.sum(2) > 0.5
    raw[~observed] = np.nan
    adjusted = np.full_like(raw, np.nan)
    all_team = defaultdict(lambda: deque(maxlen=20))
    league_team = defaultdict(list)
    league = m.competition_id.to_numpy()
    kickoff = pd.DatetimeIndex(m.kickoff_at).as_unit("ns").asi8
    events = m.event_id.to_numpy()
    by_venue = defaultdict(lambda: deque(maxlen=20))
    names = {
        "shots_for": "totalShotsOnGoal",
        "shots_against": "totalShotsOnGoal",
        "sot_for": "shotsOnGoal",
        "sot_against": "shotsOnGoal",
        "goals_for": "goals",
        "goals_against": "goals",
        **{
            k: k
            for k in (
                "activity_cov_xy",
                "activity_abs_cov_xy",
                "activity_axis_cos2",
                "activity_axis_sin2",
            )
        },
    }
    post = {
        k: m[[s + "_" + v for s in SIDES]].to_numpy(dtype=float)[
            :, :: -1 if k.endswith("_against") else 1
        ]
        for k, v in names.items()
    }
    post["possession"] = m[[s + "_ballPossession" for s in SIDES]].to_numpy(float) / 100
    fields = [
        *(k + "_r20" for k in names),
        "possession20",
        "adj_pen",
        "heat_partial",
        "heat_missing",
        "center_x",
        "center_y",
    ]
    if need_peaks:
        fields.extend(
            f"peak_{n}{coord}" for n in (1, 2, 3) for coord in ("x", "y", "mass")
        )
    result = {
        s + ("::" if f.endswith("_r20") else "_") + f: np.full(len(m), np.nan)
        for s in SIDES
        for f in fields
    }
    # Save only historical row positions. The archived matrix multiplication
    # batches available maps in original fixture/side order.
    map_windows = np.full((len(m) * 2, 20), -1, dtype=np.int32)
    for i, new in releases(m):
        for row in new:
            for a in range(2):
                all_team[team[row, a]].append((row, a))
                recent = league_team[league[row], team[row, a]]
                insort(recent, (kickoff[row], events[row], row, a))
                if len(recent) > 20:
                    recent.pop(0)
                by_venue[team[row, a], a].append(row)
        for a, side in enumerate(SIDES):
            allowances = raw[list(by_venue[team[i, 1 - a], 1 - a]), a]
            if np.isfinite(allowances).any():
                adjusted[i, a] = raw[i, a] - np.nanmean(allowances)
            hist = all_team[team[i, a]]
            idx = np.asarray(hist, dtype=int).reshape(-1, 2)
            row, direction = idx.T
            have = observed[row, direction]
            result[side + "_heat_partial"][i] = have.any() and not have.all()
            result[side + "_heat_missing"][i] = not have.any()
            compact_rows, compact_sides = (
                np.asarray(league_team[league[i], team[i, a]], int)
                .reshape(-1, 4)[:, 2:]
                .T
            )
            for k, v in post.items():
                if k == "possession":
                    values = v[row, direction]
                else:
                    values = v[compact_rows, compact_sides]
                if np.isfinite(values).any():
                    col = (
                        side + "_possession20"
                        if k == "possession"
                        else side + "::" + k + "_r20"
                    )
                    result[col][i] = np.nanmean(values)
            delta = adjusted[row, direction]
            if np.isfinite(delta).any():
                result[side + "_adj_pen"][i] = np.nanmean(delta)
            if have.any():
                map_windows[2 * i + a, : have.sum()] = 2 * row[have] + direction[have]
    available = np.flatnonzero(map_windows[:, 0] >= 0)
    flat = maps.reshape(-1, 1536)
    for batch in np.array_split(available, max(1, (len(available) + 255) // 256)):
        if not len(batch):
            continue
        windows = map_windows[batch]
        mass = np.stack([flat[w[w >= 0]].mean(axis=0) for w in windows])
        centers = mass @ CELLS
        for slot, center, density in zip(batch, centers, mass):
            row, side_index = divmod(slot, 2)
            side = SIDES[side_index]
            result[side + "_center_x"][row], result[side + "_center_y"][row] = center
            if need_peaks:
                for n, peak in enumerate(peaks(density), 1):
                    for coord, value in zip(("x", "y", "mass"), peak):
                        result[f"{side}_peak_{n}{coord}"][row] = value
    out = pd.DataFrame(result, index=m.index)
    for stat, c in (("shots", 1), ("sot", 0.5)):
        h = (out[f"home::{stat}_for_r20"] + out[f"away::{stat}_against_r20"]) / 2
        a = (out[f"away::{stat}_for_r20"] + out[f"home::{stat}_against_r20"]) / 2
        out[stat + "_match_total"] = h + a
        out[stat + "_symmetric_imbalance"] = (c + h) / (c + a) + (c + a) / (c + h) - 2
    for league in sorted(m.source_league.unique()):
        out["source_league::" + league] = m.source_league.eq(league).astype(float)
    return out, raw
