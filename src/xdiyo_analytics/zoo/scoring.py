"""Released venue quantiles and prior-regularized historical scoring classes."""

from bisect import insort
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from .contract import SIDES
from .history import releases


def _tercile(values, step):
    index = (len(values) - 1) * step / 3
    left = int(index)
    return values[left] + (index - left) * (
        values[min(left + 1, len(values) - 1)] - values[left]
    )


def scoring(m, raw, expected):
    goals = m[[s + "_goals" for s in SIDES]].to_numpy(float)
    valid = np.isfinite(raw) & np.isfinite(expected) & np.isfinite(goals)
    scores = np.stack([goals, goals - expected], axis=-1)
    teams = m[["home_id", "away_id"]].to_numpy()
    leagues = m.competition_id.to_numpy()
    bins = np.full(teams.shape, -1, int)
    totals = np.zeros((4, 2))
    counts = np.zeros(4, int)
    local_total = defaultdict(lambda: np.zeros((4, 2)))
    local_count = defaultdict(lambda: np.zeros(4, int))
    density = defaultdict(list)
    pool = [[], []]
    history = defaultdict(lambda: deque(maxlen=20))
    names = (
        "goals_all",
        "resid_all",
        "goals_low",
        "resid_low",
        "resid_mid",
        "resid_high",
    )
    result = np.full((len(m), 2, len(names)), np.nan)
    for i, new in releases(m):
        for f in new:
            league = leagues[f]
            for a in range(2):
                history[teams[f, a]].append((f, a))
                if np.isfinite(raw[f, a]):
                    insort(pool[a], raw[f, a])
                    insort(density[league, a], raw[f, a])
                if valid[f, a]:
                    classes = (0, bins[f, a]) if bins[f, a] > 0 else (0,)
                    for group in classes:
                        totals[group] += scores[f, a]
                        counts[group] += 1
                        local_total[league][group] += scores[f, a]
                        local_count[league][group] += 1
        league = leagues[i]
        for a in range(2):
            local = density[league, a]
            if pool[a] and np.isfinite(raw[i, a]):
                cuts = [
                    (len(local) * _tercile(local, k) + 30 * _tercile(pool[a], k))
                    / (len(local) + 30)
                    if local
                    else _tercile(pool[a], k)
                    for k in (1, 2)
                ]
                bins[i, a] = 1 + np.searchsorted(cuts, raw[i, a], side="left")
            rows, sides = np.asarray(history[teams[i, a]], int).reshape(-1, 2).T
            eligible = valid[rows, sides]
            if not eligible.any():
                continue
            for group in range(4):
                if not counts[group]:
                    continue
                chosen = (
                    eligible if group == 0 else eligible & (bins[rows, sides] == group)
                )
                prior = (
                    local_total[league][group] + 30 * totals[group] / counts[group]
                ) / (local_count[league][group] + 30)
                value = (scores[rows[chosen], sides[chosen]].sum(0) + 5 * prior) / (
                    chosen.sum() + 5
                )
                if group < 2:
                    result[i, a, 2 * group : 2 * group + 2] = value
                else:
                    result[i, a, group + 2] = value[1]
    return pd.DataFrame(
        {
            f"{side}_{name}": result[:, a, k]
            for a, side in enumerate(SIDES)
            for k, name in enumerate(names)
        },
        index=m.index,
    )
