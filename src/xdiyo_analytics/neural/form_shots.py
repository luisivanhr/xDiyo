"""Two season-seeded rolling shots-on-target contrasts, in H-minus-A orientation, NumPy only."""

from collections import defaultdict, deque
from itertools import groupby

import numpy as np

DAY = 86_400_000_000_000
WEEK = 7 * DAY


def require(value, message):
    if not value:
        raise ValueError(message)


def calendar(kick, year, phase, rounds, policy):
    """Input rows are chronologically ordered within one logical league.

    Return the number of closed rounds at each UTC issue and a fallback flag.
    Native labels are only defined within the annual season and phase. No
    result, count, team identity or future feature is used in this function.
    """
    require(policy in ("native", "weekly"), "calendar policy")
    require(np.all(kick[1:] >= kick[:-1]), "kickoff order")
    first = np.unique(year)
    completed = np.zeros(len(kick), np.int64)
    weekly = np.zeros(len(kick), bool)
    for season in first:
        ix = np.flatnonzero(year == season)
        query = kick[ix] // DAY * DAY
        if policy == "weekly" or (rounds[ix] < 0).any():
            # Avoid hybrids that might count one match week twice. Count
            # occupied bins only and wait for the exclusive upper timestamp.
            weekly[ix] = True
            start = kick[ix[0]]
            labels = np.unique((kick[ix] - start) // WEEK)
            closed_at = start + (labels + 1) * WEEK
        else:
            last = {}
            for i in ix:
                last[phase[i], rounds[i]] = kick[i]
            # Even a match at 00:00 can first contribute on the next UTC date.
            closed_at = (np.sort(list(last.values())) // DAY + 1) * DAY
        completed[ix] = np.searchsorted(closed_at, query, side="right")
    return completed, weekly


def rebuild(event, kick, teams, league, year, phase, rounds, counts, *, policy="native"):
    """Return unscaled [for, against] and calendar diagnostics in input order.

    year indexes the annual league season. Use a constant phase for a league
    without splits. Missing counts must be paired (-1,-1). All arrays integer.
    """
    n = len(event)
    for a in (event, kick, teams, league, year, phase, rounds, counts):
        require(
            a.dtype.kind in "iu" and a.shape == ((n, 2) if a is teams or a is counts else (n,)),
            "input dimensions or dtype",
        )
    require(len(np.unique(event)) == n > 0 and (teams[:, 0] != teams[:, 1]).all(), "identity")
    require(counts.min() >= -1 and np.array_equal(counts[:, 0] < 0, counts[:, 1] < 0), "pairs")
    require(rounds.min() >= -1, "missing round sentinel")
    result = np.full((n, 2), np.nan)
    closed = np.zeros(n, np.int64)
    weekly = np.zeros(n, bool)
    day = kick // DAY
    order = np.lexsort((event, kick, league))
    for _, group in groupby(order, league.__getitem__):
        g = np.asarray(list(group))
        closed[g], weekly[g] = calendar(kick[g], year[g], phase[g], rounds[g], policy)
        recent = deque(maxlen=20)
        last = defaultdict(lambda: deque(maxlen=20))
        # A prior freezes at the first query in its own season. Even if
        # seasons overlap, no later release revises that frozen seed.
        current = defaultdict(lambda: defaultdict(list))
        states = {}
        for _, batch in groupby(g, day.__getitem__):
            batch = list(batch)
            pool = np.asarray(recent, dtype=float).reshape(-1, 2)
            mean, sd = np.zeros(2), np.full(2, np.nan)
            # This league-reference order preserves the original floating
            # point summation for made and faced shots, respectively.
            for j, sample in enumerate((pool[:, ::-1], pool)):
                finite = sample[sample >= 0]
                if len(finite) > 1 and finite.max() > finite.min():
                    mean[j], sd[j] = finite.mean(), finite.std(ddof=1)
            for i in batch:
                sid = int(year[i])
                if sid not in states:
                    prior = current.get(sid - 1, {})
                    fallback = (
                        np.mean([p for vals in prior.values() for p in vals], axis=0)
                        if prior
                        else np.full(2, np.nan)
                    )
                    state = defaultdict(lambda f=fallback: f.copy())
                    state.update({t: np.mean(vals, axis=0) for t, vals in prior.items()})
                    states[sid] = state
                ema = states[sid]
                weight = max(0.0, 1.0 - int(closed[i]) / 20.0)
                z = []
                for t in teams[i]:
                    seen = [p for p in last[t] if p[0] >= 0]
                    m = np.mean(seen, axis=0) if seen else np.full(2, np.nan)
                    if weight and np.isfinite(ema[t][0]):
                        m = weight * ema[t] + (1 - weight) * m if seen else ema[t]
                    z.append((m - mean) / sd)
                result[i] = z[0] - z[1]
            for i in batch:
                sid = int(year[i])
                ema = states[sid]
                recent.append(counts[i])
                for t, pair in zip(teams[i], (counts[i], counts[i, ::-1])):
                    last[t].append(pair)
                    if pair[0] >= 0:
                        current[sid][t].append(pair)
                        ema[t] += (2 / 21) * (pair - ema[t])
    require(
        not np.isinf(result).any() and np.array_equal(np.isnan(result[:, 0]), np.isnan(result[:, 1])),
        "invalid rolling values",
    )
    return result, closed, weekly
