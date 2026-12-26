"""Season-seeded for/against contrasts for paired full-match counts."""

from collections import defaultdict, deque
from itertools import groupby

import numpy as np

from .warmup import LinearFade, SeededEMA, blend_moments, seeded_moments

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


def seasonal_count_contrasts(
    event, kick, teams, league, year, phase, rounds, counts, *, window=20, policy="native"
):
    """Return unscaled [for, against] and calendar diagnostics in input order.

    Supply unique event IDs, kickoff nanoseconds UTC, home and away team
    IDs (N,2), annual league, season start year, phase and round vectors,
    and nonnegative home and away counts (N,2). Returned columns are
    home minus away for made and faced z-scores. Histories use prior UTC
    days only. A league reference uses both sides of the last window
    fixtures with sample SD. Team windows count slots before skipping
    missing observations. A season uses the previous annual league mean
    for new entrants. The other results are completed rounds and a flag
    for the weekly fallback. Set policy="weekly" to force that calendar.

    year indexes the annual league season. Use a constant phase for a league
    without splits. Missing counts must be paired (-1,-1). All arrays integer.
    """
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    seed = SeededEMA(alpha=2 / (window + 1), handoff=LinearFade(start=0, rounds=window))
    event, kick, teams, league, year, phase, rounds, counts = map(
        np.asarray, (event, kick, teams, league, year, phase, rounds, counts)
    )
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
        recent = deque(maxlen=window)
        last = defaultdict(lambda: deque(maxlen=window))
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
                weight = seed.handoff.weight(int(closed[i]), 0)
                z = []
                for t in teams[i]:
                    seen = [p for p in last[t] if p[0] >= 0]
                    m = np.mean(seen, axis=0) if seen else np.full(2, np.nan)
                    if weight and np.isfinite(ema[t][0]):
                        m = blend_moments(ema[t], 0.0, m, 0.0, weight)[0] if seen else ema[t]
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
                        for j in (0, 1):
                            ema[t][j], _ = seeded_moments(ema[t][j], 0.0, (pair[j],), seed.alpha)
    require(
        not np.isinf(result).any() and np.array_equal(np.isnan(result[:, 0]), np.isnan(result[:, 1])),
        "invalid rolling values",
    )
    return result, closed, weekly
