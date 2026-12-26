"""Raw first opponent walk. Input and output preserve fixture order. NumPy only."""

import numpy as np

from ..data.availability import DEFAULT_RESULT_DELAY_MINUTES, daily_admission
from .team_memory import DAY, _buckets


def _pool(index, values, n):
    return np.column_stack([np.bincount(index, weights=v, minlength=n) for v in values.T])


def _sweep(kick, teams, league, raw, members, half_life, prior_mass, ready):
    width = raw.shape[1] // 2
    names = np.unique(teams)
    n = len(names)
    members = members[np.isin(members[:, 1], names)]
    members = members[np.argsort(members[:, 0], kind="stable")]
    when, club, code, role = members.T
    club = np.searchsorted(names, club)
    focus = np.searchsorted(names, teams)
    recv = focus.ravel()
    send = focus[:, ::-1].ravel()
    ts = np.repeat(kick, 2)
    comp = np.repeat(league, 2)
    pairs, edge = np.unique(recv * n + send, return_inverse=True)
    src, dst = pairs % n, pairs // n
    readings = raw[:, ::2] - raw[:, 1::2]
    # A missing count on either side suppresses only that difference.
    gap = readings[:, 0]
    signal = np.column_stack([np.nan_to_num(readings), np.sign(gap), np.sign(gap) * np.sqrt(np.abs(gap))])
    signed = np.stack([signal, -signal], axis=1).reshape(-1, width + 2)
    # Match both perspectives' direct subtraction, including zero signs.
    signed[1::2, :width] = np.nan_to_num(raw[:, 1::2] - raw[:, ::2])
    signed[1::2, width:] = np.where(signed[1::2, width:] == 0, 0.0, signed[1::2, width:])
    incoming = []
    outgoing = []
    at = np.zeros(len(recv), np.int64)
    for u in range(n):
        appearances = np.flatnonzero(recv == u)
        idx = np.flatnonzero(club == u)
        if not (len(idx) and np.all(np.diff(when[idx]) > 0)):
            raise ValueError("Missing or duplicate club entry on the annual calendar")
        times = ts[appearances]
        seq = np.searchsorted(when[idx], times, side="right")
        if not (np.array_equal(seq, np.searchsorted(when[idx], times // DAY * DAY, side="right"))):
            raise ValueError("A club changed leagues between the daily query and kickoff")
        if not (np.all(seq > 0) and np.array_equal(code[idx[seq - 1]], comp[appearances])):
            raise ValueError("The active membership differs from the fixture league")
        if not (len(np.unique(times // DAY)) == len(times)):
            raise ValueError("A team appears twice on a UTC day")
        at[appearances] = seq
        incoming.append(np.flatnonzero(dst == u))
        outgoing.append(np.flatnonzero(src == u))
    issue = _buckets(kick // DAY)
    admission = _buckets(np.repeat(ready // DAY, 2))
    entries = _buckets((when - 1) // DAY + 1)
    days = sorted(set(issue) | set(admission) | set(entries))
    M = np.zeros(len(pairs))
    G = M.copy()
    D = np.zeros((len(pairs), width + 2))
    count = np.zeros(n, np.int64)
    current = count.copy()
    reset = np.full(n, np.iinfo(np.int64).min, np.int64)
    result = np.full((len(kick), 2, width + 2), np.nan)
    prev = days[0]
    last = max(issue)
    for day in days:
        if day > last:
            break
        decay = 2.0 ** (-(day - prev) / half_life)
        M *= decay
        G *= decay
        D *= decay
        prev = day
        for e in entries.get(day, ()):
            u = club[e]
            ix = incoming[u]
            if count[u] and (code[e] != current[u] or role[e] in (1, 2)):
                reset[u] = when[e]
                M[ix] = 0.0
                D[ix] = 0.0
                G[ix] = 0.0
                G[outgoing[u]] = 0.0
            else:
                M[ix] *= 0.5
                D[ix] *= 0.5
                G[ix] *= 0.5
            current[u] = code[e]
            count[u] += 1
        if day in admission:
            ix = admission[day]
            ix = ix[ts[ix] >= reset[recv[ix]]]
            loc = edge[ix]
            crossings = count[recv[ix]] - at[ix]
            if not ((ts[ix] < day * DAY).all() and (crossings >= 0).all()):
                raise ValueError("The rating update includes an unavailable appearance")
            if not (np.array_equal(current[recv[ix]], comp[ix])):
                raise ValueError("The receiving club changed league before the release")
            w = np.exp2(-(day * DAY - ts[ix]) / DAY / half_life - crossings)
            np.add.at(M, loc, w)
            np.add.at(D, loc, w[:, None] * signed[ix])
            good = (ts[ix] >= reset[send[ix]]) & (current[send[ix]] == comp[ix])
            np.add.at(G, loc[good], w[good])
        if day not in issue:
            continue
        query = issue[day]
        den = prior_mass + np.bincount(dst, weights=M, minlength=n)
        direct = _pool(dst, D, n) / den[:, None]
        pos = np.flatnonzero(G > 0.0)
        i, j = dst[pos], src[pos]
        if not (np.array_equal(current[i], current[j])):
            raise ValueError("Opponent state crosses a league boundary")
        coeff = G[pos] / den[i]
        result[query] = _pool(i, coeff[:, None] * direct[j], n)[focus[query]]
    if not (np.isfinite(result).all()):
        raise ValueError("Nonfinite opponent context")
    return result


def opponent_walk(
    event, kick, teams, league, raw, membership, *, pooled_leagues=(), half_life=180.0, prior_mass=5.0,
    result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES, available_at=None,
):
    """Compute decayed opponent-of-opponent history for arbitrary statistics.

    Use unique integer event IDs, UTC nanosecond kickoffs, two team IDs
    per fixture, league IDs and the roster layout from team_spells.
    raw has home/away pairs, starting with goals. For K statistics, the
    (N,2,K+2) output includes K differences plus signed win and signed
    square-root goal margin. A missing pair contributes a zero difference.
    League clocks are independent unless explicitly grouped. Entries reset
    links on a movement or league change. No current-day match is visible.
    """
    event, kick, teams, league, raw, membership = map(
        np.asarray, (event, kick, teams, league, raw, membership)
    )
    if not all(np.isfinite(t) and t > 0 for t in (half_life, prior_mass)):
        raise ValueError("Expected positive finite half-life and prior mass")
    n = len(event)
    if not (event.shape == league.shape == kick.shape == (n,) and len(np.unique(event)) == n):
        raise ValueError("Expected unique fixtures with one league and kickoff per row")
    if not (
        teams.shape == (n, 2)
        and raw.ndim == 2
        and len(raw) == n
        and raw.shape[1] >= 2
        and raw.shape[1] % 2 == 0
        and (membership.shape[1:] == (4,))
    ):
        raise ValueError("Expected two clubs, paired observations and four membership columns")
    if not (
        (teams[:, 0] != teams[:, 1]).all() and np.isfinite(raw[:, :2]).all() and (not np.isinf(raw).any())
    ):
        raise ValueError("Invalid fixture teams, goals or historical counts")
    if not (all((np.issubdtype(z.dtype, np.integer) for z in (event, kick, teams, league, membership)))):
        raise ValueError("Expected integer fixture keys and membership clocks")
    if not ((league >= 1).all() and (membership[:, 2] >= 1).all()):
        raise ValueError("League indices start at one")
    result = np.empty((n, 2, raw.shape[1] // 2 + 2), np.float64)
    ready = daily_admission(kick, result_delay_minutes=result_delay_minutes, available_at=available_at)
    pooled_leagues = tuple(pooled_leagues)
    pooled = np.isin(league, pooled_leagues)
    groups = [pooled] + [league == lg for lg in np.unique(league[~pooled])]
    for number, mask in enumerate(groups):
        if mask.any():
            m = membership if number else membership[np.isin(membership[:, 2], pooled_leagues)]
            result[mask] = _sweep(
                kick[mask], teams[mask], league[mask], raw[mask].astype(float), m, half_life, prior_mass, ready[mask]
            )
    return result
