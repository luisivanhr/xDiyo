"""Raw first opponent walk. Input and output preserve fixture order. NumPy only."""

import numpy as np

DAY = 86_400_000_000_000
KEYS = ("event", "kick", "teams", "league", "raw", "membership")


def _buckets(days):
    order = np.argsort(days, kind="stable")
    labels, starts = np.unique(days[order], return_index=True)
    return dict(zip(labels.tolist(), np.split(order, starts[1:]), strict=True))


def _pool(index, values, n):
    return np.column_stack([np.bincount(index, weights=v, minlength=n) for v in values.T])


def _sweep(kick, teams, league, raw, members):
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
    signed = np.stack([signal, -signal], axis=1).reshape(-1, 6)
    # Match both perspectives' direct subtraction, including zero signs.
    signed[1::2, :4] = np.nan_to_num(raw[:, 1::2] - raw[:, ::2])
    signed[1::2, 4:] = np.where(signed[1::2, 4:] == 0, 0.0, signed[1::2, 4:])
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
    admission = _buckets(ts // DAY + 1)
    entries = _buckets((when - 1) // DAY + 1)
    days = sorted(set(issue) | set(admission) | set(entries))
    M = np.zeros(len(pairs))
    G = M.copy()
    D = np.zeros((len(pairs), 6))
    count = np.zeros(n, np.int64)
    current = count.copy()
    reset = np.full(n, np.iinfo(np.int64).min, np.int64)
    result = np.full((len(kick), 2, 6), np.nan)
    prev = days[0]
    last = max(issue)
    for day in days:
        if day > last:
            break
        decay = 2.0 ** (-(day - prev) / 180.0)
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
            w = np.exp2(-(day * DAY - ts[ix]) / DAY / 180.0 - crossings)
            np.add.at(M, loc, w)
            np.add.at(D, loc, w[:, None] * signed[ix])
            good = (ts[ix] >= reset[send[ix]]) & (current[send[ix]] == comp[ix])
            np.add.at(G, loc[good], w[good])
        if day not in issue:
            continue
        query = issue[day]
        den = 5.0 + np.bincount(dst, weights=M, minlength=n)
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


def walk(d):
    """Return float64 [N,2,6] before scaling, 0.5 damping or channel lifting."""
    event, kick, teams, league, raw, membership = (np.asarray(d[k]) for k in KEYS)
    n = len(event)
    if not (event.shape == league.shape == kick.shape == (n,) and len(np.unique(event)) == n):
        raise ValueError("Expected unique fixtures with one league and kickoff per row")
    if not (teams.shape == (n, 2) and raw.shape == (n, 8) and (membership.shape[1:] == (4,))):
        raise ValueError("Expected two clubs, eight paired observations and four membership columns")
    if not (
        (teams[:, 0] != teams[:, 1]).all() and np.isfinite(raw[:, :2]).all() and (not np.isinf(raw).any())
    ):
        raise ValueError("Invalid fixture teams, goals or historical counts")
    if not (all((np.issubdtype(z.dtype, np.integer) for z in (event, kick, teams, league, membership)))):
        raise ValueError("Expected integer fixture keys and membership clocks")
    if not ((league >= 1).all() and (membership[:, 2] >= 1).all()):
        raise ValueError("League indices start at one")
    result = np.empty((n, 2, 6), np.float64)
    # Pool Euro 13 club histories on a common calendar.
    # Each added league sees only local games, plus its clubs' entry/exit dates.
    groups = [league <= 13] + [league == lg for lg in np.unique(league[league > 13])]
    for number, mask in enumerate(groups):
        if not mask.any():
            continue
        m = membership if number else membership[membership[:, 2] <= 13]
        result[mask] = _sweep(kick[mask], teams[mask], league[mask], raw[mask].astype(float), m)
    return result
