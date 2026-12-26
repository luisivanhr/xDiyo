"""Input geometry for annual roster spells, game state and the table at the cutoff."""

import numpy as np
from scipy.special import ndtr

from .form_sources import DAY


def _calendar(data):
    """Pack a directed appearance once per side, splitting spells on movement."""
    members = data["membership"].copy()
    teams = data["teams"]
    names = np.unique(np.r_[teams.ravel(), members[:, 1]])
    members[:, 1] = np.searchsorted(names, members[:, 1])
    team = np.searchsorted(names, teams.ravel())
    kick = np.repeat(data["kick"], 2)
    cutoff = kick // DAY * DAY
    previous = np.full(len(team), -1, dtype=np.int64)
    steps = np.zeros_like(previous)
    event = np.zeros((len(team), 2))
    query = np.zeros_like(event)
    order = np.lexsort((kick, team))
    spans = []
    for rows in np.split(order, np.flatnonzero(np.diff(team[order])) + 1):
        entered, _, league, role = members[members[:, 1] == team[rows[0]]].T
        pos = np.searchsorted(entered, cutoff[rows], side="right")
        if np.any(pos < 1) or np.any(np.diff(cutoff[rows]) <= 0):
            raise ValueError("Ambiguous membership or multiple appearances on one day.")
        steps[rows] = pos
        moved = (np.diff(league) != 0) | np.isin(role[1:], [1, 2])
        spell = np.cumsum(np.r_[False, moved])[pos - 1]
        for block in np.split(rows, np.flatnonzero(np.diff(spell)) + 1):
            spans.append(block)
            event[block, 0] = (kick[block] - kick[block[0]]) / DAY
            # The source clock includes negative signed zeros. Preserve its floating-point order.
            elapsed = event[block, 0] / 180.0
            event[block, 1] = np.rint(np.log2(np.exp2(elapsed + steps[block] - steps[block[0]])) - elapsed)
            curr, past = block[1:], block[:-1]
            previous[curr] = past
            query[curr, 0] = event[past, 0] + (cutoff[curr] - kick[past]) / DAY
            query[curr, 1] = event[past, 1] + steps[curr] - steps[past]
    values = dict(
        last=previous,
        step=steps,
        clock_event=event,
        query=query,
        teams=team.reshape(-1, 2),
        membership=members,
        idx=np.concatenate(spans),
        lengths=np.array(list(map(len, spans))),
    )
    return len(names), values


def _summary(data, attempts, minutes, window, minimum):
    """Earlier appearances. Require all four match measures together."""
    club = data["teams"].ravel()
    group = np.repeat(data["league"] <= 13, 2)
    kick = np.repeat(data["kick"], 2)
    order = np.lexsort((kick, club, group))
    back = np.arange(len(order))[:, None] - np.arange(1, window + 1)
    prior = order[np.maximum(0, back)]
    valid = (back >= 0) & (club[prior] == club[order, None]) & (group[prior] == group[order, None])
    if np.any(valid & (kick[prior] // DAY >= kick[order, None] // DAY)):
        raise ValueError("Same-day or future context.")
    supported = (minutes >= 0).all((1, 2)) & np.isfinite(attempts).all(1)
    valid &= supported[prior // 2]
    count = valid.sum(1)
    out = np.full((len(order), 8), np.nan)
    fields = (data["raw"][:, :2], attempts, minutes[:, 0] / 90, minutes[:, 1] / 90)
    for j, values in enumerate(fields):
        for side in (0, 1):
            source = values[:, ::-1] if side else values
            total = np.where(valid, source.ravel()[prior], 0.0).sum(1)
            out[order, 2 * j + side] = np.divide(
                total, count, where=count > 0, out=np.full(len(count), np.nan)
            )
    count = count[np.argsort(order)].reshape(-1, 2)
    return out.reshape(-1, 2, 8), count.min(1) >= minimum


def _race(data, eligible):
    """Pregame table, remaining games and the three projected rank thresholds."""
    values = np.zeros((len(eligible), 2, 9))
    for league, year in np.unique(np.c_[data["league"], data["year"]][eligible], axis=0):
        members = data["membership"]
        clubs = np.sort(members[(members[:, 2] == league) & (data["member_year"] == year), 1])
        n = len(clubs)
        rounds = (n - 1) * (3 if league == 7 else 4 if league in (29, 40, 44) else 2)
        idx = np.flatnonzero((data["league"] == league) & (data["year"] == year))
        idx = idx[np.lexsort((data["event"][idx], data["kick"][idx]))]
        days = data["kick"][idx] // DAY
        teams = np.searchsorted(clubs, data["teams"][idx])
        score = data["raw"][idx, :2]
        gap = score - score[:, ::-1]
        row = np.arange(len(idx))
        updates = np.zeros((len(idx), n, 3), dtype=np.int32)
        updates[row[:, None], teams, 0] = 1
        updates[row[:, None], teams, 1] = (gap == 0) + 3 * (gap > 0)
        updates[row[:, None], teams, 2] = gap
        table = np.concatenate((np.zeros_like(updates[:1]), updates.cumsum(axis=0, dtype=np.int32)))
        played, points, margin = np.moveaxis(table[np.searchsorted(days, days)], 2, 0)
        projected = 20 * points + 27 * (rounds - played)
        for side in (0, 1):
            a, b = teams[:, side], teams[:, 1 - side]
            own = projected[row, a]
            rank = 1 + (projected > own[:, None]).sum(1) + 0.5 * ((projected == own[:, None]).sum(1) - 1)
            games = played[row, a]
            left = rounds - games
            values[idx, side, :6] = np.column_stack(
                (
                    games / rounds,
                    2 / np.sqrt(left),
                    (left <= 6) * 0.5,
                    (points[row, a] - 1.35 * games) / (games + 5),
                    margin[row, a] / (games + 5),
                    1 - 2 * (rank - 1) / (n - 1),
                )
            )
            tails = []
            for delta, other in ((33, -27), (-27, 33)):
                rest = projected.copy()
                rest[row, a] = -100000
                rest[row, b] += other
                lines = np.sort(rest, axis=1)[:, ::-1][:, [0, 5, n - 4]]
                tails.append(
                    ndtr((own[:, None] + delta - lines) / (20 * np.sqrt(1 + 3.4 * (left[:, None] - 1))))
                )
            values[idx, side, 6:] = 3 * (tails[0] - tails[1])
    values[~eligible] = 0
    return values.astype("f")
