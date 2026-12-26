"""Construct team-form history tensors from xDiyo match, roster and event records."""

import numpy as np

from .form_ratings import replay
from .form_shots import rebuild
from .form_sources import DAY
from .form_walk import walk
from .form_windows import _calendar, _race, _summary

# Calendar formats with a usable, predeclared number of scheduled games.
TABLE_LEAGUES = (*range(1, 14), 15, 17, 18, 22, 23, 24, 26, 27, 28, 29, 31, 34, 35, 38, *range(40, 47), 48)


def _slots(d, width=20):
    """Separate Euro and expansion histories, omitting all games on the issue day."""
    club = d["teams"].ravel()
    group = np.repeat(d["league"] <= 13, 2)
    days = np.repeat(d["issue"], 2)
    order = np.lexsort((np.repeat(d["event"], 2), np.repeat(d["kick"], 2), club, group))
    split = (np.diff(club[order]) != 0) | (group[order][1:] != group[order][:-1])
    prior = np.full((len(club), width), -1, dtype=np.int32)
    for row in np.split(order, np.flatnonzero(split) + 1):
        t = days[row]
        ix = np.searchsorted(t, t, "left")[:, None] - np.arange(1, width + 1)
        prior[row] = np.where(ix >= 0, row[np.maximum(0, ix)], -1)
    return prior


def _form_fields(d, raw, roles, means, race, window):
    """Pregame passing, access, opportunity counts and specialist inputs."""
    slots = _slots(d, window)

    def roll(a):
        history = np.r_[a.ravel().astype(float), np.nan][slots]
        count = np.isfinite(history).sum(1)
        avg = np.divide(np.nansum(history, 1), count, out=np.full(len(count), np.nan), where=count > 0)
        return avg.reshape(-1, 2), count.reshape(-1, 2)

    def sides(fields):
        return [roll(y) for x in fields for y in (x, x[:, ::-1])]

    def pack(items, k=0):
        return np.stack([v[k] for v in items], axis=2)

    possession = raw["ballPossession"]
    usable = (possession.sum(1) == 100) & (possession.min(1) > 0)
    p = np.where(usable[:, None], possession / 100, np.nan)
    entry, box = raw["finalThirdEntries"], raw["totalShotsInsideBox"]
    passes = raw["passes"]

    def rate(key):
        return np.divide(raw[key], passes, out=np.full_like(passes, np.nan), where=passes > 0)

    links = (passes, rate("accuratePasses"), rate("accurateLongBalls__total"), raw["accurateCross__total"])
    access = sides((entry, box))
    passing = sides(links)
    attempts, on = raw["totalShotsOnGoal"], raw["shotsOnGoal"]
    number = (slots >= 0).sum(1).reshape(-1, 2)
    availability = [number] + [
        roll(v)[1]
        for v in (
            p,
            entry,
            box,
            raw["bigChanceCreated"],
            passes,
            on,
            attempts,
            links[2],
            links[3],
            entry * p,
            box * p,
        )
    ]
    strength = np.log(means[:, :, 0]) - np.log(means[:, :, 1])
    observed = (entry, attempts, on, raw["cornerKicks"], d["goals"])
    signals = dict(
        recorded=np.stack(observed, 2),
        means20=pack(sides(observed)),
        pri=np.stack([roles == 1, roles == 2, number / window], 2),
        gap=strength[:, 0] - strength[:, 1],
        stage=race[:, :, 0],
        counts=pack(access, 1).astype(np.uint8),
    )
    return {
        "mask": np.stack(availability, 2),
        "access": pack(access),
        "pass": pack(passing),
        "p": roll(p)[0][:, :, None],
        "signals": signals,
    }


def construct(d, raw, minutes, population, window, minimum, ratings):
    """Make the panel in memory. Retain original fixture IDs and strictly past links."""
    count, calendar = _calendar(d)
    calendar["blocks"] = np.split(calendar.pop("idx"), calendar.pop("lengths").cumsum()[:-1])
    if population == 13:
        # Match the Euro input's roster ordering within simultaneous entry days.
        from .form_sources import LEAGUES

        m = calendar["membership"]
        calendar["membership"] = m[np.lexsort((m[:, 1], np.asarray(LEAGUES)[m[:, 2] - 1], m[:, 0]))]
    lookup = {
        (int(l), int(y), int(t)): int(role)
        for (_, t, l, role), y in zip(d["membership"], d["member_year"], strict=True)
    }
    roles = np.array(
        [
            [lookup[l, y, t] for t in pair]
            for l, y, pair in zip(d["league"], d["year"], d["teams"], strict=True)
        ]
    )
    means = replay(d, ratings)
    shots = raw["shotsOnGoal"]
    rounds = np.where(d["competition"] == 242, -1, d["rounds"])
    signed = rebuild(
        d["event"],
        d["kick"],
        d["teams"],
        d["league"],
        d["year"],
        d["phase"],
        rounds,
        np.nan_to_num(shots, nan=-1).astype(np.int64),
    )[0]
    standing = np.isin(d["league"], TABLE_LEAGUES)
    race = _race(d, standing)
    summary, context = _summary(d, raw["totalShotsOnGoal"], minutes, window, minimum)
    opposite = d["raw"].reshape(-1, 4, 2)[:, :, ::-1].reshape(-1, 8)
    views = np.stack((d["raw"], opposite), axis=1).reshape(-1, 8)
    result = dict(
        calendar,
        n=count,
        days=d["kick"] // DAY,
        fixture_teams=d["teams"],
        means=means,
        shots=signed,
        walk=walk(d),
        roles=roles,
        standing=standing,
        race=race,
        summary=summary,
        context=context,
        views=views,
    )
    result.update({k: d[k] for k in ("competition", "season", "league", "event", "kick", "goals")})
    result["appearance_window"] = window
    result.update(_form_fields(d, raw, roles, means, race, window))
    return result
