"""Construct team-form history tensors from xDiyo match, roster and event records."""

import numpy as np

from ..features import game_state_summary, projected_table_features, seasonal_count_contrasts
from ..graphs import opponent_walk, team_spells
from ..ratings import BayesianParameters, daily_bayesian_means
from .form_sources import DAY

# Calendar formats with a usable, predeclared number of scheduled games.
TABLE_LEAGUES = (*range(1, 14), 15, 17, 18, 22, 23, 24, 26, 27, 28, 29, 31, 34, 35, 38, *range(40, 47), 48)


def _windows(d, width=20):
    """Pool venues but keep the historical Euro and expansion groups separate."""
    import pandas as pd

    from ..features import appearance_windows

    history = pd.DataFrame(
        {
            "team_id": d["teams"].ravel(),
            "event_id": np.repeat(d["event"], 2),
            "scope": np.repeat(d["league"] <= 13, 2),
            "kickoff_at": pd.to_datetime(np.repeat(d["kick"], 2), unit="ns", utc=True),
            "status": "finished",
        }
    )
    cutoff = pd.to_datetime(np.repeat(d["issue"], 2), unit="ns", utc=True)
    release = pd.to_datetime(np.repeat(d["release"], 2), unit="ns", utc=True)
    return appearance_windows(
        history, width, group_by=("team_id", "scope"), cutoffs=cutoff,
        available_at=release, result_delay_minutes=0,
    )


def _form_fields(d, raw, roles, means, race, windows):
    """Pregame passing, access, opportunity counts and specialist inputs."""
    window = windows.positions.shape[1]

    def roll(a):
        return tuple(v.reshape(-1, 2) for v in windows.mean_count(a.ravel()))

    def sides(fields):
        return [windows.paired_means(x) for x in fields]

    def pack(items, k=0):
        return np.concatenate([v[k] for v in items], axis=2)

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
    number = (windows.positions >= 0).sum(1).reshape(-1, 2)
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
        values[idx] = projected_table_features(
            teams, score, days, team_count=n, scheduled=rounds, admission_days=data["admission"][idx] // DAY
        )
    return values.astype("f")


def construct(d, raw, minutes, population, window, minimum, ratings):
    """Make the panel in memory. Retain original fixture IDs and strictly past links."""
    # Raw releases already include the configured delay and any later bounds.
    clock = dict(available_at=d["release"], result_delay_minutes=0)
    calendar = team_spells(d["kick"], d["teams"], d["membership"], **clock)
    calendar["release"] = d["release"]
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
    means = daily_bayesian_means(
        kick=d["kick"],
        league=d["league"],
        year=d["year"],
        teams=d["teams"],
        goals=d["goals"],
        membership=d["membership"],
        member_year=d["member_year"],
        parameters=BayesianParameters(**ratings),
        **clock,
    )
    shots = raw["shotsOnGoal"]
    rounds = np.where(d["competition"] == 242, -1, d["rounds"])
    signed = seasonal_count_contrasts(
        d["event"],
        d["kick"],
        d["teams"],
        d["league"],
        d["year"],
        d["phase"],
        rounds,
        np.nan_to_num(shots, nan=-1).astype(np.int64),
        **clock,
    )[0]
    standing = np.isin(d["league"], TABLE_LEAGUES)
    race = _race(dict(d, admission=calendar["admission"]), standing)
    windows = _windows(d, window)
    summary, context = game_state_summary(windows, d["goals"], raw["totalShotsOnGoal"], minutes, minimum)
    opposite = d["raw"].reshape(-1, 4, 2)[:, :, ::-1].reshape(-1, 8)
    views = np.stack((d["raw"], opposite), axis=1).reshape(-1, 8)
    result = dict(
        calendar,
        days=d["kick"] // DAY,
        fixture_teams=d["teams"],
        means=means,
        shots=signed,
        walk=opponent_walk(
            d["event"],
            d["kick"],
            d["teams"],
            d["league"],
            d["raw"],
            d["membership"],
            pooled_leagues=range(1, 14),
            **clock,
        ),
        roles=roles,
        standing=standing,
        race=race,
        summary=summary,
        context=context,
        views=views,
    )
    result.update({k: d[k] for k in ("competition", "season", "league", "event", "kick", "goals")})
    result["appearance_window"] = window
    result.update(_form_fields(d, raw, roles, means, race, windows))
    return result
