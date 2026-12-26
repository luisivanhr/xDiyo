"""Compare the projected table under a win and loss at each cutoff."""

import numpy as np


def _normal_cdf(x):
    # Avoid importing SciPy from the base features package.
    from math import erfc, sqrt

    z = x / -sqrt(2)
    return np.fromiter((0.5 * erfc(v) for v in z.flat), float, count=z.size).reshape(z.shape)


def projected_table_features(teams, goals, days, *, team_count, scheduled, admission_days=None):
    """Return (N, 2, 9) for one season, in chronological order.

    Team pairs index a complete roster from 0 to N_clubs-1. The two
    columns of goals are home and away regulation goals. Days are sorted
    integer issue dates. Each team plays scheduled matches in the season.
    Pass admission_days for delayed results. The default is the next day. Columns are progress, inverse
    time remaining, late-season flag, points and goal-margin form, centered
    projected rank, then win-vs-loss effects on first place, top six and
    avoidance of the bottom three. Thresholds are proxies, not official rules.
    """
    from ..ratings.standings import score_points

    teams, score, days = map(np.asarray, (teams, goals, days))
    if teams.shape != (len(days), 2) or teams.dtype.kind not in "iu" or days.ndim != 1:
        raise ValueError("Expected a pair of team indices for each day")
    n, rounds = team_count, scheduled
    if (
        not isinstance(n, (int, np.integer))
        or n < 7
        or teams.min(initial=0) < 0
        or teams.max(initial=0) >= n
    ):
        raise ValueError("Use a complete roster of at least seven teams")
    if days.dtype.kind not in "iu" or (days[1:] < days[:-1]).any() or (teams[:, 0] == teams[:, 1]).any():
        raise ValueError("Expected distinct clubs and sorted integer days")
    if (
        score.shape != teams.shape
        or not np.isfinite(score).all()
        or (score < 0).any()
        or (score != np.floor(score)).any()
    ):
        raise ValueError("Expected complete home and away regulation scores")
    if (
        not isinstance(rounds, (int, np.integer))
        or rounds < 1
        or (np.bincount(teams.ravel().astype(int)) > rounds).any()
    ):
        raise ValueError("Inconsistent matches per team")
    values = np.zeros((len(days), 2, 9))
    score = score.astype(float)
    gap = score - score[:, ::-1]
    row = np.arange(len(days))
    updates = np.zeros((len(days), n, 3), dtype=np.int32)
    updates[row[:, None], teams, 0] = 1
    updates[row[:, None], teams, 1] = score_points(score, score[:, ::-1])
    updates[row[:, None], teams, 2] = gap
    ready = days + 1 if admission_days is None else np.asarray(admission_days)
    if ready.shape != days.shape or ready.dtype.kind not in "iu" or (ready <= days).any():
        raise ValueError("Expected one later admission day per fixture")
    order = np.argsort(ready, kind="stable")
    updates = updates[order]
    table = np.concatenate((np.zeros_like(updates[:1]), updates.cumsum(axis=0, dtype=np.int32)))
    played, points, margin = np.moveaxis(table[np.searchsorted(ready[order], days, side="right")], 2, 0)
    projected = 20 * points + 27 * (rounds - played)
    for side in (0, 1):
        a, b = teams[:, side], teams[:, 1 - side]
        own = projected[row, a]
        rank = 1 + (projected > own[:, None]).sum(1) + 0.5 * ((projected == own[:, None]).sum(1) - 1)
        games = played[row, a]
        left = rounds - games
        values[:, side, :6] = np.column_stack(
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
                _normal_cdf((own[:, None] + delta - lines) / (20 * np.sqrt(1 + 3.4 * (left[:, None] - 1))))
            )
        values[:, side, 6:] = 3 * (tails[0] - tails[1])
    return values.astype("f")
