"""Fixed-size appearance windows for team histories and paired fixture data."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from ..data.availability import DEFAULT_RESULT_DELAY_MINUTES
from .history import _eligible_history_index, form_availability


@dataclass(frozen=True)
class AppearanceWindows:
    """Positions in the input history, most recent first. -1 is padding.

    Missing observations consume their slots. A common eligibility mask can
    require a complete fixture across multiple statistics and both teams.
    """

    positions: np.ndarray

    def __post_init__(self):
        p = np.asarray(self.positions)
        if p.ndim != 2 or p.shape[1] == 0 or p.dtype.kind != "i" or np.any(p < -1) or np.any(p >= len(p)):
            raise ValueError("Expected a matrix of valid history positions or -1")
        p = p.copy()
        p.flags.writeable = False
        object.__setattr__(self, "positions", p)

    def mean_count(self, values, *, valid=None):
        """Return two aligned vectors. Empty windows have NaN mean and zero count."""
        values = np.asarray(values, dtype=float)
        if values.shape != (len(self.positions),) or np.isinf(values).any():
            raise ValueError("Expected one finite or missing observation per history row")
        if valid is not None:
            valid = np.asarray(valid)
            if valid.dtype.kind != "b" or valid.shape != values.shape:
                raise ValueError("Expected a boolean mask matching the history")
            values = np.where(valid, values, np.nan)
        sample = np.append(values, np.nan)[self.positions]
        count = np.isfinite(sample).sum(1)
        avg = np.divide(np.nansum(sample, axis=1), count, where=count > 0, out=np.full(len(values), np.nan))
        return avg, count

    def paired_means(self, values, *, valid=None):
        """Return means and counts in (fixture, side, for/against) order.

        Requires consecutive home then away history rows for each fixture.
        A fixture mask, when supplied, excludes both sides after selection.
        """
        observations = np.asarray(values, dtype=float)
        if len(self.positions) % 2 or observations.shape != (len(self.positions) // 2, 2):
            raise ValueError("Expected one home/away pair per fixture")
        if valid is not None:
            if np.shape(valid) != (len(observations),):
                raise ValueError("Expected one availability flag per fixture")
            valid = np.repeat(valid, 2)
        own = self.mean_count(observations.ravel(), valid=valid)
        other = self.mean_count(observations[:, ::-1].ravel(), valid=valid)
        return tuple(np.stack(pair, axis=1).reshape(-1, 2, 2) for pair in zip(own, other, strict=True))


def appearance_windows(
    history,
    window,
    *,
    group_by=("team_id", "competition_id"),
    cutoffs=None,
    available_at=None,
    result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES,
    head_to_head=False,
    venue="all",
):
    """Bounded equivalent of eligible_history_rows for repeated numeric reductions.

    Input is the standard two-row team history. Windows count appearances
    before testing any individual field for missingness. Historical ties
    follow input order. Query, release, venue and identity rules are shared
    with evaluate_features.
    """
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
        raise ValueError("window must be a positive integer")
    available_at = form_availability(history, available_at, result_delay_minutes)
    rows = _eligible_history_index(
        history,
        group_by=group_by,
        head_to_head=head_to_head,
        cutoffs=cutoffs,
        available_at=available_at,
        venue=venue,
    )
    positions = np.full((len(rows), window), -1, dtype=np.int32)
    for i in range(len(rows)):
        prior = rows.window(i, window)
        positions[i, : len(prior)] = prior[::-1]
    return AppearanceWindows(positions)


def game_state_summary(windows, goals, attempts, minutes, minimum=10):
    """Paired historical game state and a fixture-level minimum support mask.

    Input goals and attempts have one home/away pair per fixture. Minutes
    come from data.regulation_minutes. A usable match needs both teams'
    goals, attempts and verified lead and dismissal timelines. Within
    each history, return goals, attempts, fraction leading and fraction
    a player down, alternating for and against for each metric.
    """
    if type(minimum) is not int or not 1 <= minimum <= windows.positions.shape[1]:
        raise ValueError("minimum must be between one and the window length")
    goals, attempts, minutes = map(np.asarray, (goals, attempts, minutes))
    if goals.shape != attempts.shape or minutes.shape != (len(goals), 2, 2):
        raise ValueError("Mismatched scores, attempts or timelines")
    supported = (
        ((minutes >= 0) & (minutes <= 90)).all((1, 2))
        & np.isfinite(attempts).all(1)
        & np.isfinite(goals).all(1)
    )
    fields = (goals, attempts, minutes[:, 0] / 90, minutes[:, 1] / 90)
    summaries = [windows.paired_means(field, valid=supported) for field in fields]
    return np.concatenate([v for v, _ in summaries], axis=2), summaries[0][1].min((1, 2)) >= minimum
