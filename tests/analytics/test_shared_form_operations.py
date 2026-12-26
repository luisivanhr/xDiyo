"""Public operations can be used without importing or fitting a neural model."""

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.features import (
    appearance_windows,
    eligible_history_rows,
    lagged_cusum,
    projected_table_features,
    seasonal_count_contrasts,
)
from xdiyo_analytics.graphs import decayed_team_history, opponent_walk, team_spells
from xdiyo_analytics.ratings import score_points

DAY = 86_400_000_000_000


@pytest.mark.parametrize("venue", ("all", "home", "same"))
def test_windows_match_native_rules_with_ties_delays_and_other_groups(venue):
    n = 120
    days = np.arange(n) // 2
    frame = pd.DataFrame(
        dict(
            team_id=7,
            competition_id=1 + (days % 9 == 0),
            event_id=np.arange(n),
            side=np.where(np.arange(n) % 2, "home", "away"),
            status=np.where(np.arange(n) % 7, "finished", "scheduled"),
            kickoff_at=pd.to_datetime(days, unit="D", utc=True),
            released=pd.to_datetime(days + np.arange(n) % 3, unit="D", utc=True),
        )
    )
    frame.index = frame.index[::-1]
    options = dict(
        group_by=("team_id", "competition_id", "side")
        if venue == "same"
        else ("team_id", "competition_id"),
        available_at="released",
    )
    expected = eligible_history_rows(frame, **options)
    actual = appearance_windows(frame, 4, venue=venue, available_at="released")
    for row, indices in enumerate(expected):
        if venue == "home":
            indices = indices[frame.side.iloc[indices].eq("home").to_numpy()]
        used = actual.positions[row]
        np.testing.assert_array_equal(used[used >= 0], indices[-4:][::-1])
    with pytest.raises(ValueError):
        actual.positions[2, 0] = 0
    with pytest.raises(ValueError):
        appearance_windows(frame, False)


def test_missing_in_paired_windows_keeps_slot_and_masks_both_directions():
    frame = pd.DataFrame(
        dict(
            team_id=[5, 7, 7, 5, 5, 7, 7, 5],
            competition_id=1,
            event_id=np.repeat(np.arange(4), 2),
            status="finished",
            kickoff_at=pd.to_datetime(np.repeat(np.arange(4), 2), unit="D", utc=True),
        )
    )
    windows = appearance_windows(frame, 2)
    values = np.array([[90, 80], [5, 3], [7, 2], [0, 0]])
    means, counts = windows.paired_means(values, valid=[True, True, False, True])
    np.testing.assert_array_equal(means[-1], [[5, 3], [3, 5]])
    assert (counts[-1] == 1).all()
    assert not counts[0].any()
    assert np.isnan(means[0]).all()


def test_generic_count_contrast_is_pregame_and_signed():
    n = 6
    pair = np.tile([1, 2], (n, 1))
    values = np.array([[5, 2], [4, 6], [1, 2], [10, 2], [2, 1], [4, 2]])

    def calc():
        return seasonal_count_contrasts(
            np.arange(n),
            np.arange(n) * DAY + 1,
            pair,
            np.ones(n, int),
            np.repeat([2021, 2022], 3),
            np.zeros(n, int),
            np.array([1, 2, 3, 1, 2, 3]),
            values,
            window=2,
        )

    base, closed, weekly = calc()
    assert not weekly.any()
    np.testing.assert_array_equal(closed, [0, 1, 2, 0, 1, 2])
    # Prior season mean differences are zero. The whole prior must have weight one here.
    np.testing.assert_allclose(base[3], [0, 0], atol=1e-15)
    values[-1] = 99
    np.testing.assert_array_equal(base, calc()[0])
    pair[-1] = [2, 1]
    np.testing.assert_array_equal(calc()[0][-1], -base[-1])
    assert abs(base[-1, 0]) > 0


def test_table_excludes_whole_issue_day():
    sides = np.array([[0, 1], [2, 3], [1, 2], [3, 0]])
    scores = np.array([[0, 0], [5, 0], [1, 0], [0, 1]])

    def table():
        return projected_table_features(sides, scores, [1, 1, 2, 2], team_count=8, scheduled=14)

    base = table()
    scores[0] = [4, 0]
    np.testing.assert_array_equal(base[:2], table()[:2])
    assert not np.array_equal(base[2:], table()[2:])
    assert score_points(0, 1) == 0 and score_points(1, 1) == 1 and score_points(2, 1) == 3


def test_movement_splits_memory_and_custom_channel_width():
    pairs = np.tile([11, 12], (3, 1))
    members = np.array([[0, 11, 1, 0], [0, 12, 1, 0], [2 * DAY, 11, 1, 1], [2 * DAY, 12, 1, 0]])
    cal = team_spells(np.arange(3) * DAY + 1, pairs, members)
    bank, support = decayed_team_history(cal, np.ones((6, 2)), half_lives=(30, 90))
    assert bank.shape == (3, 2, 2, 2)
    assert not support[0].any()
    assert not support[2, 0].any()
    assert support[2, 1].min() > 0
    assert cal["last"][4] == -1
    with pytest.raises(ValueError):
        decayed_team_history(cal, np.ones((6, 2)), half_lives=(0,))


def test_walk_uses_earlier_opponents_and_accepts_goals_only():
    teams = np.array([[1, 2], [2, 3], [1, 3]])
    goals = np.array([[1.0, 0.0], [1.0, 3.0], [0.0, 2.0]])

    def apply():
        return opponent_walk(
            np.arange(3),
            np.arange(3) * DAY + 1,
            teams,
            np.ones(3, int),
            goals,
            np.array([[0, i, 1, 0] for i in (1, 2, 3)]),
        )

    result = apply()
    assert result.shape == (3, 2, 3)
    assert not result[0].any()
    assert result[2, 0, 0] < 0
    goals[-1] = [30, 1]
    np.testing.assert_array_equal(apply(), result)


def test_lagged_cusum_excludes_own_evidence():
    flags = lagged_cusum([2, 2, 2, 2, 5, 5], [4, 4, 0, -9, 8, np.nan])
    np.testing.assert_array_equal(flags, [False, False, True, True, False, True])
    with pytest.raises(ValueError):
        lagged_cusum([1], [1], threshold=0)
