"""Regression cases for midnight forecasts and delayed football results."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.data.availability import daily_admission, delayed_results
from xdiyo_analytics.features import projected_table_features, seasonal_count_contrasts
from xdiyo_analytics.graphs import decayed_team_history, opponent_walk, team_spells
from xdiyo_analytics.neural.form_data import partition
from xdiyo_analytics.neural.form_signals import inner_windows, weekly_evidence
from xdiyo_analytics.neural.team_form import TeamFormHistory
from xdiyo_analytics.ratings import BayesianParameters, daily_bayesian_means

DAY = 86_400_000_000_000
MIN = 60_000_000_000


def test_daily_boundary_equality_and_reviewed_floor():
    kick = np.array([DAY - 120 * MIN, DAY - 120 * MIN + 1, DAY])
    np.testing.assert_equal(daily_admission(kick), [DAY, 2 * DAY, 2 * DAY])
    np.testing.assert_equal(daily_admission(kick, result_delay_minutes=0), [DAY, DAY, 2 * DAY])
    metadata = pd.DataFrame(
        {"result_available_at": pd.to_datetime([None, 3 * DAY, DAY + MIN], unit="ns", utc=True)}
    )
    release = delayed_results(metadata, pd.Series(pd.to_datetime(kick, unit="ns", utc=True)))
    np.testing.assert_equal(
        release.astype("datetime64[ns, UTC]").to_numpy(dtype="int64"), [DAY, 3 * DAY, DAY + 120 * MIN]
    )
    assert TeamFormHistory().result_delay_minutes == 120
    for invalid in (-1, True, 1.5, "120", None):
        with pytest.raises(ValueError, match="result_delay_minutes"):
            TeamFormHistory(result_delay_minutes=invalid)


def test_late_kickoff_cannot_change_next_issue_but_enters_later():
    kick = np.array([12 * 60 * MIN, 2 * DAY - 30 * MIN, 2 * DAY + MIN, 3 * DAY + MIN])
    n = len(kick)
    teams = np.tile([0, 1], (n, 1))
    membership = np.array([[0, 0, 1, 0], [0, 1, 1, 0]])
    league = np.ones(n, int)
    scores = np.array([[1, 2], [3, 0], [1, 1], [2, 1]])
    ids = np.arange(n)
    year = np.full(n, 2024)

    def replay(delay):
        kwargs = dict(result_delay_minutes=delay)
        calendar = team_spells(kick, teams, membership, **kwargs)
        table = projected_table_features(
            teams,
            scores,
            kick // DAY,
            team_count=8,
            scheduled=14,
            admission_days=calendar["admission"] // DAY,
        )
        ratings = daily_bayesian_means(
            kick=kick,
            league=league,
            year=year,
            teams=teams,
            goals=scores,
            membership=membership,
            member_year=year[:2],
            parameters=BayesianParameters(),
            **kwargs,
        )
        contrasts = seasonal_count_contrasts(
            ids, kick, teams, league, year, league, ids, scores, **kwargs
        )[0]
        graph = opponent_walk(ids, kick, teams, league, scores, membership, **kwargs)
        levels, _ = decayed_team_history(calendar, scores.reshape(-1, 1))
        return table, ratings, contrasts, graph, levels

    old = replay(0)
    original = replay(120)
    scores[1, 0] += 1
    changed = replay(120)
    immediate = replay(0)
    for a, b, c, d in zip(original, changed, old, immediate, strict=True):
        np.testing.assert_equal(a[:3], b[:3])
        assert not np.allclose(a[3], b[3], equal_nan=True)
        assert not np.allclose(c[2], d[2], equal_nan=True)


def test_delayed_match_does_not_hide_an_intervening_result():
    kick = np.arange(4) * DAY + MIN
    calendar = team_spells(
        kick,
        np.tile([0, 1], (4, 1)),
        np.array([[0, 0, 1, 0], [0, 1, 1, 0]]),
        available_at=np.array([3 * DAY, 2 * DAY, 3 * DAY, 4 * DAY]),
    )
    np.testing.assert_equal(calendar["last"][::2], [-1, -1, 2, 4])
    levels, mass = decayed_team_history(calendar, np.ones((8, 1)))
    assert levels[1].sum() == 0 and mass[2, 0, 0] < 1 and mass[3, 0, 0] > 2.5


def test_missing_or_rescheduled_future_round_cannot_rewrite_an_earlier_issue():
    n = 7
    ids = np.arange(n)
    rounds = ids.copy()

    def compute():
        return seasonal_count_contrasts(
            ids,
            ids * DAY + 1,
            np.tile([1, 2], (n, 1)),
            np.ones(n, int),
            np.array([2023, 2023, 2024, 2024, 2024, 2024, 2024]),
            np.zeros(n, int),
            rounds,
            np.c_[ids + 1, ids[::-1]],
            window=4,
        )

    original = compute()
    for future in (-1, 2):
        rounds[5] = future
        revised = compute()
        for a, b in zip(original, revised, strict=True):
            np.testing.assert_equal(a[:6], b[:6])
        assert bool(revised[2][-1]) == (future == -1)


def test_outer_and_inner_training_labels_use_cutoff_including_equality():
    start = np.datetime64("2022-05-30", "ns").astype(np.int64)
    panel = dict(
        days=np.arange(5), dev0_tr=[0, 4], dev0_te=[4, 5], release=start + np.array([-1, 1, 0, 1])
    )
    tr, te = partition(panel, 0)
    np.testing.assert_equal(tr, [0, 2])
    np.testing.assert_equal(te, [4])
    days = np.arange(24)
    release = (days + 1) * DAY
    release[6] = 8 * DAY + 1
    blocks = list(inner_windows(days, days, release))
    assert 6 not in blocks[0][0] and 7 in blocks[0][0] and 6 in blocks[1][0]


def test_late_sunday_result_waits_an_extra_week_for_monday_evidence():
    t = SimpleNamespace(
        days=np.array([4, 10, 11, 18]),
        league=np.ones(4, int),
        release=np.array([5 * DAY, 11 * DAY + 1, 12 * DAY, 19 * DAY]),
        part=np.zeros(4, int),
        recorded=np.zeros((4, 2, 5)),
        expected=np.zeros((4, 15)),
        strength=np.ones((4, 5)),
        sd=np.ones((4, 15)),
        cov=np.eye(5)[None, None],
    )

    def score():
        return weekly_evidence(t, np.ones(4))[-1]

    before = score()
    t.recorded[1, 0] = 4
    after = score()
    assert before[0] == after[0] and before[1] != after[1]
    t.release[1] = 11 * DAY
    assert score()[0] != after[0]


def test_specialist_history_and_nonbaseline_penalty():
    torch = pytest.importorskip("torch")
    from xdiyo_analytics.neural.form_specialists import _gate_penalty, _past

    device = "cuda" if torch.cuda.is_available() else "cpu"
    theta = torch.tensor([[9.0, 1.0, 2.0, -3.0]], device=device, requires_grad=True)
    loss = _gate_penalty(theta)
    loss.backward()
    assert loss.item() == 14
    assert theta.grad.tolist() == [[0.0, 2.0, 4.0, -6.0]]
    d = dict(last=np.arange(8), blocks=[np.arange(0, 8, 2), np.arange(1, 8, 2)])
    t = SimpleNamespace(
        ids=np.arange(4), days=np.arange(4), release=np.array([DAY, 2 * DAY + 1, 3 * DAY, 4 * DAY])
    )
    past = _past(d, t)
    np.testing.assert_equal(past[4, :2], [0, -1])
    np.testing.assert_equal(past[6, :3], [4, 2, 0])


def test_base_features_and_pressure_without_scipy():
    code = """
import sys
sys.modules["scipy"] = None
from xdiyo_analytics.features import RollingMean, Stat, evaluate_features, projected_table_features
import numpy as np
import pandas as pd
key = "team::ALL::G::m::value"
frame = pd.DataFrame({
    "team_id": 1, "competition_id": 1, "season_id": 1, "event_id": [1, 2, 3, 4],
    "kickoff_at": pd.date_range("2024-02-01", periods=4, tz="UTC"),
    "side": "home", "status": "finished", key: [2., 4., 8., 99.],
})
frame.attrs["stat_columns"] = {key: dict(role="team", period="ALL", group_name="G", key="m", field="value")}
op = RollingMean(Stat("ALL", "G", "m"), window=2, min_periods=1)
actual = evaluate_features(frame, {"recent": op})["recent"]
expected = frame[key].shift(1).rolling(2, min_periods=1).mean()
np.testing.assert_allclose(actual.to_numpy(dtype=float, na_value=np.nan), expected, equal_nan=True)
values = projected_table_features(np.array([[0,1],[1,0]]),np.array([[2,1],[0,0]]),
                                  np.array([1,2]),team_count=8,scheduled=14)
assert np.isfinite(values).all()
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_direct_appearance_helper_respects_delay():
    from xdiyo_analytics.features import appearance_windows

    frame = pd.DataFrame(dict(
        kickoff_at=pd.to_datetime([DAY - MIN, DAY + MIN], utc=True, unit="ns"),
        event_id=[11, 12], status="finished", team_id=3, competition_id=5,
    ))
    assert appearance_windows(frame, 1).positions[1, 0] == -1
    assert appearance_windows(frame, 1, result_delay_minutes=2).positions[1, 0] == 0
