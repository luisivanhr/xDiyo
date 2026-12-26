"""Daily memory for paired team observations with explicit roster boundaries."""

from math import exp2

import numpy as np

from ..data.availability import DEFAULT_RESULT_DELAY_MINUTES, daily_admission

DAY = 86_400_000_000_000


def team_spells(
    kickoff_ns, teams, membership, *, result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES, available_at=None
):
    """Construct reusable team history indices on the UTC midnight calendar.

    Supply integer nanosecond kickoffs, home/away ID pairs, and annual roster
    rows (entry_ns, team_id, league_id, movement) ordered by entry per club.
    Codes 1 and 2 mean promoted and relegated. Other codes keep history
    unless the league changes. Each team can appear at most once per UTC day.

    Returns dense team/roster IDs, prior row links and disjoint appearance
    blocks. Directed rows alternate home and away in input fixture order.
    The two clocks store elapsed days and intervening season boundaries.
    """
    kickoff_ns, teams, membership = map(np.asarray, (kickoff_ns, teams, membership))
    if (
        kickoff_ns.ndim != 1
        or not len(kickoff_ns)
        or teams.shape != (len(kickoff_ns), 2)
        or membership.shape[1:] != (4,)
        or any(v.dtype.kind != "i" for v in (kickoff_ns, teams, membership))
    ):
        raise ValueError("Expected signed integer timestamps, team pairs and four-column roster")
    members = membership.copy()
    names = np.unique(np.r_[teams.ravel(), members[:, 1]])
    members[:, 1] = np.searchsorted(names, members[:, 1])
    team = np.searchsorted(names, teams.ravel())
    kick = np.repeat(kickoff_ns, 2)
    cutoff = kick // DAY * DAY
    admission = daily_admission(kickoff_ns, result_delay_minutes=result_delay_minutes, available_at=available_at)
    ready = np.repeat(admission, 2)
    previous = np.full(len(team), -1, dtype=np.int64)
    steps = np.zeros_like(previous)
    event = np.zeros((len(team), 2))
    query = np.zeros_like(event)
    order = np.lexsort((kick, team))
    spans = []
    for rows in np.split(order, np.flatnonzero(np.diff(team[order])) + 1):
        entered, _, league, role = members[members[:, 1] == team[rows[0]]].T
        if (np.diff(entered) <= 0).any():
            raise ValueError("Expected ordered and unique team entries")
        pos = np.searchsorted(entered, cutoff[rows], side="right")
        if np.any(pos < 1) or np.any(np.diff(cutoff[rows]) <= 0):
            raise ValueError("Ambiguous membership or multiple appearances on one day.")
        steps[rows] = pos
        moved = (np.diff(league) != 0) | np.isin(role[1:], [1, 2])
        spell = np.cumsum(np.r_[False, moved])[pos - 1]
        for block in np.split(rows, np.flatnonzero(np.diff(spell)) + 1):
            ordered = block[np.argsort(ready[block], kind="stable")]
            spans.append(ordered)
            event[block, 0] = (kick[block] - kick[block[0]]) / DAY
            # The source clock includes negative signed zeros. Preserve its floating-point order.
            elapsed = event[block, 0] / 180.0
            event[block, 1] = np.rint(np.log2(np.exp2(elapsed + steps[block] - steps[block[0]])) - elapsed)
            end = np.searchsorted(ready[ordered], cutoff[block], side="right")
            curr, past = block[end > 0], ordered[end[end > 0] - 1]
            previous[curr] = past
            query[curr, 0] = event[past, 0] + (cutoff[curr] - kick[past]) / DAY
            query[curr, 1] = event[past, 1] + steps[curr] - steps[past]
    values = dict(
        last=previous,
        admission=admission,
        step=steps,
        clock_event=event,
        query=query,
        teams=team.reshape(-1, 2),
        membership=members,
    )
    values["blocks"] = spans
    return dict(values, kick=kickoff_ns, days=kickoff_ns // DAY, n=len(names))


def _buckets(day):
    order = np.argsort(day, kind="stable")
    cuts = np.flatnonzero(np.diff(day[order])) + 1
    return dict(zip(np.unique(day), np.split(order, cuts), strict=True))


def decayed_team_history(calendar, observations, *, half_lives=(60, 180, 540), prior_mass=5.0):
    """Read the team states *before* each day, then admit its observations.

    calendar comes from team_spells. Observations are finite rows alternating
    home and away for a prefix of fixtures. Return levels (match, side, field,
    half-life) and support (match, side, half-life). Half-lives use days.
    Retaining a team halves its state, while movement resets the state.
    """
    d = calendar
    observations = np.asarray(observations)
    if (
        observations.ndim != 2
        or not len(observations)
        or len(observations) % 2
        or len(observations) > 2 * len(d["kick"])
        or not np.isfinite(observations).all()
    ):
        raise ValueError("Expected paired finite observations for a fixture prefix")
    n, channels = len(observations) // 2, observations.shape[1]
    scales = tuple(half_lives)
    if not scales or not all(np.isfinite(t) and t > 0 for t in (*scales, prior_mass)):
        raise ValueError("Expected positive finite half-lives and prior mass")
    entered, team, league, role = d["membership"].T
    days = d["days"][:n]
    entries = _buckets((entered - 1) // DAY + 1)
    issue = _buckets(days)
    releases = _buckets(np.repeat(d["admission"][:n] // DAY, 2))
    kicks = np.repeat(d["kick"][:n], 2)
    receiver = d["teams"][:n].ravel()
    mass = np.zeros((d["n"], len(scales)))
    sums = np.zeros((d["n"], channels, len(scales)))
    current = np.zeros(d["n"], int)
    count = np.zeros_like(current)
    reset = np.zeros_like(current)
    levels = np.empty((n, 2, channels, len(scales)), np.float32)
    support = np.empty((n, 2, len(scales)))
    timeline = sorted(set(entries) | set(issue) | set(releases))
    last = timeline[0]
    final_issue = days.max()  # postponed fixtures can interrupt storage order
    for day in timeline:
        if day > final_issue:
            break
        decay = np.array([exp2(-int(day - last) / t) for t in scales])
        mass *= decay
        sums *= decay
        last = day
        for j in entries.get(day, ()):
            i = team[j]
            leave = count[i] and (league[j] != current[i] or role[j] in (1, 2))
            if leave:
                reset[i] = entered[j]
            mass[i] *= 0.0 if leave else 0.5
            sums[i] *= 0.0 if leave else 0.5
            current[i] = league[j]
            count[i] += 1
        if day in releases:
            j = releases[day]
            i = receiver[j]
            changes = count[i] - d["step"][j]
            if (changes < 0).any() or (kicks[j] >= day * DAY).any():
                raise ValueError("Historical membership or release after issue.")
            age = (day * DAY - kicks[j]) / DAY
            weight = np.stack([np.exp2(-age / t) for t in scales], 1)
            weight *= (np.power(0.5, changes) * (kicks[j] >= reset[i]))[:, None]
            np.add.at(mass, i, weight)
            np.add.at(sums, i, observations[j, :, None] * weight[:, None, :])
        if day in issue:
            j = issue[day]
            i = d["teams"][j]
            support[j] = mass[i]
            levels[j] = sums[i] / (prior_mass + mass[i])[..., None, :]
    return levels, support
