"""Run xDiyo's Gamma model at daily cutoffs with joint kickoff updates."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from .bayesian_core import (
    BayesianParameters,
    initial_home,
    initial_team,
    update_matches,
)

ROLES = ("retained", "promoted", "relegated", "unknown")


def daily_bayesian_means(*, kick, league, year, teams, goals, membership, member_year, parameters):
    """Pregame Gamma means, with all results of a UTC day released together.

    Use UTC nanoseconds, annual league and year vectors, paired team IDs,
    paired regulation scores and roster rows (entry_ns, club, league, role)
    with an aligned year vector. Roles 0/1/2/3 denote retained, promoted,
    relegated and unknown. The result is (fixture, side, attack/defence).
    All teams at one kickoff are updated jointly by the native Gamma model.
    """
    if not isinstance(parameters, BayesianParameters):
        raise TypeError("Supply BayesianParameters")
    kick, league, year, teams, goals, membership, member_year = map(
        np.asarray, (kick, league, year, teams, goals, membership, member_year)
    )
    n = len(kick)
    if (
        kick.shape != league.shape
        or kick.shape != year.shape
        or kick.shape != (n,)
        or teams.shape != (n, 2)
        or goals.shape != teams.shape
        or membership.shape[1:] != (4,)
        or member_year.shape != (len(membership),)
        or any(a.dtype.kind not in "iu" for a in (kick, league, year, teams, membership, member_year))
        or not np.isfinite(goals).all()
        or (goals < 0).any()
        or (goals != np.rint(goals)).any()
    ):
        raise ValueError("Invalid fixture, roster or goal inputs")
    day_ns = 86_400_000_000_000
    issue = kick // day_ns * day_ns
    rosters = defaultdict(dict)
    for (when, club, comp, role), season in zip(membership.tolist(), member_year.tolist(), strict=True):
        roster = rosters[comp, season]
        if role not in range(len(ROLES)) or club in roster:
            raise ValueError("Expected one movement per annual roster entry")
        roster[club] = when, ROLES[role]

    days = defaultdict(list)
    columns = (issue, league, year, kick, teams, goals)
    for i, (day, league, year, t, (a, b), (x, y)) in enumerate(
        zip(*(a.tolist() for a in columns), strict=True)
    ):
        days[day, league, year].append((t, i, a, b, int(x), int(y)))
    if len({(day, league) for day, league, _ in days}) != len(days):
        raise ValueError("Overlapping annual seasons within a league day")

    states, homes, years = {}, {}, {}
    out = np.empty((n, 2, 2))
    for (day, league, year), games in sorted(days.items()):
        roster = rosters[league, year]
        if years.get(league) != year:
            if league in years and years[league] >= year:
                raise ValueError("Overlapping annual phases")
            years[league] = year
            homes[league] = (
                homes[league].discount(parameters.home_season_discount)
                if league in homes
                else initial_home(parameters)
            )
            previous = states.get(league, {})
            states[league] = {
                club: previous[club].discount(parameters.season_discount)
                if role == "retained" and club in previous
                else initial_team(parameters, role)
                for club, (_, role) in roster.items()
            }
        teams = states[league]
        for _, i, a, b, _, _ in games:
            for side, club in enumerate((a, b)):
                if roster[club][0] > day:
                    raise ValueError("Club has not entered the league at the query time")
                out[i, side] = teams[club].attack.mean, teams[club].defence.mean

        for _, fixtures in groupby(sorted(games), key=lambda row: row[0]):
            batch = [(a, b, x, y) for _, _, a, b, x, y in fixtures]
            active = [club for a, b, _, _ in batch for club in (a, b)]
            if len(set(active)) != len(active):
                raise ValueError("A team cannot play twice at one kickoff")
            priors = {club: teams[club].discount(parameters.team_discount) for club in active}
            prior_home = homes[league].discount(parameters.home_discount ** len(batch))
            updated, homes[league], info = update_matches(
                priors, prior_home, batch, parameters, max_iterations=500
            )
            if not info["converged"]:
                raise ArithmeticError("Bayesian team-form update failed to converge")
            teams.update(updated)
    return out
