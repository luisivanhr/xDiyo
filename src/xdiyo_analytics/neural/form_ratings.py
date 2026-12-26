"""Run xDiyo's Gamma model at daily cutoffs with joint kickoff updates."""

from collections import defaultdict
from itertools import groupby

import numpy as np

from ..ratings.bayesian_core import (
    BayesianParameters,
    initial_home,
    initial_team,
    update_matches,
)

ROLES = ("retained", "promoted", "relegated", "unknown")


def replay(data, settings):
    """Read every pregame state for a day before admitting that day's scores."""
    parameters = BayesianParameters(**settings)
    rosters = defaultdict(dict)
    for (when, club, league, role), year in zip(
        data["membership"].tolist(), data["member_year"].tolist(), strict=True
    ):
        roster = rosters[league, year]
        if role not in range(len(ROLES)) or club in roster:
            raise ValueError("Expected one movement per annual roster entry")
        roster[club] = when, ROLES[role]

    days = defaultdict(list)
    columns = ("issue", "league", "year", "kick", "teams", "goals")
    for i, (day, league, year, t, (a, b), (x, y)) in enumerate(
        zip(*(data[k].tolist() for k in columns), strict=True)
    ):
        days[day, league, year].append((t, i, a, b, int(x), int(y)))
    if len({(day, league) for day, league, _ in days}) != len(days):
        raise ValueError("Overlapping annual seasons within a league day")

    states, homes, years = {}, {}, {}
    out = np.empty((len(data["kick"]), 2, 2))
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
