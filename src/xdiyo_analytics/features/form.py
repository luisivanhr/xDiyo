"""Team histories available to every model using the ordinary feature evaluator."""

from dataclasses import dataclass
from math import isfinite

from .expressions import Expr

SIDES = ("for", "against")
PRESSURE = (
    "progress",
    "urgency",
    "last_six",
    "points_form",
    "margin_form",
    "projected_rank",
    "first_place",
    "top_six",
    "survival",
)
GAME_FIELDS = ("goals", "attempts", "leading_share", "player_down_share", "supported")


class FormFeature(Expr):
    """A feature computed from paired appearances or historical observations."""

    def __post_init__(self):
        for field, choices in getattr(self, "choices", {}).items():
            if getattr(self, field) not in choices:
                raise ValueError(f"{type(self).__name__} requires {field} in {choices}")
        for key in ("window", "minimum", "meetings"):
            if hasattr(self, key) and (type(getattr(self, key)) is not int or getattr(self, key) < 1):
                raise ValueError(f"{key} must be a positive integer")
        if hasattr(self, "minimum") and self.minimum > self.window:
            raise ValueError("minimum cannot exceed window")
        for key in ("threshold", "half_life", "prior_mass", "center", "scale"):
            if hasattr(self, key):
                value = getattr(self, key)
                if (
                    type(value) not in (int, float)
                    or not isfinite(value)
                    or (key != "center" and value <= 0)
                ):
                    raise ValueError(f"Invalid {key}")
        if hasattr(self, "source") and not isinstance(self.source, Expr):
            raise ValueError("Select an observed source")


class FormObservation(FormFeature):
    """An observed value, never a standalone predictor."""

    choices = {"side": SIDES}


@dataclass(frozen=True)
class RegulationGoals(FormObservation):
    """Goals in regulation time, excluding shootout kicks. Use inside a historical operator."""

    side: str = "for"


@dataclass(frozen=True)
class RegulationExposure(FormObservation):
    """Nominal minutes leading or a player down. Use inside a historical operator. Unverified timelines stay missing."""

    field: str = "leading"
    side: str = "for"
    choices = {"field": ("leading", "player_down"), "side": SIDES}


@dataclass(frozen=True)
class ScorePoints(FormObservation):
    """Ordinary 3/1/0 points from regulation goals. Use inside a historical operator."""

    side: str = "for"


@dataclass(frozen=True)
class AppearanceWindow(FormFeature):
    """Mean or observed count over previous match slots. Missing values consume a slot."""

    source: Expr
    window: int = 20
    output: str = "mean"
    venue: str = "all"
    choices = {"output": ("mean", "count"), "venue": ("all", "home", "away", "same")}


@dataclass(frozen=True)
class GameStateSummary(FormFeature):
    """Prior jointly complete games. Leading and player-down shares are fractions of 90 minutes."""

    field: str = "leading_share"
    side: str = "for"
    window: int = 20
    minimum: int = 10
    choices = {"field": GAME_FIELDS, "side": SIDES}


@dataclass(frozen=True)
class SeasonalCountContrast(FormFeature):
    """Signed home-minus-away z-score difference for a paired count. Uses prior UTC days and season-seeded EMA."""

    source: Expr
    side: str = "for"
    window: int = 20
    policy: str = "native"
    choices = {"side": SIDES, "policy": ("native", "weekly")}


@dataclass(frozen=True)
class ProjectedTable(FormFeature):
    """Pregame table pressure using prior UTC days. Choose how often every pair meets in a season."""

    field: str = "progress"
    meetings: int = 2
    choices = {"field": PRESSURE}


@dataclass(frozen=True)
class DailyBayesianMeans(FormFeature):
    """Pregame Gamma state before the UTC day. Teams at one kickoff update together."""

    field: str = "attack"
    parameters: object = None
    choices = {"field": ("attack", "defence")}

    def __post_init__(self):
        super().__post_init__()
        from ..ratings.bayesian_core import BayesianParameters

        if self.parameters is not None and not isinstance(self.parameters, BayesianParameters):
            raise TypeError("Expected ratings.BayesianParameters")


@dataclass(frozen=True)
class TeamSpells(FormFeature):
    """Appearances or rest since the last eligible match in the current spell. Movement resets the spell."""

    field: str = "appearances"
    choices = {"field": ("appearances", "rest_days", "boundaries")}


@dataclass(frozen=True)
class DecayedTeamHistory(FormFeature):
    """Exponentially decayed prior-day history. Retention halves memory and movement resets it. Missing observations add no support."""

    source: Expr
    half_life: float = 180.0
    prior_mass: float = 5.0
    output: str = "level"
    choices = {"output": ("level", "support")}


@dataclass(frozen=True)
class OpponentWalk(FormFeature):
    """Indirect opponent context from earlier UTC days. Use one count or goal channel. Missing pairs contribute zero difference."""

    source: Expr
    half_life: float = 180.0
    prior_mass: float = 5.0


@dataclass(frozen=True)
class LaggedCUSUM(FormFeature):
    """Switch regimes using signed historical evidence. League mode uses the home perspective. Only closed periods contribute."""

    source: Expr
    scope: str = "team"
    period: str = "week"
    center: float = 0.0
    scale: float = 1.0
    threshold: float = 8.0
    choices = {"scope": ("team", "league"), "period": ("day", "week")}


FORM_FEATURES = (
    RegulationGoals,
    RegulationExposure,
    ScorePoints,
    AppearanceWindow,
    GameStateSummary,
    SeasonalCountContrast,
    ProjectedTable,
    DailyBayesianMeans,
    TeamSpells,
    DecayedTeamHistory,
    OpponentWalk,
    LaggedCUSUM,
)
ROSTER = (ProjectedTable, DailyBayesianMeans, TeamSpells, DecayedTeamHistory, OpponentWalk)
INCIDENTS = (RegulationExposure, GameStateSummary)


def required_tables(nodes):
    """Collect dependencies before loading, including nested observed sources."""
    required = set()
    names = {"features." + op.__name__ for op in FORM_FEATURES}

    def visit(value):
        if isinstance(value, dict):
            key = value.get("component")
            if not isinstance(key, str):
                key = None
            if key in names:
                required.add("matches")
            if key in ("features." + op.__name__ for op in ROSTER):
                required.add("team_seasons")
            if key in ("features." + op.__name__ for op in INCIDENTS):
                required.update(("incidents", "statistics"))
            if key == "features.Stat":
                required.add("statistics")
            for child in value.values():
                visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)

    visit(nodes)
    return required if "matches" in required else set()
