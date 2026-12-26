"""Composable feature expressions and their chronological evaluator."""

from .expressions import (
    EMA, H2H, ForAgainst, IsHome, Lag, NormalizedStanding,
    RollingMean, RollingStd, RollingSkewness, RollingZScore, Stat, MatchScore,
)
from .standings import DerivedStandings
from .countdown import SeasonCountdown
from .evaluation import evaluate_features
from .inspector import HistoryInspector
from .history import eligible_history_rows, league_season_team_counts
from .ratings import BayesianFixture, BayesianRating, Rating, MatchResultGlicko, StatGlicko
from .league import League, LeaveOneOut, LeaguePopulation
from .warmup import WarmStart, SeededEMA, Hard, LinearFade, ObservationCount, blend_moments
from .transitions import build_team_seasons, TransitionContext
from .composition import Abs, Column, Constant, Sum, Product, Difference, Ratio, combine_features, IdentityIndicators
from .contextual import RestDays, CalendarFeature, SeasonProgress, evaluate_context_features
from .presets import FeatureBankPreset
from .preparation import NumericFeatures, IdentityFeatureSpec
from .spatial import Heatmap, RegionMass, heatmap_grid
from .point_geometry import SpatialPointSummary
from .spatial_distribution import SpatialEntropy, SpatialConcentration
from .spatial_distance import SpatialHistoricalDeviation, SpatialFixtureDistance
from .movement import TeamMovement
from .binned import BinnedAggregate, FixedBins, QuantileBins
from .weighted import RollingWeightedMean

__all__ = [
    "BinnedAggregate", "FixedBins", "QuantileBins",
    "DerivedStandings", "SeasonCountdown",
    "RollingWeightedMean", "HistoryInspector",
    "SpatialHistoricalDeviation", "SpatialFixtureDistance",
    "TeamMovement",
    "RegionMass", "SpatialPointSummary", "SpatialEntropy", "SpatialConcentration",
    "Stat", "MatchScore", "ForAgainst", "H2H", "IsHome", "NormalizedStanding", "Lag",
    "RollingMean", "RollingStd", "RollingSkewness", "RollingZScore", "EMA", "evaluate_features",
    "eligible_history_rows", "league_season_team_counts",
    "Rating", "MatchResultGlicko", "StatGlicko", "BayesianRating", "BayesianFixture",
    "League", "LeaveOneOut", "LeaguePopulation", "WarmStart", "SeededEMA",
    "Hard", "LinearFade", "ObservationCount", "blend_moments",
    "build_team_seasons", "TransitionContext",
    "Abs", "Column", "Constant", "Sum", "Product", "Difference", "Ratio", "combine_features", "IdentityIndicators",
    "RestDays", "CalendarFeature", "SeasonProgress", "evaluate_context_features", "FeatureBankPreset",
    "NumericFeatures", "IdentityFeatureSpec",
    "Heatmap", "heatmap_grid",
]

from .appearances import AppearanceWindows, appearance_windows, game_state_summary
__all__ += ["AppearanceWindows", "appearance_windows", "game_state_summary"]

from .seasonal_counts import seasonal_count_contrasts
__all__ += ["seasonal_count_contrasts"]

from .table_pressure import projected_table_features
__all__ += ["projected_table_features"]

from .changes import lagged_cusum
__all__ += ["lagged_cusum"]

from .form import (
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
__all__ += [
    "RegulationGoals",
    "RegulationExposure",
    "ScorePoints",
    "AppearanceWindow",
    "GameStateSummary",
    "SeasonalCountContrast",
    "ProjectedTable",
    "DailyBayesianMeans",
    "TeamSpells",
    "DecayedTeamHistory",
    "OpponentWalk",
    "LaggedCUSUM",
]
