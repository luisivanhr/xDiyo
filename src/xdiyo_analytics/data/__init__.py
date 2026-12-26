"""Inspect, load and select experiment tables."""

from .loading import SeasonData, load_season, load_seasons, load_season_table
from .inspection import inspect_season
from .selection import STAT_CATEGORIES, list_stat_bundles, select_stats
from .prediction import PredictionFixtures, load_prediction_fixtures, select_prediction_fixtures
from .movements import derive_movements, save_movement_enrichment
from .international_statistics import homogenize_international_statistics, international_statistic_mapping
from .native_integration import supervised_native_rows
from .native_query import NativeLibrary, AmbiguousNativeName
from .native_preflight import native_preflight

__all__ = [
    "SeasonData", "load_season", "load_seasons", "inspect_season",
    "STAT_CATEGORIES", "list_stat_bundles", "select_stats",
    "PredictionFixtures", "load_prediction_fixtures", "select_prediction_fixtures",
    "derive_movements", "save_movement_enrichment",
    "homogenize_international_statistics", "international_statistic_mapping",
    "supervised_native_rows",
    "NativeLibrary", "AmbiguousNativeName", "native_preflight",
]

from .catalogue import list_datasets, inspect_coverage, select_data, resolve_selection
__all__ += ["list_datasets", "inspect_coverage", "select_data", "resolve_selection"]

from .fixture_rounds import FixtureRounds, load_fixture_rounds, assign_fixture_rounds, load_round_enriched_matches
__all__ += ["FixtureRounds", "load_fixture_rounds", "assign_fixture_rounds", "load_round_enriched_matches"]
from .statistics_overlay import backfill_corners, backfill_shots, backfill_possession, backfill_expected_goals, backfill_xg, backfill_statistics
__all__ += ['backfill_corners', 'backfill_shots', 'backfill_possession', 'backfill_expected_goals', 'backfill_xg', 'backfill_statistics']

from .native_fixture_rounds import load_native_fixture_rounds, load_combined_fixture_rounds
__all__ += ["load_native_fixture_rounds", "load_combined_fixture_rounds"]

from .regulation import regulation_scores, regulation_exposure, regulation_minutes, IncompleteTimeline
__all__ += ["regulation_scores", "regulation_exposure", "regulation_minutes", "IncompleteTimeline"]

from .statistics_overlay import iter_statistics_overlay
__all__ += ["iter_statistics_overlay"]
