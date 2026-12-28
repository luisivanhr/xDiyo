"""Reusable reporter contracts, study library and standalone HTML presentation."""

from .contracts import Artifact, StudyResult, AnalysisContext, Reporter, StudyRun, AnalysisReport, FeatureSelection, PostTrainingContext
from .studies import FeatureDistributionReporter, CorrelationAnalysis, FeatureTimeline
from .selection import TopKCorrelationSelector
from .class_weights import ClassWeightReporter
from .selectors import FeatureSelector, vote_selections, resolve_selection_count
from .post_training import (PredictionReporter, PerformanceReporter, ResidualAnalysisReporter,
                            CalibrationReporter, PredictionTimelineReporter, PredictionDistributionReporter,
                            LabelPredictionDistributionReporter)
from .classifier_diagnostics import CountClassificationReporter
from .betting import BetPerformanceReporter
from .bet_outcomes import BetOutcomeReporter
from .leaderboard import ExperimentLeaderboardReporter
from .model_diagnostics import LearningCurveReporter, CoefficientReporter, FeatureImportanceReporter
from .match_results import MatchResultReporter
from .teams import TeamCatalog
from .heatmaps import HeatmapReporter, axial_direction_summary
from .ratings import RatingReporter
from .composition import CompositionReporter

__all__ = ["CompositionReporter", "ClassWeightReporter", "Artifact", "StudyResult", "AnalysisContext", "Reporter", "StudyRun", "AnalysisReport",
           "RatingReporter", "HeatmapReporter", "axial_direction_summary", "FeatureDistributionReporter", "CorrelationAnalysis", "FeatureTimeline",
           "FeatureSelection", "FeatureSelector", "vote_selections", "resolve_selection_count", "TopKCorrelationSelector",
           "PostTrainingContext", "PredictionReporter", "PerformanceReporter", "ResidualAnalysisReporter",
           "CalibrationReporter", "PredictionTimelineReporter", "PredictionDistributionReporter",
           "LabelPredictionDistributionReporter", "BetPerformanceReporter", "ExperimentLeaderboardReporter",
           "LearningCurveReporter", "CoefficientReporter", "FeatureImportanceReporter", "CountClassificationReporter", "MatchResultReporter", "TeamCatalog", "BetOutcomeReporter"]

from .graphs import GATLossReporter, EmbeddingReporter, GraphAttentionWeightReporter
__all__ += ["GATLossReporter", "EmbeddingReporter", "GraphAttentionWeightReporter"]

from .graph_statistics import GraphStatisticsReporter
__all__ += ["GraphStatisticsReporter"]

from .binned import binned_explorer
__all__ += ['binned_explorer']

from .saved import SavedResults, load_saved_results, report_config, report_from_saved
__all__ += ["SavedResults", "load_saved_results", "report_config", "report_from_saved"]

from .calibration_monitor import CalibrationMonitorReporter
__all__ += ["CalibrationMonitorReporter"]
