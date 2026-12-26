"""Historical team-form classifiers exposed as ordinary Builder components."""

from dataclasses import dataclass

from ..data.availability import DEFAULT_RESULT_DELAY_MINUTES, validate_result_delay
from ..ratings.bayesian_core import BayesianParameters
from .workflow import PreparedRecipeModel

NAMES = {
    "direct": "Direct",
    "lite": "Direct13 + 12 fields",
    "core13": "Split AB (Core 13)",
    "core48": "Split AB (Core 48)",
    "ab13": "Split AB13 + 12 fields",
    "ab48": "Split AB48 + 25 fields",
    "context": "F3 (Match context)",
    "joint": "J13",
    "j48": "J48",
    "share": "S48 (Product + Goal share)",
    "ext": "S48 + 30 Extra updates",
    "mask": "MR (S48 + positive masking)",
    "blend": "Short memory + Specialists",
    "cov": "F.Cov",
    "fitcus": "Learned CUSUM",
}
POPULATIONS = {"Euro 13": 13, "All 48": 48}
EURO_ONLY = frozenset(("direct", "lite", "core13", "ab13", "joint"))
STARTS = (420, 421, 422)


@dataclass(frozen=True)
class TeamFormHistory:
    """The native TeamForm v2 transform and its explicit history settings.

    Fixed settings define the representation expected by the research networks.
    The result delay, appearance window and minimum support are configurable.
    """

    version: int = 2
    query: str = "UTC midnight, earlier days only"
    outcome: str = "regulation, remove shootout goals"
    orientation: str = "home/away, for/against"
    entry: str = "annual team_seasons movements, reset on league change or move"
    graph_counts: tuple = ("totalShotsOnGoal", "shotsOffGoal", "cornerKicks")
    half_lives_days: tuple = (60, 180, 540)
    opponent_walk_days: int = 180
    ratings: BayesianParameters = BayesianParameters()
    rating_updates: str = "joint kickoffs after all queries for the UTC day"
    possession_filter: str = "two positive shares summing to 100"
    graph_observations: str = (
        "Euro 13 published/imported attempts, expansion missing-only backfill when selected"
    )
    shots_on_target: str = "shotsOnGoal, 20 appearances, seeded EMA, 20 league fixtures, sample SD"
    appearance_window: int = 20
    minimum_context: int = 10
    result_delay_minutes: int = DEFAULT_RESULT_DELAY_MINUTES
    passing: tuple = (
        "finalThirdEntries",
        "totalShotsInsideBox",
        "passes",
        "accuratePasses/passes",
        "accurateLongBalls.total/passes",
        "accurateCross.total",
    )
    availability: tuple = ("ballPossession", "bigChanceCreated", "shotsOnGoal", "totalShotsOnGoal")
    context: tuple = ("goals", "totalShotsOnGoal", "minutes leading", "minutes a player down")
    season: str = "pregame table, progress, remaining games and rank thresholds"
    indicators: tuple = ("finalThirdEntries", "totalShotsOnGoal", "shotsOnGoal", "cornerKicks", "goals")
    scaling: str = "training prefix per fold"

    def __post_init__(self):
        for name, field in self.__dataclass_fields__.items():
            value = getattr(self, name)
            if name == "result_delay_minutes":
                validate_result_delay(value)
                continue
            if name == "ratings":
                if not isinstance(value, BayesianParameters):
                    raise TypeError("Use ratings.BayesianParameters in team-form preprocessing.")
                continue
            if name in ("appearance_window", "minimum_context"):
                continue
            if isinstance(field.default, tuple) and isinstance(value, list):
                value = tuple(value)
                object.__setattr__(self, name, value)
            if type(value) is not type(field.default) or value != field.default:
                raise ValueError(f"TeamForm v2 requires {name}={field.default!r}")
        if (
            type(self.appearance_window) is not int
            or type(self.minimum_context) is not int
            or not 1 <= self.minimum_context <= self.appearance_window <= 60
        ):
            raise ValueError("Use 1 <= minimum_context <= appearance_window <= 60.")

    def prepare(self, recipe, split, architecture):
        from .form_data import prepare

        return prepare(architecture, recipe, split, self)


@dataclass(frozen=True)
class TeamFormWindows:
    """Four expanding historical folds. Score selection never changes the fit."""

    train: str = "Euro 13"
    score: str = "Euro 13"

    def __post_init__(self):
        if self.train not in POPULATIONS or self.score not in POPULATIONS:
            raise ValueError("Choose Euro 13 or All 48 for both populations.")
        if self.scoring > self.population:
            raise ValueError("Euro 13 training does not include All 48 evaluation fixtures.")

    @property
    def population(self):
        return POPULATIONS[self.train]

    @property
    def scoring(self):
        return POPULATIONS[self.score]


@dataclass(frozen=True)
class TeamFormModel(PreparedRecipeModel):
    """Fit historical H/D/A classifiers with fold-local scaling on CUDA.

    Select a saved NN recipe to load its data, target and evaluation windows.
    Each start is independent. The three-start forecast averages probabilities.
    """

    architecture: str = "J13"
    starts: int = 3
    cuda_graphs: bool = True
    training_parameters = ("starts", "cuda_graphs")
    replay_only = True

    def __post_init__(self):
        if self.architecture not in NAMES.values():
            raise ValueError(f"Unknown team-form architecture {self.architecture!r}.")
        if type(self.starts) is not int or not 1 <= self.starts <= len(STARTS):
            raise ValueError("Choose one, two or three starts.")
        if type(self.cuda_graphs) is not bool:
            raise TypeError("cuda_graphs must be a boolean.")

    @property
    def key(self):
        return next(k for k, v in NAMES.items() if v == self.architecture)

    def validate_recipe(self, recipe):
        super().validate_recipe(recipe)
        if (recipe.get("split") or {}).get("component") != "splits.TeamFormWindows":
            raise ValueError("Use TeamFormWindows for this historical classifier.")
        split = TeamFormWindows(**recipe["split"].get("params", {}))
        if self.key != "blend" and (self.key in EURO_ONLY) != (split.population == 13):
            raise ValueError(f"{self.architecture} cannot train on {split.train}.")
        if (
            recipe.get("labels")
            != {"result": {"component": "labels.Outcome", "params": {"perspective": "home"}}}
            or recipe.get("target") != "result"
        ):
            raise ValueError("Use the single home-perspective Outcome label named result.")
        if recipe.get("assembly") != {"layout": "match", "drop_missing_targets": True}:
            raise ValueError("Team form requires one row per finished match.")
        if recipe.get("prediction_methods") != ["predict", "predict_proba"]:
            raise ValueError("Team form supplies both predict and predict_proba.")
        # These change the cohort, targets or objective. Never silently discard edits.
        for name in (
            "data_selection",
            "dataset_migration",
            "stat_selection",
            "history",
            "feature_options",
            "feature_preset",
            "preset_seasons",
            "derived_features",
            "context_features",
            "identity_features",
            "numeric_features",
            "ratings",
            "features",
            "split_options",
            "team_badges",
            "league_timezones",
        ):
            if recipe.get(name):
                raise ValueError(f"Historical team-form recipes cannot override {name}.")
        preparation = recipe.get("native_preprocessing") or {}
        if (
            set(preparation) != {"component", "params"}
            or preparation["component"] != "input.TeamFormHistory"
            or not isinstance(preparation["params"], dict)
        ):
            raise ValueError("Use input.TeamFormHistory in native_preprocessing for this recipe.")
        if set(preparation["params"]) | {"result_delay_minutes"} != set(TeamFormHistory.__dataclass_fields__):
            raise ValueError("Declare all native team-form settings in the recipe.")
        params = dict(preparation["params"])
        rating = params.pop("ratings")
        if (
            not isinstance(rating, dict)
            or rating.get("component") != "ratings.BayesianParameters"
            or set(rating) != {"component", "params"}
        ):
            raise ValueError("Use ratings.BayesianParameters for the team history.")
        TeamFormHistory(**params, ratings=BayesianParameters(**rating["params"]))
        if recipe.get("statistics_overlay") is not None:
            from .form_sources import CORE

            if split.population != 48 or recipe["statistics_overlay"].get("keys") != list(CORE):
                raise ValueError(
                    "Only the three graph counts of an All 48 recipe accept a statistics overlay."
                )
        if recipe.get("cutoff_hours") is not None:
            raise ValueError("The team-form calendar uses a fixed daily cutoff.")
        if set(recipe.get("candidate") or {}) - {"name", "config"}:
            raise ValueError("This historical fit owns its columns, loss, calibration and update schedule.")
        device = (recipe.get("execution") or {}).get("params", {}).get("device", "cpu")
        if not isinstance(device, str) or device.split(":")[0] != "cuda":
            raise ValueError("Select CUDA in Execution for the team-form research recipes.")

    def prepare_recipe(self, recipe, *, catalog, prediction, preparation_state):
        if prediction or preparation_state is not None:
            raise ValueError("Team-form research recipes only support historical evaluation.")
        transform = catalog.build(recipe["native_preprocessing"])
        if not isinstance(transform, TeamFormHistory):
            raise TypeError("Expected native team-form preprocessing")
        return transform.prepare(recipe, catalog.build(recipe["split"]), self.key)

    def build(self):
        from .form_adapter import TeamFormAdapter

        return TeamFormAdapter(self)


def register(catalog):
    """Register host code explicitly. JSON never names a Python module to import."""
    catalog.register(
        "input.TeamFormHistory",
        TeamFormHistory,
        category="neural_input",
        title="Native team form from matches, statistics and incidents",
    )
    catalog.register(
        "splits.TeamFormWindows", TeamFormWindows, category="split", title="Team form · four seasons"
    )
    catalog.register(
        "neural.TeamFormModel", TeamFormModel, category="model", title="Team form · H/D/A (PyTorch)"
    )
