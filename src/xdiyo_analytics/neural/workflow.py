"""Opt-in recipe hooks for models with their own fit/predict adapters.

No PyTorch dependency at import time. The host registers a concrete declaration
class in its Catalog. Recipe files contain only a component key and parameters.
"""

from abc import ABC, abstractmethod


class RecipeModel(ABC):
    """An immutable declaration that creates a fresh native adapter for each fit.

    Use the ordinary xDiyo feature, label and split pipeline by default. Import
    optional training libraries in build() or fit(), and fit all transforms on
    the FitContext. A PredictionContext never supplies held-out labels.
    """

    preprocessing = "The model owns input preparation"

    def validate_recipe(self, recipe):
        if (recipe.get("preprocessors") or recipe.get("adapter") is not None
                or recipe.get("target_transformer") is not None):
            raise ValueError(
                f"{self.preprocessing}; disable top-level preprocessing, adapter and target scaling."
            )

    @abstractmethod
    def build(self):
        """Return a new adapter with fit(context) and predict(context) methods.

        Implement configure_device(requested) on the adapter for CUDA or auto
        selection. Never share a trained module across folds.
        """


class PreparedRecipeModel(RecipeModel):
    """A registered model whose inputs require a custom PreparedExperiment.

    Prepared data are shared across candidate fits. Put only serializable input
    descriptors in dataset.definitions, never a fitted model or a target frame.
    The default preparation key invalidates reuse on any model/config edit.
    """

    # Also used by the Builder when deciding whether to discard a fold preview.
    training_parameters = ()

    # A fixed historical study owns feature construction and fit settings.
    # Builder retains reports and runs, with no deployment or live actions.
    replay_only = False

    def validate_recipe(self, recipe):
        super().validate_recipe(recipe)
        if self.replay_only:
            for key in ("refit", "checkpoint", "search"):
                if recipe.get(key) is not None:
                    raise ValueError(f"Historical replay cannot use {key}.")
            export = recipe.get("artifact_export")
            if export is not None and export.get("params", {}).get("save_models", True):
                raise ValueError("Historical replay can export tables only. Disable model saving and reload checks.")

    def preparation_key(self, recipe):
        """Omit only settings which cannot affect features, targets or folds."""
        params = recipe["model"].get("params", {})
        return {"inputs": {k: v for k, v in params.items() if k not in self.training_parameters},
                "config": recipe.get("config")}

    @abstractmethod
    def prepare_recipe(self, recipe, *, catalog, prediction, preparation_state):
        """Return a PreparedExperiment. The loader attaches a copy of the recipe.

        For prediction, return (football_data, model_dataset, context), reusing
        the fitted preparation_state. Historical-only models should explicitly
        reject prediction.
        """
