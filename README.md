# AI for sports betting

## Football analytics

Install the analytics package and its test, reporting, and training dependencies with `pip install -e ".[test,reporting,training]"`. XGBoost is included for the classifier notebook tests; LightGBM remains optional. [CatBoost regression, classification and ranking](docs/analytics/catboost.md) are available in the UI with the optional `catboost` extra (`pip install -e ".[training,catboost]"`). The GitHub dataset contains the top-level season Parquet files and their relational `_tables/` exports. The `_collection/` directory stays local.

Explore [binned rolling aggregations](docs/analytics/binned-aggregation/README.md) from the builder sidebar, or add a profile to a recipe.

Use the [experiment builder](docs/analytics/ui.md) to configure the analytics pipeline through a local UI with the same visual style as its reports. [Notebook 17](notebooks/17_experiment_builder.ipynb) launches it or embeds it in a notebook.

Open [Report from saved results](docs/analytics/saved_reports.md) to compare completed runs, explore linked PnL curves or import a development archive and download an offline report.

Open **Staking replay** in the builder to compare archived tickets under flat, Kelly, unit-impact and ladder policies. The [staking recipes and development checks](examples/recipes/staking/README.md) include the archived Compact46 comparison.

```python
from xdiyo_analytics.ui import launch_ui

builder = launch_ui(workspace=".")
# builder.show()  # Optional notebook view.
```

The [implementation progress](IMPLEMENTATION_PROGRESS.md) records available layers and verification boundaries.

[Native SofaScore queries and cohort preflight](docs/analytics/native_preflight_20261116/README.md)
provide one name/ID resolver across competitions, teams, seasons and phases,
with explicit calendar/table support and historical-availability assumptions.
Existing storage-key recipes remain compatible; manifest-pin refresh is explicit.

The [audited V59 fixture-round layer](docs/analytics/fixture_rounds_v59.md) adds
identity-checked round and stage annotations for 61,488 additional-league
fixtures, with versioned source lineage and explicit provider fallback semantics.

The opt-in [named dataset catalogue](docs/analytics/dataset-catalogue/README.md) supports separately versioned comprehensive/international data, eligibility previews, coherent union and fixed-target extended history. The initial reviewed subset stays local; unresolved identities and timing evidence are not silently accepted. Existing loaders and experiments remain unchanged.

The optional [temporal team graph](docs/analytics/temporal_team_gat.md) reconstructs
cutoff-safe team embeddings and home/draw/away forecasts in By Round or One Day
Ahead mode, with CPU/CUDA training and native persistence. Its
[bounded pilot](docs/analytics/temporal_team_gat_pilot.md) reports the baseline
comparison and frozen-encoder downstream example.

The optional [Bayesian score rating](docs/analytics/bayesian_rating_model.md)
adds attack and defensive vulnerability states alongside Glicko2, with pooled
or per-league calibration, promotion/relegation handling and
[selectable output columns](docs/analytics/bayesian_rating_usage.md).

Use the [odds adapter](docs/analytics/odds.md) to retain purchased odds as private Parquet snapshots, review native fixture mappings, and select opening/closing prices in either betting reporter through Python or the UI. The guide includes a standalone synthetic example; odds remain separate from model inputs.

Use [whole-group combinations](docs/analytics/all_combinations.md) for every pair, triple or other chosen ticket size within a league/season/stage/round. The guide covers exact count previews, expansion limits and binary draw probability filtering, with a portable native recipe example.

For a code-first experiment, use [notebook 18: Lasso for total match corners](notebooks/18_lasso_total_corners_pipeline.ipynb). It configures the loading, features, target, temporal split, model, reports and persistence stages explicitly. Its [companion guide](docs/analytics/lasso_total_corners.md) explains the defaults and optional stages.

For a broad feature experiment with prediction intervals, use [notebook 19: XGBoost quantiles for total corners](notebooks/19_xgboost_quantile_total_corners.ipynb). It trains separate 10th, 50th and 90th percentile models and inspects held-out pinball loss, interval coverage and quantile crossings. The [guide](docs/analytics/xgboost_quantile_total_corners.md) explains its features, GPU configuration and saved results.

For exact-count classification using the same full feature bank, use [notebook 20: XGBoost classifier for total corners](notebooks/20_xgboost_classifier_total_corners.ipynb). It adds a chronological hyperparameter grid, fitting-only class weights and match predictions with a two-corner tolerance. The [guide](docs/analytics/xgboost_classifier_total_corners.md) explains class probabilities, saved results and execution scope.

## Experiment season convention

New experiments use the [SofaScore year-pair season standard](docs/analytics/sofascore_season_standard.md), not storage aliases or annual-cycle remapping.
