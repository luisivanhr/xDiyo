# NN Architectures in xDiyo

In Builder, choose **Import recipe** and open an `NN_native_*.json` file in this directory. [J13](NN_native_04_joint_13_score13.json) is a Euro 13 example. [S48 + 30](NN_native_06_ext_48_score48.json) trains and scores All 48. Its [Euro evaluation](NN_native_07_ext_48_score13.json) uses exactly the same fit population.

**Data** selects the xDiyo library. **Features & ratings** shows the source rules, rolling window, support threshold and Bayesian parameters. **Inspect preparation** builds the dataset and previews the folds without training. **Model & training** selects the architecture and starts. **Run experiment** trains on CUDA.

To populate **Open recipe** instead, run `python examples/recipes/nn-architectures/build.py` in the workspace. The generator writes missing JSON files to `experiments/_recipes` and stops on a conflicting edit. The new names end in **Native**. Older file-based recipes are incompatible with this workflow.

See [Reusable operations and input checks](REUSE.md) for the shared xDiyo functions and the verification procedure without training.

## Raw inputs and transformations

The recipe declares `data`, `statistics_overlay`, `native_preprocessing`, `split`, `model` and `execution`. The registered `input.TeamFormHistory` component is responsible for feature and sequence construction. The ordinary flat feature map is empty. All 19 presets share this preparation code, and each model reads its own subset.

1. Select native season publications from `data/xDiyo_data`. Load matches, team seasons, full-time statistics and incidents. Use the annual league identity across phases and competition IDs. Exclude awards and annulments. Use regular-season tournaments in Scotland and Belgium and subtract penalties from shootout scores.
2. Build both team perspectives and update histories only after all queries of the UTC day. Use goals, total attempts, off-target shots and corners. Opponent links reset across team moves. Shot-on-target contrasts use a season-seeded EMA and a rolling league reference.
3. Replay the native Gamma ratings with the recipe's `ratings.BayesianParameters` at joint kickoffs. Compute the passing, territorial, availability and game-state summaries. Apply the selected appearance window before skipping missing events. By default, game-state summaries require ten complete games in the preceding twenty. Compute standings and indicator inputs from prior games only.
4. Assemble the histories for the selected network. Fit normalizers and any forward-only correction models inside each training prefix. No prepared arrays, forecasts, model weights, xG or prices are required. Up to two panels are retained in process memory and rebuilt when needed.

Euro 13 uses only the native library. The All 48 benchmark recipes additionally select xDiyo's raw `data/statistics_backfill/2026-11-27/manifest.json` release. It supplies missing attempts, off-target shots and corners in the additional leagues. Existing observations, including zero, take precedence. For an experiment without this release, set `statistics_overlay` to `null`. This changes the inputs and the published benchmarks no longer apply.

Both cohorts use the historical 2017–May 2026 calendar. The recipes support retrospective evaluation. Extending the calendar, refitting for deployment and predicting new fixtures are outside this version.

## Result availability

The **Minimum minutes from kickoff to result** control writes
`native_preprocessing.params.result_delay_minutes`. It defaults to 120, including for older
recipes that omit it. Use a nonnegative whole number. This is a scheduling proxy for
finished matches. A recorded later result bound takes precedence. A bare resumption
date uses the native completion-day rule.

At midnight UTC a fixture can enter history only if it kicked off on an earlier UTC
date and its release is at or before the cutoff. A 22:00 kickoff qualifies at the
next midnight under the default. A 23:30 kickoff first qualifies one midnight later.
Zero disables the extra delay while retaining reviewed bounds and the earlier-day rule.
This setting covers team windows, both graph memories, opponent walks, league statistics,
table projections and ratings. A joint rating update waits for the last result of that
kickoff in its league. The graph decay clock still starts at kickoff.

Outer and inner training folds exclude labels unavailable at the start of their next
block. Residual specialists see released appearances only. Weekly CUSUM evidence enters
on the first Monday midnight after the fixture when its result is available. A native
round counts once at its first released fixture. Once a missing round label becomes
visible, the season uses closed, occupied weeks from that issue onward. Earlier queries
stay fixed. Changing the delay invalidates the in-memory panel.

## Evaluate a recipe

The 19 recipe files cover 15 architecture names and 16 training configurations. On an installation with CUDA-enabled PyTorch, run this optional command from the workspace root to train J13 and print its metrics.

```powershell
python examples/recipes/nn-architectures/verify.py examples/recipes/nn-architectures/NN_native_04_joint_13_score13.json
```

[benchmarks.csv](benchmarks.csv) records the earlier research runs, before the release,
round-calendar and specialist-penalty fixes. Those scores have not been regenerated.
The verifier reports eight metrics. Use `--compare-historical` to print differences
from that archive without treating them as a pass/fail check. All 48 fits also report the same 18,287 Euro 13 games. On decisive games, `non_draw_pct` counts a predicted draw as a miss and `forced_ha_pct` compares home with away directly.

## Training

The four expanding folds share UTC boundaries across leagues. Supervised training begins on 28 July 2017. Dates below are inclusive. Counts use the default delay. The four All 48 training sets exclude 4, 2, 5 and 4 additional results respectively. Euro 13 counts and all test populations are unchanged.

| Fold | Train through | Test period | Euro 13 fit / test | All 48 fit / test |
| --- | --- | --- | ---: | ---: |
| 0 | 29 May 2022 | 30 May 2022 to 4 Jun 2023 | 23,091 / 4,713 | 67,424 / 14,820 |
| 1 | 4 Jun 2023 | 5 Jun 2023 to 2 Jun 2024 | 27,804 / 4,575 | 82,246 / 14,018 |
| 2 | 2 Jun 2024 | 3 Jun 2024 to 1 Jun 2025 | 32,379 / 4,499 | 96,261 / 14,296 |
| 3 | 1 Jun 2025 | 2 Jun 2025 to 31 May 2026 | 36,878 / 4,500 | 110,558 / 14,030 |

Each fold refits the model. Weights stay fixed during testing. Histories advance using earlier UTC days. Average H/D/A probabilities over starts 420, 421 and 422 before scoring. These development windows informed model selection.

- The default is 110 full-batch AdamW steps with result log loss and a Poisson auxiliary objective.
- S48 variants use goal share. F.Cov also calibrates a covariance penalty. Extra updates and MR continue for 30 steps with fresh optimizer state and omit the final training day in that phase. MR changes the result gradient.
- Learned CUSUM and Short memory + Specialists refit their parents on expanding prefixes inside each training fold. Their correction stages use forward predictions and take longer.

## Add a PyTorch workflow

Inherit [RecipeModel](../../../src/xdiyo_analytics/neural/workflow.py) for ordinary features or `PreparedRecipeModel` to own dataset and fold construction. `build()` creates a fresh adapter with `fit(context)` and `predict(context)`. Add `configure_device(requested)` for GPU selection. Register the declaration class in the host.

```python
from xdiyo_analytics.ui import catalog_for_ui, launch_ui

catalog = catalog_for_ui()
catalog.register("local.MyModel", MyModel, category="model")
builder = launch_ui(workspace=".", catalog=catalog)
```

The JSON references the registered key and parameters. For custom preparation, mark only settings that leave inputs and folds unchanged in `training_parameters`. Set `replay_only = True` for fixed historical workflows that save results and reports without deploying a fitted model. See [the loader tests](../../../tests/analytics/test_neural_recipe_workflow.py) for working examples.
