# Reusing team-form operations

The 19 Builder recipes still select `input.TeamFormHistory`. Its role is to choose publications, populations, source policies and model inputs. The functions below are public Python APIs usable by other xDiyo workflows. They run without fitting the networks. They share the same numeric implementations as these recipes.

## Team history

Use an ordinary xDiyo team history with one row per team appearance. Supply the same cutoff and availability columns you would pass to `eligible_history_rows`. The return values are position-aligned, including for a nontrivial DataFrame index.

```python
from xdiyo_analytics.features import appearance_windows

windows = appearance_windows(history, 20, cutoffs="query_at", available_at="result_available_at")
mean, support = windows.mean_count(history["corners_for"].to_numpy(dtype=float, na_value=float("nan")))
```

For this example, `corners_for` denotes an observation column already joined to the team history. The result uses the last 20 eligible appearances. Missing corners consume a slot and contribute nothing to the sum or count. The two outputs describe exactly the same sample. For paired fixtures arrange history rows consecutively, home then away, and pass a fixture-by-two array to `windows.paired_means` for both directions. A shared fixture mask can require several measurements at once.

## Library map

All imports below are relative to `xdiyo_analytics`.

| Package | Public operation | Use |
| --- | --- | --- |
| `data` | `regulation_scores` | Validate score periods and subtract shootout goals. Reject extra time under this contract. |
| `data` | `regulation_exposure`, `regulation_minutes`, `IncompleteTimeline` | Reconstruct time leading and time outnumbered, with score, dismissal and substitution checks. Single-event failures raise. Batch failures use -1. |
| `data` | `iter_statistics_overlay` | Use the existing manifest, checksum, provenance, duplicate and type checks when filling an array. Keep observed zeroes. |
| `features` | `appearance_windows`, `AppearanceWindows`, `game_state_summary` | Select eligible positions once. Reuse them for passing, access, possession, support and jointly complete game state. |
| `features` | `seasonal_count_contrasts` | Produce signed for/against z-score differences for any paired integer counts. Uses xDiyo's `SeededEMA`, `LinearFade`, seeded moments and blend. |
| `ratings` | `daily_bayesian_means` | Replay native Gamma priors and joint kickoff updates. Wait for all results at a shared kickoff before the joint update. |
| `ratings` | `score_points` | Ordinary 3/1/0 points, shared with standings. Reviewed fixture points keep precedence in the ordinary standings path. |
| `features` | `projected_table_features` | Measure season progress and how the projected table changes under a win or loss. |
| `graphs` | `team_spells`, `decayed_team_history`, `opponent_walk` | Build movement-aware history, multi-scale memory and indirect opponent context. |
| `features` | `lagged_cusum` | Return the regime flag before each closed evidence bin. Start a fresh state for each contiguous group. |

The paired functions accept arrays. `team_spells`, `opponent_walk`, `daily_bayesian_means`
and `seasonal_count_contrasts` take `result_delay_minutes` (default 120) and an optional
aligned `available_at` vector of UTC nanosecond lower bounds. Use
`data.availability.daily_admission` to get the first eligible issue in nanoseconds.
Pass those timestamps divided by 86,400,000,000,000 using integer floor division as
`admission_days` to the day-only table helper. Omitting this argument assumes the next
day because the helper cannot infer kickoff times from integer dates.
`appearance_windows` uses aligned UTC datetimes for its bounds.
 Kickoff and entry times use UTC nanoseconds. `projected_table_features` instead takes sorted integer issue days. Roster rows contain entry time, team ID, league ID and movement code (0 retained, 1 promoted, 2 relegated, 3 other entry). The calling recipe supplies the Euro 13 pooling policy and the All 48 calendar exceptions. These helpers are available through Python. Builder exposes the complete history component and its existing parameters.

## Why some logic remains specialized

- The ordinary team and league feature families support many rolling statistics. For the paired contrast, the prior freezes at the first query of an annual season. Split phases share one calendar, released missing round labels trigger weekly fallback from that issue onward, and the two reference samples preserve their original side order. The recipe retains this ordering around the library's EMA arithmetic.
- Cumulative standings rank by observed competition rules. The pressure calculation needs a projected midrank and two hypothetical tables. It shares the scoring rule, then computes the projections separately.
- The annual Bayesian replay uses league-year membership across phases. The priors, discounting and joint posterior solver come from xDiyo. The daily release schedule and role mapping are explicit.
- The standard graph scaler fits on the training prefix. The Euro 13 outer fit preserves the original away-first, column-major reduction order. The learned correction and network-specific tensor packing still belong to the model.

## Input regression check

Use two checkouts that implement the same availability and calendar rules, with
the same pinned publications and recipe directory. Runs made before these fixes
have different inputs and training selections. The following check compares two
preparations without training.

```powershell
$env:PYTHONPATH = "$reference\src"
python examples/recipes/nn-architectures/audit_inputs.py $workspace before.json --cuda
$env:PYTHONPATH = "$candidate\src"
python examples/recipes/nn-architectures/audit_inputs.py $workspace after.json --cuda --compare before.json
```

The script writes digests for each recipe's feature matrix, labels, metadata and train/test/score selections, plus the shared inputs for each population. It reconstructs the four outer training and evaluation batches, including the scalers and CUDA tensors. A mismatch fails the check. It never fits network weights. Corrections that require model outputs and prediction metrics are outside this check.
