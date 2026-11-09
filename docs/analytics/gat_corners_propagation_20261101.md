# Final corners and sender-propagation experiment

Run: [`gat_corners_propagation_20261101_01`](../../experiments/gat_corners_propagation_20261101_01/).
Parent: completed `gat_capacity_shots_for_20261031_01`.

The fixed matrix contains 54 records: three retained width-32 E_FOR recipes,
three conditions, two chronological folds, and seeds 17/42/73. Eighteen exact
parent references are reused after compatibility checks; 36 new fits add either
paired corners or the layer-zero sender control. No playoff or split-stage
fixture enters any graph or target population.

| Condition | Inputs | Sender in both K and V | Additional parameters |
| --- | --- | --- | ---: |
| REF | Parent goals, own shots, time and recipe context | Updated | 0 |
| COR_FA | REF plus corners for/against and independent masks in every E/U | Updated | 1,024 |
| PRIOR | Exact REF inputs | Current trainable layer-zero priors | 0 |

The new harness is under `examples/gat_corners_propagation/`. It reuses the
accepted native encoder, optimizer, global objective, preparation and resumable
training implementation. The parent frozen source was verified unchanged.
Each new fit starts from the archived **untrained** matching E_FOR state;
semantic input-column mapping copies all common weights and zeroes only the
new corner coordinates. Common preprocessing is copied exactly, while corner
scales use the deduplicated actual fitting-history union and release masks.

REF and PRIOR use the original immutable parent history and context to retain
the store version. COR_FA has a separate enriched history. Full-period native
`Match overview / cornerKicks` values use the receiving team's orientation.
The reverse edge swaps values and missingness. The native source contains
ingestion timestamps but no trustworthy historical statistic release times;
the parent retrospective result-availability convention and reviewed lower
bounds remain explicit limitations.

Only own-fold raw all-13-league inner H/D/A CE selects checkpoints and cells.
The maximum is 200 full-population AdamW updates, patience 15, min_delta 0,
earliest best restored. Rank windows remain 10/20 in folds 1/2. C/E1 retains
attached goal supervision at beta 0.1; B heads remain dormant. Reused C rates
are preserved explicitly during evaluation.

The six contrasts are `COR_FA − REF` (corners added) and `REF − PRIOR`
(updated sender added), repeated for each recipe. Negative favors the stated
addition in both cases. Reports include CE, normalized RPS, draw CE, exact
CE decomposition, matched seeds/folds/leagues, 20,000 paired calendar-block
replicates (four-week primary, two/eight-week sensitivity), runtime, memory,
parameters, cap hits, and common-observed-update learning curves. Goal RMSE
remains curiosity only. There is no corner × propagation interaction arm.

All checkpoint receipts and within-recipe/overall inner choices are sealed
before any new outer scoring. The readable HTML reports embed scientific
SVG plots for offline viewing; PNG/SVG exports and CSV/parquet tables remain
beside them. The full report pipeline is exercised on synthetic data before
scientific fitting. Previously inspected periods remain exploratory.

The console-free standalone runner under `shared/` performs two sequential
CUDA child checks before starting one fitting worker. Its WMI detached launch
does not depend on an open PowerShell terminal or Codex. Compatible optimizer,
RNG and early-stopping checkpoints resume interruptions. The machine must
remain powered on and awake. Completion runs selection, evaluation, reporting,
artifact reconciliation and a research-log update automatically, then stops
for review. No push, merge or production change is part of this assignment.

Current status: [STATUS.md](../../experiments/gat_corners_propagation_20261101_01/STATUS.md).
Preparation: [REPORT.html](../../experiments/gat_corners_propagation_20261101_01/00_preparation/REPORT.html).
The root `REPORT.html` becomes available after all fits and the selection seal.
