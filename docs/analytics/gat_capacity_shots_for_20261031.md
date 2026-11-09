# Capacity and shots-for experiment

Authorized assignment: `experiments/gat_capacity_shots_for_20261031_01/HANDOFF.md`.
Local branch: `codex/gat-shots-for-capacity`. No publishing or merge is part of this assignment.

The fixed matrix has 108 records: three carried recipes (`time_B/N`, `time_C/E1`, `time_B/CD_DW`), dimensions 16/32, shot routes S0/E_FOR/D_FOR10, two accepted folds and seeds 17/42/73. Six N32/S0 controls pass reuse checks; 102 fits are new. Capacity controls precede edge shots, then decoder shots. Both widths remain in every stage.

The parent cohort is preserved exactly: fitting/inner/outer counts 9,095/4,548/4,288 in fold 1 and 13,837/4,288/4,185 in fold 2. No playoffs or split stages enter targets, graph history or native rank sources. Original round anchors, Europe/Berlin midnight history cutoffs, memberships, labels, orientation and reviewed source repairs are retained.

## Implementation

- The native standings producer now uses `independent_3_1_0_available_results_v2`. The lookup policy and schema are versioned separately from existing artifacts. Rebuilding at original prematch cutoffs changes 745 fixture-context rows in seven season tables; countdown is exact. The old retrospective kickoff availability proxy is explicitly supplied, while reviewed result/standings lower bounds remain enforced. See the preparation correction audit.
- E_FOR selects only `team::ALL::Match overview::totalShotsOnGoal::value` and `team::ALL::Shots::shotsOffGoal::value`. These are receiver total shots and off-target counts. Source opponent columns validate reciprocal identity but are not added to tensors. Values and masks enter E/U in both layers.
- D_FOR10 chooses the latest ten eligible same-competition fixtures across venues and seasons before checking missingness. Four raw means and four observed-count/10 fractions enter the fixture vector consumed by both heads. Ordinary native fit-only scaling is applied to all eight coordinates; fractions have redundant all-zero masks. Counts and window identities remain in diagnostics.
- All old scaler coordinates and category maps are inherited exactly. Edge shot scaling uses deduplicated rows available to fitting forecasts; decoder scaling uses fitting summaries only. New edge coordinates have complete semantic names. Weight mapping preserves all common columns and zeros only the new shot inputs, in every E/U and both heads.
- Optional per-statistic release bounds are applied before encoding values and masks. An availability-aware path reads immutable source rows at each cutoff instead of caching a later release state. Source ingestion timestamps are not treated as releases.
- Standalone execution retains optimizer, RNG and early-stopping continuation states. Frozen-source, preprocessing, initialization and population identities guard resumption. Operational lock files are excluded from final immutable-artifact hashing.

## Verification and data

All 55,100 allowed directed history rows have off-target counts; eight lack total shots. Genuine zeros remain observed. Missing shots remove neither targets nor edges.

The 72 real-data initial-forward comparisons preserve common input tensors exactly. Maximum outcome-probability difference is 5.97e-8 and maximum goal-rate difference is 1.20e-7, within the inherited numerical policy. All six reused controls load against their original immutable store, retain active training semantics, and reproduce representative selected-checkpoint predictions within tolerance.

126 focused checks passed, covering native rank publication, CPU/CUDA feature routing, gradient flow, persistence, future/target invariance, objective reduction and report metrics. The complete new renderer and all 33 paired contrasts passed a separate synthetic report test. The broader inherited resume suite had one transient nonfinite-monitor case failure; its isolated rerun passed. No test expectation was weakened for that result. A final S0/statistic-release independence check passed.

## Execution and interpretation

Each new fit uses at most 200 full-population AdamW updates, patience 15, min_delta 0 and earliest best restoration. Selection uses raw all-13 inner H/D/A CE only. Fixed CD_DW windows are 10/20 by fold. C has attached beta 0.1 Poisson goal supervision; B's dormant head stays untrained.

The own-fold 18-cell selections must be sealed before new outer predictions. Reports include raw CE, normalized H/D/A RPS and draw CE; Briers, calibration and exact CE decomposition; C goal NLL/means/MAE and curiosity-only RMSE; seed/fold/league scores; paired fixture/round contrasts and common-update curves; runtime, memory, parameter counts and prior magnitudes. The 33 predeclared contrasts use the inherited 20,000 paired calendar-block resamples, with four weeks primary and two/eight as sensitivity analyses.

These periods have already been inspected. Results are exploratory, and edge/decoder placement also changes aggregation and horizon. No feature, width, beta or budget is adapted to intermediate results. Finish the declared matrix and reports, then stop for review.

All 108 records, outer evaluation and the final audit are complete. Start with the
[visual report](../../experiments/gat_capacity_shots_for_20261031_01/VISUAL_REPORT.html).
The original [technical report](../../experiments/gat_capacity_shots_for_20261031_01/REPORT.html)
and its completion manifest remain unchanged.

## Visual presentation amendment, 1 November 2026

The user requested a readable report with diagrams and plots. The presentation-only
renderer `examples/render_gat_capacity_shots_report.py` reads the saved CSV/JSON
outputs and creates a separate visual reading version, a Markdown companion and
standalone SVG/PNG figures. It does not import or run the model.

The reading version includes the model and chronological-split diagrams; selectable
CE/RPS/draw score and effect plots; paired uncertainty; CE decomposition; seed and
league variation; capacity and cost; all 24 recipe/width/fold learning-curve views;
and curiosity-only goal RMSE. Large tables are expandable. N32's inner selection
and C/E1's retrospective outer lead are explicitly distinguished.

Figure-source hashes, arithmetic checks and output hashes are in
`visual_report/receipt.json`; browser checks are in `visual_report/qa/browser_checks.json`.
The completed fits, original reports, selections and frozen sources are preserved.
