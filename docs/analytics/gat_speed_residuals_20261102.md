# Speed optimization and own-residual feedback

The authorized handoff is recorded in [the run folder](../../experiments/gat_speed_residuals_20261102_01/HANDOFF.md). The authoritative scientific parent is the completed corners study's **02_corners / COR_FA** model. All work is isolated in `examples/gat_speed_residuals/`; the native library defaults and completed archives remain unchanged.

The full pipeline comprises exact speed verification, 18 archived corners controls, 18 R_EDGE fits, 18 R_LAST fits, 18 R_EWMA5 fits, a global inner-selection seal, outer evaluation, visual reports, and final audit. Engineering verification runs are counted separately from the 54 scientific fits.

R_EDGE adds receiver-perspective win/draw innovations and an availability flag to each historical edge's attention and value projections. R_LAST feeds the latest eligible match innovation to the outcome decoder. R_EWMA5 feeds a zero-initialized, unnormalized EWMA with a five-match half-life. All feedback comes from the model's own raw, originally issued H/D/A probabilities. New additive projection blocks start at zero; the original parameter tensors are copied exactly. C retains its existing parallel goal objective; B's goal head stays dormant.

Each update fixes parameters throughout a chronological fitting pass. Stored probabilities and feedback states are detached. Warmup and bridge fixtures produce forecasts and subsequently eligible innovations but never additional supervised loss. After the optimizer update, history is filtered afresh under the new parameters before inner validation. This is a semi-gradient method, not full backpropagation through time. Team identity survives season and competition changes. Delayed results are inserted in actual match order. All original targets, issuance groups, cutoffs, preprocessing, ranks and regular-season-only restrictions are preserved.

The speed phase first tests unchanged-baseline repeatability, then each cumulative candidate using three complete updates of all three recipes. It checks model and AdamW state, None gradients, RNG, input tensors, raw probabilities/rates, monitor arithmetic, low-budget eviction and continuation. A full C/E1 fold 2 seed 17 trajectory verifies early stopping and selected restoration. Repeated interleaved timing determines acceptance; no precision, batching, learning-budget or monitor changes are allowed.

The scientific runs retain a 200-update cap, patience 15, zero min_delta and earliest-best restoration. Only own-fold inner raw outcome CE selects checkpoints and conditions. CE is primary; normalized H/D/A RPS is secondary. All seeds are scored separately. Goal RMSE is a curiosity only, never a model-selection metric. The reports include all 18 contrasts, nine primary residual-versus-control CE comparisons, paired calendar intervals, draw/winner decomposition, costs, coverage, and learning curves. Repeatedly inspected periods remain exploratory.

## Local driver

Use the existing CUDA interpreter; set `PYTHONPATH=src;examples` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` when invoking directly:

```powershell
& 'C:\Users\luisi\Documents\Programming\Python\.misc314\Scripts\python.exe' examples/run_gat_speed_residuals.py run --run experiments/gat_speed_residuals_20261102_01
```

`run` performs the whole sequence automatically. `resume` uses the same fixed protocol and completed-update checkpoints. The other commands are `prepare`, `speed`, `check`, `fit --job JOB_ID`, `evaluate`, `report`, and `audit`. A mid-update interruption restarts from the last complete update and rebuilds the feedback prefix. A completed inference model is separate from the terminal optimizer state retained for continuation.

For a console-free standalone invocation, use the experiment's `shared/launch_standalone_v3.ps1 -Command run`. The launcher verifies a WMI-owned process outside the Codex process job and successful sequential CUDA children. Closing Codex or PowerShell does not stop that process. It does not install a service or survive a machine reboot automatically; resume with the same command after a reboot.

[Visual report](../../experiments/gat_speed_residuals_20261102_01/REPORT.html) · [Status](../../experiments/gat_speed_residuals_20261102_01/STATUS.md) · [Manifest](../../experiments/gat_speed_residuals_20261102_01/RUN_MANIFEST.csv).

No source or result is pushed or merged by this handoff. Completion is recorded only after all declared jobs, evaluation and reports pass the final audit.


<!-- verified-reference-and-queued-controller -->
## Verified execution checkpoint

The corrected full reference passed all 103 updates, selected update 88, and reproduced fit/inner logits, probabilities and goal rates after checkpoint reload exactly. Its complete CE curve and selected parameters also match the archived C/E1 control. The preserved earlier inference-harness failure is separately accounted for. The optimized candidate is now compared update by update before unprofiled timing.

A console-free standalone full-study controller is queued behind the engineering worker. It will perform the component timing gates, focused and real-population verification, freeze, all 54 new fits, sealed selection, evaluation, visual reports and final audit. [Execution receipt](../../experiments/gat_speed_residuals_20261102_01/shared/EXECUTION_HANDOFF.json). The initial report and a labeled synthetic final-report rehearsal passed offline desktop and mobile rendering checks.
