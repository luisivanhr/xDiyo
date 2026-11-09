# Regular-season phase and form-rank experiment

The authorized 26-cell, two-fold, three-seed study is running in
[`gat_phase_form_rank_20261027_01`](../../experiments/gat_phase_form_rank_20261027_01/STATUS.md).
This note records the implementation and preflight state. It does not claim
completed comparisons. The eventual report is
[`summary.html`](../../experiments/gat_phase_form_rank_20261027_01/summary.html).

## Direct population amendment

The user excludes every playoff. Fitting, inner validation, outer evaluation,
encoder history, and native feature-producer histories and schedules all apply
the reviewed regular-tournament allowlist. Belgian playoff groups and Scottish
championship/relegation splits are excluded, including Scottish rounds above 33
even if mislabeled as regular. Unknown or contradictory stages fail validation.

| Fold | Fitting | Inner | Outer |
| --- | ---: | ---: | ---: |
| 1 | 9,095 | 4,548 | 4,288 |
| 2 | 13,837 | 4,288 | 4,185 |

There are 8,473 combined outer targets. The graph loses 278 unique fixtures and
556 directed rows. Retained identities, label orientation, chronological
boundaries, and original issuance/history cutoffs remain exact. All 156 GAT fits
are fresh because the earlier trained controls used different populations.
Canonical untrained parameters remain usable. Original scalers were fitted on
playoff-free German data and are retained exactly.

## Optional native features

The native producers come from revision
`e765ae80c8b480969373522c90618c26c85a0554`. Countdown uses assigned season-round
ordinals and the largest scheduled fixture cluster spanning at most 96 hours,
with earliest-cluster ties. Fixtures inside their own main interval retain their
round; others use the nearest interval, later-round ties, never below the
assigned ordinal. Future scheduled fixtures participate without results or
played-status activation. Historical exports may contain revised dates.
Scotland retains its native 38-round numerical convention while every split
fixture is excluded from the experiment.

Native form ranks use each team's last 1, 5, 10 or 20 eligible current-season
matches, points/GD/GF/GA ordering, shared competition ties, and normalization
`(team_count-rank)/(team_count-1)`. Native opening-gate values of 1 are observed
values. Unsupported coordinates use neutral 0.5 plus one missingness indicator;
short expanding windows remain valid. Six Scottish three-round-robin seasons
and four curtailed 2019–20 scopes remain unsupported for ranks. Countdown is
available on every retained fixture.

`PhaseRankFeatures` is optional and disabled by default. `PhaseRankLookup`
contains immutable fixture identities, exact forecast cutoffs and bounded
coordinates, with no target results. Decoder routes append countdown/current
ranks to the shared fixture vector used by both heads. Historical routes append
receiver/opponent rank1 at each historical match's own original prematch cutoff
to attention and message paths at every layer. Reciprocal edges swap roles.
Schema, source identity, cache keys, persistence and native continuation checks
cover the added context.

Seven awarded records and eight missing fixtures received the separately
authorized source review. Repairs affect feature copies only; they do not add
supervised targets or encoder observations. Reviewed scores, source URLs and
conservative publication bounds are retained in
[`targeted_source_reviews.json`](../../experiments/gat_phase_form_rank_20261027_01/shared/checks/targeted_source_reviews.json).

## Frozen execution and checks

The fitting freeze is
[`FREEZE.json`](../../experiments/gat_phase_form_rank_20261027_01/FREEZE.json).
Two-layer snapshot and time-feature encoders use seeds 17, 42 and 73, matched
B/C initial states, B beta zero and C beta 0.1. Maximum 200 full-population
updates, patience 15, min_delta zero and best-checkpoint restoration are
unchanged. Only own-fold all-league inner raw outcome CE selects checkpoints,
rank windows and final cells. Outer predictions remain closed until all fits,
selections and the separately checked reporting implementation are sealed.

Preflight evidence includes 280 focused tests, 44 resume/regression tests,
two CUDA cold-process GAT resume tests, four phase-context continuation/routing
tests, four matrix/protocol tests, and real-input identity/tensor/native-producer
checks. The broader resume batch skipped four opt-in GPU cases; its two GAT GPU
cases subsequently passed explicitly. Two CNN GPU cases were outside this GAT
check. Source-preparation failures and their repairs remain in the logs.

A disposable fold-2 time-C/DE1 CUDA profile verified the all-13 validation
monitor and attached goal gradients. Warm update time was 15.33 seconds, peak
allocated CUDA memory 1.29 GiB and sampled process RSS 1.72 GiB. These are profile
measurements, not a forecast of the full matrix's stopping times.

The reporting contract includes normalized H/D/A RPS, 75 CE/RPS paired
contrasts, ten draw-loss contrasts, all 13 matched C-minus-B effects, marginal
Poisson goal diagnostics, retained-count bootstrap mixtures, phase/coverage
diagnostics and common-observed-update learning curves. Goal improvement alone
does not establish outcome improvement. Previously inspected periods remain
exploratory. No further grid, later holdout training, deployment, merge or push
is authorized by this handoff.

## Standalone execution recovery (2026-10-28)

The Codex restart interrupted the original terminal-owned runner after 24
completed fits. Its current fit resumed from the verified native checkpoint
at update 12 and completed, bringing the count to 25. At the user's request,
execution then moved to a hidden Windows process launched by the local WMI
provider, outside the Codex process tree and its job lifetime. The independent
launch root was explicitly verified to have no Windows job membership.
Python's virtual-environment redirector owns a separate child job; that job
is independent of Codex.

The handoff preserved all 25 completed fits and copied a hash- and
identity-verified continuation for `time_B__CD__fold_1__42` at update 24 before
stopping the old experiment process tree. The new worker resumed the same
model, optimizer, random state, stopping state and update budget in attempt 2.
It reached update 27 after both the launch command and the old Codex terminal
had exited. No model, data, selection rule, fitting freeze or reporting freeze
changed. The original and handoff checkpoints remain available for audit.

Two earlier administrative launch attempts stopped at process-isolation
checks before interrupting training; they are retained in `runner.log` and
the launch receipts. They are not additional model fits. The independent
orchestrator was configured to continue the declared matrix, selection gates,
reporting and final audit. These checks established process ownership but did
not verify console absence. The follow-up below supersedes the first launch.

The run's `shared/checks/standalone_process.json`,
`shared/checks/standalone_handoff_20261027_230242/` and
`shared/checks/standalone_verified_20261028.json` record the process ownership,
checkpoint transfer and observed continuation. Current progress remains in
`PROGRESS.json` and the active job's `progress.json`.

### Console-free launcher correction

At 08:15 JST, the controller and its process tree were no longer present.
Fit 26 had finished and written its verified artifacts at 08:08 JST, but the
controller had not advanced the manifest or started fit 27. No Python
traceback explained its exit. The earlier observations that training advanced
after the terminal closed remain true; they were insufficient to establish
continued orchestration or complete console independence. The cause of the
first controller's exit was not established.

At 08:18 JST, `shared/standalone_runner_v2.py` relaunched the unchanged frozen
entry point through the same CUDA environment's `pythonw.exe`. Python version,
environment prefix, PyTorch 2.9.0+cu130 and CUDA 13.0 are unchanged. The launcher
verifies WMI ownership, a launch root outside Windows jobs, and a zero console
window handle. Two sequential disposable child processes each verified console
absence, performed a small CUDA tensor calculation and exited with code zero;
the controller survived both and then resumed the matrix. These probes did not
fit a model or change experiment data. All 26 completed fit receipts were
hashed before resumption. Both scientific source freezes passed unchanged.

The superseding receipts are `shared/checks/standalone_process_v2.json`,
`shared/checks/standalone_v2_preflight.json` and the two
`shared/checks/standalone_v2_cuda_child_*.json` files. The first launch's
receipts remain preserved as historical evidence. The computer must remain
running and awake; automatic recovery after a Windows reboot is not installed.

## Reporting addition: goal RMSE (2026-10-29)

At the user's request, home and away goal RMSE are added as a separate
"curiosity only" side note, without contributing to model evaluation,
selection or success criteria. Each seed is scored separately; combined-fold
RMSE pools fixture squared errors before taking the square root. The report
retains the fitting-only goal-mean comparator and excludes dormant B goal
heads. This report-only addition requires no refitting and preserves the
training freeze. Its source history and verification are recorded in
[`REPORTING_AMENDMENTS.md`](../../experiments/gat_phase_form_rank_20261027_01/REPORTING_AMENDMENTS.md).


<!-- completed:gat_phase_form_rank_20261027_01 -->
## Season phase and form-rank study completed

All 156 regular-season fits completed and passed the saved-prediction, continuation, cutoff and prior-artifact audits. The common B-selected windows are {'fold_1': 10, 'fold_2': 20}; latest-fold inner selection recommends `time_B/N`. The fold-local selected procedure scores combined raw outer micro CE 1.012355 and normalized RPS 0.205926 over 8,473 retained fixtures, averaging separately scored seeds. Measured fitting time was 54.078 hours over 14742 full-population updates.

All 75 CE/RPS contrasts, ten draw-loss contrasts, 13 matched auxiliary effects, goal-rate diagnostics, native coverage and phase diagnostics are in the [complete report](../../experiments/gat_phase_form_rank_20261027_01/summary.html). No playoff enters targets or history. Ranks remain explicitly unsupported in the declared Scottish/curtailed scopes. Goal improvement alone is not outcome success; these repeatedly inspected periods remain exploratory. Stop for review; no push, merge or extra experiment.
