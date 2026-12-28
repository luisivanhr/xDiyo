# Bayesian calibration monitor

Use **Post-training analysis > Add > CalibrationMonitorReporter** to monitor
the probabilities of the Bayesian rating model itself. It is distinct from
the existing class reliability CalibrationReporter and from optimizers or
probability calibrators. No parameters are fitted, promoted, or changed.

## Standalone use (no downstream model)

Prepare the native, paired match history using the intended score basis and
scope. Choose explicit pre-match prediction cutoffs (for TeamForm, UTC midnight)
and result availability (honor reviewed completion/publication bounds). For
example, the native TeamForm 120-minute delay convention can be applied with
`form_availability`. This example uses a synthetic or development history
that the caller has authorized, not a holdout.

```python
from xdiyo_analytics.features.history import form_availability
from xdiyo_analytics.ratings import BayesianModel, build_bayesian_ratings
from xdiyo_analytics.reporting import CalibrationMonitorReporter

release = form_availability(history, available_at=None, result_delay_minutes=120)
cutoffs = history.kickoff_at.dt.floor("D")
# Use a BayesianModel with the intended config / score basis.
# For a calibrated challenger, load its frozen model including training_cutoff.
incumbent = BayesianModel()
runs = {
    "incumbent": build_bayesian_ratings(
        history, model=incumbent, available_at=release, cutoffs=cutoffs,
        team_seasons=team_seasons,
    ),
}
# Choose explicit evaluation fixtures: do not expose a sealed holdout.
queries = history.loc[history.side.eq("home") & evaluation_mask].copy()
queries["_rating_cutoff"] = cutoffs.loc[queries.index]
monitor = CalibrationMonitorReporter(window_days=90, min_matches=50)
report = monitor.report(runs, queries)
report.to_html("bayesian-monitor.html")
```

Use the same history, result releases, score basis and issuance rules for each
challenger. The native replay versions filter at each query cutoff; the
parameter bundle's training_cutoff must be no later than the issuance. The
report excludes earlier rows and unmatched observations and reports coverage.
A bare model without training_cutoff is treated as untimed fixed parameters,
not as a verified historically calibrated fit. Keep fit population and
activation provenance when constructing calibrated bundles.

The forecast ledger is a historical reconstruction from the replay snapshots,
not a claim that a live forecast was archived at that time. For deployment,
retain the actual issued forecast ledger and version identity separately.

## Builder and saved reports

Save each complete release-updated BayesianRatingRun using its native
`save(path)` method. Configure named sources under feature options ratings
(`input.BayesianRatingRun`, path to the saved run), or select the named rating
features already retained by the experiment. For example, the following
recipe fragment can be merged into a normal experiment recipe:

```json
{
  "feature_options": {
    "ratings": {
      "incumbent": {"component": "input.BayesianRatingRun", "params": {"path": "incumbent-run"}},
      "challenger": {"component": "input.BayesianRatingRun", "params": {"path": "challenger-run"}}
    }
  },
  "post_reporters": {
    "Bayesian monitor": {
      "component": "reporting.CalibrationMonitorReporter",
      "params": {
        "type": "overall", "partition": "score", "pooling": "first",
        "ratings": ["incumbent", "challenger"], "baseline": "incumbent",
        "window_days": 90, "min_matches": 50, "n_bins": 10,
        "block_days": 28, "bootstrap_samples": 1000, "interval": 0.95
      }
    }
  }
}
```

The existing fitted BayesianScoreAdapter.predict is a query-only, fixed-origin
prediction operation, not a replay of newly available outcomes over the
evaluation period. Its model output and downstream classifier predictions
are intentionally not automatically selected by this reporter. A saved
rating run containing only a training prefix cannot score absent evaluation
events. Load or replay the complete release-updated development history.
The default rejects kickoff-proxy release timestamps. Only explicitly opt
into allow_kickoff_proxy for a retrospective proxy study.

## Outputs

- Forecast ledger: exact fixture and fold identities, query cutoff, release,
  observed goals, H/D/A probabilities, expected goals, losses, score basis
  and parameter-version hash. An optional UTC as_of excludes not-yet-released
  observations from the monitoring population.
- Coverage and parameter-version tables include fit activation and parameters.
- Rolling log loss, normalized ordinal RPS and observed/expected goals, by
  calendar release time, with configurable window and minimum sample size.
  Equal-time result releases enter together. First/last pooling avoids
  repeated fixtures; occurrences draws separate fold paths.
- Reliability by outcome and by league/season, using a fixed probability
  partition and counts per occupied bin. Empty bins are not invented.
- Paired baseline minus challenger losses on exact matched fixtures,
  comparable issuance and fold; score basis, release and outcome must agree.
  Non-overlapping release-calendar blocks are resampled with a fixed seed.
  Intervals are descriptive, not sequential thresholds or automatic
  recalibration criteria. Report unmatched populations separately.

The native viewer renders the tables and clickable Plotly legends, including
a league/season reliability selector and paired interval plots. Reporter
configuration is independent of model fitting. Changing the monitoring
window does not change the forecasting model or its calibration.

A future recalibration policy may choose shadow candidates and decide when
to activate them; it must retain immutable forecast and coefficient versions.
That policy is not part of this read-only reporting component.
