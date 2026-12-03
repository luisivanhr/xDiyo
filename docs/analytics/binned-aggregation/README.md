# Binned history features

`BinnedAggregate` groups one team's previous matches by scalar B and reduces scalar A in each class. It is opt-in. In the experiment builder add **Binned Aggregate** to a named feature and select the two operands, bin definition and reducer. Each operand can be a native statistic or a scalar feature expression, including an arithmetic expression, lag or Bayesian rating. Select one period, perspective and field per operand.

```python
from xdiyo_analytics.features import (
    BayesianRating, BinnedAggregate, FixedBins, QuantileBins, Stat, evaluate_features,
)

on_target = Stat("ALL", "Shots", "shotsOnGoal")
total_shots = Stat("ALL", "Match overview", "totalShotsOnGoal")
profile = BinnedAggregate(on_target, total_shots, FixedBins((8, 12, 16)),
                          window=20, venue="home")
diagnostics = {}
X = evaluate_features(history, {"accuracy_profile": profile}, binned_diagnostics=diagnostics)
# X has four aggregate columns. diagnostics["accuracy_profile"][i] describes row i.

opponent = BayesianRating(side="against", fields=("attack_mean",))
lookup = BinnedAggregate(on_target, opponent, QuantileBins(5, "league", min_reference=60),
                         aggregation="median", lookup=opponent)
X_lookup = evaluate_features(history, {"opponent_class_median": lookup})
```

Use the statistic's actual group in your selected publication. The standard lookup takes a pre-match scalar in the same units as B. For an observed B, a lag or forecast is a possible lookup. Using the target's observed match statistic directly is rejected.

## Windows and classes

The profile inherits the evaluator’s exact prediction cutoff, including an explicit intraday, frozen-round or calendar-day cutoff. Ordinary rolling features, binned windows, league quantiles, derived operands and pre-match lookups use the same issuance. Finished source rows must have started strictly before it and satisfy the selected result availability at or before it. The native reviewed `result_available_at` bound applies to resumed matches. If only a later completion date is known and the release proxy predates it, feature evaluation conservatively waits until the next local day. An explicit release on the completion day retains its exact time. With no supplied cutoff, evaluation uses the usual target kickoff.

Rebuild any binned features prepared with commit `276c0479` before comparing or fitting models. That version truncated issuance to local midnight.

The normal history grouping, kickoff ordering and venue filter apply before taking the last `window` match slots. Set `venue` to `"all"`, `"home"` or `"away"`. Missing A or B still consumes a slot. Match windows may cross seasons under the usual grouping.

- **FixedBins(edges)** takes interior cuts. For cuts 8 and 12 the classes are B < 8, 8 ≤ B < 12, and B ≥ 12. An empty cut list gives one class.
- **QuantileBins(count, population, min_reference=1)** takes linearly interpolated quantiles of finite historical B, independently of A. Use `"window"` for the selected team window or `"league"` for all eligible team-match observations in that competition across the supplied history, including other teams and venues. Supply complete league histories for league quantiles.
- Each snapshot uses one set of cuts for every historical assignment and the optional lookup. Exact ties go to the higher class, including above all repeated cuts. Coincident quantiles leave empty classes in place. Until the quantile reference reaches its minimum size, every profile and lookup aggregate is missing, including count. The diagnostic counters show zero assigned observations during this period.

## Outputs

The default `aggregation="mean"` is the arithmetic average. Other options are `"median"`, `"count"` and `"sum"`. **Occupancy** counts finite B assigned to a class. **Count(A)** counts those assigned rows whose A is also finite. A zero measurement counts as valid. Empty or entirely missing A yields zero for count and missing for the other reducers.

Without a lookup the feature returns one column per class, ordered low to high. A single class or a lookup uses the feature's unsuffixed name. Edges, occupancy, valid counts, aggregates and ordered source event IDs are available separately in the optional diagnostics for each named profile, aligned to input row order.

Positive `shrinkage=k` is supported only for mean. In an occupied class with valid A it gives `(sum(A_bin) + k * mean(A_window)) / (count(A_bin) + k)`. The prior uses finite A across the eligible team window. This reproduces the corresponding populated classes in the earlier Bayesian opponent-strength mean profile with the same reference, window and weight. With shrinkage enabled, the explorer displays both the arithmetic mean and the shrinkage-adjusted mean, including the weight. The old profile supplied the prior for empty classes; this operator returns missing there.

## Animated explorer

Run `xdiyo-ui` and open **Binned aggregation explorer** in the sidebar. The native Study explorer opens on **Mean**. Its synthetic shots-on-target example uses four total-shot quantile classes and a 20-match window. There are 25 pre-match snapshots so you can see the initial empty history, a full window, and four replacements. Bars measure occupancy. The values underneath use the selected reducer. Hover or focus a bin to read its interval and valid-A count. Play, pause, step, scrub or reset without preparing an experiment.

To use a prepared team history and save a self-contained report:

```python
from xdiyo_analytics.reporting import binned_explorer

report = binned_explorer(history, profile, team_id=team_id, competition_id=competition_id,
                         value_label="Shots on target", value_unit="shots", class_label="Total shots")
report.to_html("shots-profile.html")
```

The selected team controls the displayed frames. Evaluation still receives the full history for the chosen reference population. All four reducers are computed by the native operator. The browser only selects and displays the resulting frames.
