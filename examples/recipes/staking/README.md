# Offline staking replay

From the repository root, run `xdiyo-ui --workspace .`, open the local URL printed in the terminal and select **Staking replay**. Select an example, edit its inputs and policies, then choose **Run replay**. **Save recipe** and **Open saved recipe** use the builder’s workspace recipe store. **Download JSON** and **Import recipe** round-trip the same versioned file. The main builder also accepts replay JSON through its standard Open and Import controls.

The examples use seven bundled illustrative fixtures and a separate earlier sample. The `example:` inputs also work in an empty UI workspace. Replace these inputs with archived CSV or Parquet paths to run a development comparison. To reproduce the actual Compact46 comparison, import [euro13-development.json](euro13-development.json), enter the path to `Euro13-leaderboard-complete.zip` under **Forecasts path**, and leave **Outcomes path** empty. The reader verifies both report members by SHA-256, then separates outcomes from forecasts. The Python entry point returns a native `AnalysisReport` with independent plots, numerical tables and ticket-level audits for each named variant.

```python
from xdiyo_analytics.ui import read_recipe, run_recipe

recipe = read_recipe("examples/recipes/staking/matched-sizing-comparison.json")
report = run_recipe(recipe)
report.to_html("staking-development.html")
audit = report.studies[0].result.tables["allocation_audit"]
```

## Inputs and selection

Supply one row per query in the forecast file with unique `query_id`, stable `event_id`, timezone-aware `decision_at` and first `kickoff_at`, `p_H/p_D/p_A`, and decimal opening prices `o_H/o_A`. Draw replacement also requires `o_D`. Include observed `quote_at`, `probability_issued_at` and forecast provenance when available. An archived opening price without a publication timestamp leaves historical availability unverified. Mixed model streams and repeated event IDs require explicit pooling. Keep models, thresholds and ledgers separate for matched comparisons.

The selector chooses the higher H/A probability (home on a tie) and requires its EV to exceed the floor strictly. A draw probability at or above the veto removes that side. If draw replacement is enabled, an otherwise eligible vetoed side can become a draw at or above the draw minimum with EV strictly above the floor. Every policy receives the same selected query IDs and prices, including offers other policies cannot fund.

The independent result file uses one row per `event_id` with `outcome` (H, D, A, void or push) and timezone-aware `available_at`. Each selected query becomes a separate ticket. Missing results reserve funded stakes until release. Refunds return the stake. Outcomes never enter the sizing interface. For other existing ticket types, use `replay_bankroll` on the final `FrozenTable` and supply the native `settlements_from_legs` result. Unit impact requires a declared binary payoff with finite decimal odds greater than one.

## Policies, scaling and reviews

For outcome calibration, the earlier archive must include `prediction_origin` (`issued` or `chronological_oof`) and an explicit `trained_through` training-data cutoff strictly earlier than `probability_issued_at`. The fitter uses only outcomes released before activation. A ticket funded before activation with a later release still ties up capital when candidates are scored.

- **Flat 1u**, **Unit impact fixed initial capital** and **Unit impact compounded** isolate odds weighting and compounding. The impact stake is capital times `b / odds`. The starting capital is 250u in the examples. A reference stake of 1u at odds 2 corresponds to `b = 0.008`.
- **Calibrated once** matches starting stake using only earlier selected odds. **Outcome calibration once** scores a declared grid on earlier selected bets with chronological forecast provenance. A separate **odds_only_proxy** method accepts a declared league, period and side mix plus earlier odds, quote and decision times. Its average-stake target applies to that population. An absent archive uses the explicit starting scale. Contradictory inputs raise an error.
- **Annual review** uses explicit season or outer-fold boundaries. **Monthly review** starts at a declared local timestamp and repeats at the configured month interval. Specify local times in the review timezone or use offset-aware dates. Both use net log growth. The default expanding window maintains a constant-scale ledger for every candidate. The last-window comparison starts independent shadows at the same original capital at each boundary and excludes positions placed before that window. The active ledger always retains its own open positions and capital.
- Reviews count released, non-refunded eligible outcomes strictly before the boundary, including opportunities the active policy could not fund. The audit records the offered and released identity hashes, sample sizes, window, timezone, balances, applicable risk scores and each scale decision. An infeasible or underpowered review skips the switch. Ties within numerical precision or the configured improvement keep a feasible incumbent. Remaining feasible ties choose the smaller scale. Review constraints regulate scale selection. The separate risk limits regulate funding.
- **64u stepback**, **64u sticky**, **Uncapped stepback** and **Uncapped sticky** double the base stake on entry to each inclusive threshold. Sticky profit uses settled timestamp-group peaks, including peaks between decisions. Clear the cap field to allow uncapped stakes. **Capped cubic stepback** smooths the final 10% of each threshold using the cubic smoothstep. **Cubic with equity caps** clips each request at 2% of realized equity and limits combined outstanding stakes to 15%, before final rounding.
- The native ledger settles before tied placements and floors projected stakes to its configured quantum. The eight discrete archive examples place before tied settlements. Funded archive paths divide available cash across simultaneous requests with no extra rounding. Unconstrained archive paths maintain exact integer-cent profit, can require external capital and can reach negative equity. **Cubic archive clock** uses the funded placement-first clock without the discrete rung tolerance. The pre-existing fractional Kelly cap and native rounding continue to apply to native Kelly recipes.

## Verification and limitations

Native funding applies cash and exposure limits proportionally, then rounds each ticket down to the configured stake increment. The calculation uses the decimal values of the requests, limits and increment. With a 0.01u increment, two 0.29u requests each receive 0.29u when 0.58u is available. With cash even slightly below 0.58u, each receives 0.28u and the remainder stays in cash.

The native ledger accumulates settled stakes, returns and fees using decimal monetary inputs. An exact threshold advances the ladder immediately. For example, four 1u wins at 4.02, 4.02, 4.02 and 1.94 settle at +10u and the next stake is 2u. Drawdown in units and percent uses opening capital and the closing wealth at each timestamp, matching the plotted path and scale review. Individual settlement events remain available in the ledger.

Adaptive review automatically includes the initialized scale alongside the configured candidates, including an odds-matched scale calculated from earlier tickets. Each candidate row of a decision shares a stable `review_id`. The allocation audit and exported ticket stakes carry the ID of the decision that set or confirmed their scale. An explicit initializer links to `initial_calibration`. When a recipe starts from a fixed scale without calibration, its link is empty until a review chooses a scale. A skipped review preserves the previous link.

The December report has no quote publication timestamps. Its recorded result-release clock is used verbatim. For 18,465 of 18,474 fixtures it is exactly three hours after kickoff. The nine other release times are preserved. Parity establishes agreement with that archive clock, and the resulting historical accounting retains its unverified availability classification.

The matched development comparison used the archived Compact46 plain forecasts with Bayesian goal difference, 24% draw veto, no draw replacement and the same 2,279 offers for each variant. No additional forecasts were fitted. The strict binary diagnostic uses actual odds without rounding or cash projection. Its interval resamples entire decision timestamps with the same draws for both estimators and recalculates each turnover denominator. Funded replay ROI uses realized net PnL divided by funded, settled turnover. The report separates sides, bought draws, refunds and pending tickets. The scale and PnL traces support legend toggling within each policy block.

The replay repair checks cover 240 Python tests across staking, bankroll conservation, temporal provenance, ticket composition, odds, UI inventory and browser workflows. In Chromium, all 23 bundled recipe presets survived save, reopen and JSON download. An imported odds-matched adaptive recipe displayed the same decision IDs in the review and ticket tables. The four JavaScript composition form tests passed.

The [native comparison after the funding fix](development-comparison-decimal-funding-receipt.json) uses the same pinned inputs as the [previous receipt](development-comparison-receipt.json). All five policies funded the same number of tickets and reported identical turnover and ROI. Compounded profit changed from 130.45420000000001u to 130.4542u. Annual and monthly reviews each switched once, on July 1, 2023, from 0.008 to 0.016.

Run the archive checks from the repository root with the December development bundle.

```text
python examples/verify_staking_archive.py "path/to/Euro13-leaderboard-complete.zip"
python examples/compare_staking_archive.py "path/to/Euro13-leaderboard-complete.zip"
```

The verifier reads the report’s packed fixture, forecast and ticket arrays and checks the pinned December replay script hash. It compares exact ticket IDs, requested and funded amounts and ticket PnL for all eight paths, then checks reconstructed settlement timestamps and independently archived daily marks. The numerical receipts are [discrete archive parity](discrete-parity-receipt.json) and [matched development comparison](development-comparison-receipt.json). Earlier odds with verified publication times were unavailable for a real calibrated-once comparison. The separate capped-ladder report documents the cubic clock and curve, but its Compact46 incumbent has a different flat-ticket result. Historical cubic ticket-level parity requires the corresponding input and allocation archive.
