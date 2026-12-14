# Reporting from saved results

Run `xdiyo-ui` in the workspace, then open **Report from saved results**. Tick one or more completed runs under `experiments/<experiment>/runs/`, or paste run directories one per line. Click **Build report** and **Download offline HTML**. One run opens its saved studies and plots. Multiple runs keep their original studies and, when the evidence exists, add comparisons of saved profit paths. A fitted estimator alone has no forecast population, ledger or reporting clock.

For an archived study, choose its preset and enter the evidence path. No JSON is required. **Open report config** and **Save report config** work independently of training recipes and input locations. Use **Build report** to change the layout without repeating analyses. **Reload inputs** explicitly rereads the files and runs the requested analyses again. The local builder retains one open selection.

Click a column heading to sort, or narrow the cohort with a filter. Paging follows filtering and sorting. Click a keyed row or press Enter for its details or its exact path. Each staking policy gets a separate Plotly block. Use **Compare all** to return to the overlay, then click legend entries to hide or restore strategies. The CSV contains the complete source table, including rows beyond the current page, at source precision. A dash indicates a missing display value.

## Python and CLI

```python
from xdiyo_analytics.reporting import load_saved_results, report_from_saved

report_from_saved([run_a, run_b]).to_html("comparison.html")
saved = load_saved_results(run_a)
print(list(saved.tables))
saved.report({"schema_version": "xdiyo.report/v1", "title": "Development"}).to_html("dev.html")
```

Use trusted local runs. Loading reads retained evidence without restoring fitted models, writing to experiment indexes, fitting or recalibrating. Available tables depend on retention, for example `fold/1/metadata`, `fold/1/prediction/probabilities` and `<study>/overall/bankroll_ledger`. Multiple runs prefix names with the run ID. A missing table or path raises an input error. A legacy single-run HTML document can still be viewed as saved. Recomposition uses its available numerical studies only.

```text
xdiyo-report saved RUN_A RUN_B -o comparison.html
xdiyo-report saved "Euro 13 Model Leaderboard" --config examples/recipes/reports/euro13.json -o euro13.html
xdiyo-report saved gat_hda_heads_windows_20261112_01 --config examples/recipes/reports/gat_heads.json -o heads.html
```

The CLI creates a new HTML file. Replace the input names with local paths. The [Euro 13](../../examples/recipes/reports/euro13.json) preset accepts the extracted directory or a ZIP with `SHA256SUMS` and `data/` at its root. The [GAT heads](../../examples/recipes/reports/gat_heads.json) preset reads the development archive with `BETTING_PROTOCOL.json` and `analysis/COMPLETE.json`. Both check pinned evidence and parse data only. Neither needs a training checkout. The existing `curves`, `portfolio` and `tickets` CLI templates remain available.

## Other evidence and layouts

Use the **Archived tables** preset for a native table export or a local `manifest.json` such as

```json
{"schema_version":"xdiyo.evidence/v1","tables":{"accounts":"accounts.parquet","daily":"daily.csv"}}
```

Files must be relative CSV or Parquet paths within the archive. Prefer Parquet for typed identifiers, nullable numbers and dates. The following is a separate report file.

```json
{
  "schema_version": "xdiyo.report/v1",
  "preset": "evidence",
  "blocks": [{
    "id": "accounts", "data": "accounts", "key": "account_id",
    "columns": [
      {"field":"strategy","type":"text"},
      {"field":"policy","type":"text"},
      {"field":"profit","label":"Net PnL","type":"number","digits":2,"unit":"u"}
    ],
    "filters": ["policy"], "filter_group": "portfolio",
    "sort": [{"field":"profit","direction":"desc"}], "page_size": 50,
    "curve": {"data":"daily","key":"account_id","series":"strategy","policy":"policy",
              "x":"time","y":"cumulative_profit"}
  }]
}
```

Block IDs extend or override defaults. Named column overrides merge by `field` in presets with explicit columns. Other lists such as sort and filters replace only the named list. Types are `text`, `date`, `integer`, `number` and `percent` (a fraction displayed times 100). Use `number` with unit `%` for values already in percentage points. Filter entries accept a field or an object with `field`, `label` and an initial `value`. Set the same `filter_group` on related tables to share changes to like-named filters.

Keys must be complete and unique. The path table repeats the key in saved time order, including original ordering at equal times. Supply the retained cumulative value and explicit UTC timestamps (`Z` or `+00:00`). Optional `overlay_by` separates alternatives within a policy, such as draw veto. Omit `curve` for a table of scores or other precomputed results.

## Optional calculations

The `analysis` list contains named operations. Each `id` becomes a table and a default block. No operation is implicit. From Python call `prepared = saved.analyze(operations)` once and reuse `prepared.report(layout)` for each view.

* `leaderboard` accepts the native reporter's `weights` and optional `selectors`. It groups by retained forecast clock and scored sample. Unknown clocks remain unranked. Generic evidence tables are descriptive and have no inferred comparability.
* `{"id":"Fixed stakes","operation":"exclude_contributions","data":"ledger"}` omits each season's additive `net_pnl` contributions from a single saved account while keeping later stakes. Specify `season` and `pnl` for other column names. Supply a contribution per ticket, never a cumulative balance.
* `replay_without` takes a seasonal forecast table in `data`, an `outcomes` table and a validated fixed native `staking_replay` object in `recipe`. It calls the existing engine on the remaining forecasts and their outcomes. Later funding can change. It needs event and query IDs, kickoff and decision times, probabilities, opening side odds, outcomes and result release times. Adaptive reviews, recalibration and legacy simulation are excluded from this operation.

## Development reconciliation

| Archive | Scope and accounting | Export checked |
| --- | --- | --- |
| Euro 13 | 18,474 fixtures. Positive EV, chosen draw veto and archived opening odds. Decisions precede simultaneous settlements. | 4,368 accounts across 13 policies, 61,348 table entries and 6,193,824 daily path values |
| GAT heads | 18,287 fixtures per stream, 12 streams and four folds. UTC kickoff-day cash, simultaneous funding and end-of-day settlement. | 48 accounts across four policies, 27,576 table entries including strategy names and 68,016 daily path values |

Run the following on the two **extracted development archives** and the corresponding HTML files. It reads embedded table values and expands each path, independently checking the archived CSV, data assignments and Parquet. The Euro 13 leaderboard treats minimum external cash as inapplicable for funded variants.

```text
python examples/verify_saved_reports.py "Euro 13 Model Leaderboard" euro13.html gat_hda_heads_windows_20261112_01 heads.html
```

The two populations and clocks differ. Do not pool their ranks. Original opening-quote availability remains unverified. Euro 13 has 4,021 nonzero differences between summary PnL and archived path endpoints. The largest absolute gap is 0.25u on `46-20-lookup-without/30/ladder_open_sticky`, a loss of about 941 trillion units. Both archived series are preserved without rebasing. The Euro 13 win rate divides recorded wins by tickets and leaves zero-ticket rows missing. GAT RPS and conditional scores come from its retained tables.

The shared components cover saved-run loading, explicit archive import, typed tables, filters, linked policy overlays, configuration and offline export. Source-specific file names, integrity checks, identities, score conventions and clocks live in the adapters. New evidence formats may need an adapter. Generic paired intervals, new score estimation and replay grids remain separate work.
