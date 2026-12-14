# Japanese boat racing: implementation plan

Assessment date: 2026-10-24 JST. Source checkout: `0cb13cac`.
Status: proposed design; no analytics, collectors, or models have been implemented by this assessment.

**Recommendation:** add a separate `xdiyo_analytics.boatrace` domain and a `BoatRaceExperiment` facade over the same execution engine used by football. Reuse training, selection, checkpoints, persistence and reporting contracts. Give boat racing its own ingestion, histories, features, targets, calendar policy and ticket settlement.

The existing corpus has nearly complete matched coverage, according to the user's clarification. The supplied files are format examples; their different dates are not a dataset-readiness blocker. Coverage checks below handle residual gaps and revisions. The two explanatory attachments are reference material, not additional implementation instructions.

## 1. What can be reused

Paths in this section are relative to `src/xdiyo_analytics/` in the inspected checkout.

| Layer | Implementation decision | Evidence |
|---|---|---|
| Experiment orchestration | Extract one shared engine; retain `FootballExperiment`; add `BoatRaceExperiment`. Both run preparation → selection → training → reporting → optional refit → persistence. | `experiments/football.py:221`, `:345` |
| Dataset carrier and model contract | Reuse `ModelDataset`, `FitContext`, `PredictionContext`, `ModelAdapter`, `TrainingResult`. | `datasets/assembly.py:9`; `training/contracts.py:49` |
| Model selection and execution | Reuse `Candidate`, nested `ModelSelection`, `TrainingRunner`, execution controls, checkpoints and serializers. | `selection/core.py:401`; `training/runner.py` |
| Event grouping | Preserve exact group identities; the existing grouping algorithm supports more than two participants. Add an `event_columns` alias for legacy `match_columns`. | `splits/core.py:111`; `datasets/assembly.py:29` |
| Time and calendar handling | Extract the block-window algorithm; add a configurable event clock. Football keeps its present defaults; boat racing uses JST days/weeks and explicit decision times. | `splits/temporal.py:77`; `splits/core.py:64` |
| Numerical reports | Reuse analysis contexts, `StudyResult`, `Artifact`, rendering and applicable correlation/importance/learning-curve reporters. Add race-specific forecasts, calibration and tickets. | `reporting/contracts.py:39`, `:114` |
| Parquet integrity | Extract neutral read/write/manifest utilities; retain separate domain schemas. | `data/loading.py:44`; `scraping/sofascore/export.py:76` |
| Domain logic | New loaders, histories, feature context, labels and assembly. Existing assembly requires home/away identities and two team rows. | `data/loading.py:94`; `datasets/assembly.py:78`, `:151` |
| Tickets | New within-race probability and settlement logic. Existing parlays combine different fixtures and multiply odds/probabilities. | `evaluation/tickets.py:167`; `evaluation/all_combinations.py:18` |

Do not create synthetic home/away teams, football rounds or seasons for racers. The second workspace, `Architecture/pipelines`, supplies useful generic design vocabulary but is a scaffold with unfinished execution capabilities; it should not replace xDiyo's existing engine or become a dependency.

### Small shared changes

1. Introduce `experiments/core.py: ExperimentRunner` with the existing run/load flow, including report refresh and optional refit, parameterized by domain, result kind and default report titles. Public facades remain thin.
2. Retain positional dataclass compatibility. Initially, boat datasets may internally populate `match_columns=("race_id",)` while exposing `event_columns`; this is a shared grouping field, not a football data model.
3. Add `event_time_column`, defaulting to `kickoff_at`, to split creation and timeline analysis. Apply it in `splits/core.py`, `splits/temporal.py`, relevant CPCV accessors, and `analysis/pre_training.py:92` / `post_training.py:120`. Boat policies use the recorded sales-close clock; do not invent actual start times from B files.
4. Add a neutral calendar-block helper used by both football and boat split wrappers. Continue using existing `Fold`/`SplitPlan` outputs.
5. Add `domain` to recipes, defaulting absent values to `football`. Dispatch loaders, preparation, target/feature catalogs and reporters by domain; share model/search/execution controls. Register packages explicitly in `pyproject.toml`, which currently enumerates them, and rebuild UI inventory.
6. Include domain, schema/layout versions, numerical source fingerprints, decision policy and class ordering in fitting identity. `PreparedExperiment.outputs` is retained but is not itself a numerical identity input: predictor/target-relevant external revisions also belong in `config`. Fingerprint consumed tables/projections rather than an entire publication containing unrelated payout changes; preserve full raw-source lineage separately.
7. Add a separate report-resource signature for quotes, settlement data and settlement rules. On reuse, bind newly prepared report resources, recompute affected reports and persist those resource references with the new analysis revision. Current reuse reads old `result.prepared.outputs` (`football.py:352`), so hashing new resources alone is insufficient. Payout-only corrections must refresh reports without changing fitting identity; corrections to model labels/features must invalidate fitting.
8. Add availability-aware early-stopping partitioning and a joint-output calibration extension as specified below. The current validation/calibration implementations are not sufficient unchanged for every boat model.

Two compatibility tests are mandatory. Recovery currently checks a dataclass's original defining module (`experiments/recovery.py:472`): retain the old definitions of `PreparedExperiment`, `ExperimentResult` and `RefitPolicy` initially, or add explicit versioned migrations. A re-export alone is insufficient. Also, source hashing currently covers almost the whole package (`recovery.py:741`); adding boat code can invalidate football cache keys. Preserve explicit loading of old runs and document this invalidation; domain-scoped hashing is a separate change.

## 2. Domain package and identities

```text
src/xdiyo_analytics/
  experiments/core.py, boatrace.py       # shared engine and public facade
  data/parquet_io.py                    # extracted neutral integrity utilities
  boatrace/
    contracts.py, loading.py
    parsing/{common,fan,program,results}.py
    ingestion.py, reconciliation.py
    snapshots.py, history.py, features.py
    labels.py, assembly.py, splits.py
    models.py, markets.py, quotes.py, tickets.py, settlement.py
    reporting.py, recipe.py
```

Keep network collection in an optional external collector or `scraping/boatrace/`; installed analytics must not import `scraping.sofascore`. Raw capture, deterministic parsing and model preparation are separate stages.

| Identity | Definition |
|---|---|
| Venue | Official two-character code, e.g. `"04"`; never discard leading zeros accidentally. |
| Race | `boatrace:2026-10-23:04:01`, derived from local race date, venue and race number. |
| Entry | `(race_id, boat_no)`; `boat_no` is the program/ticket number, normally 1–6. |
| Racer | Registration number as a string. Names are display attributes, not join keys. |
| Meeting | Official meeting ID, or `(venue_id, verified_start_date)` with provenance. Titles recur. Inferring start date from meeting-day number is provisional because interruption can break it. |
| Equipment | `(venue_id, equipment_type, number, allocation_cycle_id)`. Motor/hull numbers are reused; absent cycle evidence, restrict histories to a verified scope such as the current meeting. |
| Decision | A race, forecast policy and issued cutoff; persist a `decision_id` and the schedule version used. First release runs one forecast horizon per experiment. |

Model a meeting as a venue event containing dated sessions and races. Preserve meeting day, race number, title, grade/stage when known, fixed-entry flag and distance. Meeting day is not a global round: different venues have independent calendars. A racer can enter multiple races per day. Do not assume every venue-day has twelve races or every race has six starters.

**Boat number and actual course are distinct.** Ticket selections reference boat numbers. Observed course statistics and actual entry course have their own fields. Current venue pages publish both course finish rates and boat-number-to-course frequencies; store them separately. [Official venue example](https://www.boatrace.jp/owpc/pc/data/stadium?jcd=14).

## 3. Canonical tables and storage

Use Arrow-native scalar columns: strings for external IDs, `date32` for JST race dates, `timestamp[us, UTC]` for instants, nullable small integers for positions/counts, booleans for flags, and integer JPY for stakes/payouts. Use `decimal128(12,4)` for captured odds, converting explicitly to floating point for models. No pickled Python objects or JSON strings standing in for relational tables.

All versioned records reference `source_id`; dynamic records carry `available_at`, `availability_basis` and a revision/snapshot ID. An unknown timestamp remains null. Published-statistic tables carry their calculation window as well as their availability.

| Table | Row grain / key | Essential payload |
|---|---|---|
| `sources` | One raw receipt | Kind, URL, archive/member, raw SHA256/path, retrieval/publication times, encoding, layout/parser version |
| `venues` | Venue and attribute version | Name, location, water type/tidal flag, static attributes, effective/observed dates |
| `venue_priors` | Venue, snapshot, statistic, nullable `boat_no`, nullable `course_no` | Value, unit, denominator if published, period start/end; the course-acquisition matrix uses both position dimensions |
| `meetings` | Meeting ID | Venue, verified dates, title, grade, identity evidence/confidence |
| `races` | Race, schedule revision | Meeting/day, date/venue/race number, distance, stage/name, fixed entry, scheduled close, schedule availability, status |
| `entries` | Race, boat number, program revision | Racer, age/weight/branch/class, national/local scores and top-two rates, motor/hull numbers/rates, positional meeting-result string |
| `racer_terms` | Racer, term, source revision | Term year/half, calculation window, publication/availability, demographics, score, starts/finishes, class history |
| `racer_course_terms` | Racer term, course | Entries, top-two rate, start summaries, finish counts, incident counts |
| `pre_race_observations` | Race, boat or race scope, receipt | Exhibition time/course, measured weight, equipment changes, weather/wind/waves; each with measurement and availability times |
| `results` | Race, boat, result revision | Numeric rank nullable, original result/status code, actual course, raw and parsed start/race times, result availability |
| `race_outcomes` | Race, result revision | Official race status, winning technique, reported conditions, result-source completeness |
| `market_settlements` | Race, market, settlement revision | Normal/void/refund/special/unresolved status, completeness, refund scope/evidence, availability |
| `payouts` | Race, market, revision, payout component | Canonical selection or market-wide scope, settlement type, integer payout per ¥100, popularity if supplied |
| `odds_snapshots` | Race, market, receipt | Snapshot ID, original receipt ID, phase, original observation time, verified response-receipt/source-update times, schedule revision, source ID, expected/observed count |
| `odds_quotes` | Snapshot, selection | Boat tuple/key, scalar or low/high odds, observation state, raw text |
| `coverage` / `parse_issues` | Expected component / issue | Expected/observed counts, missing/invalid reason, source hash, line/byte span, severity, raw reference |

`results` and `payouts` are separate: finishing order does not fully determine monetary settlement. Allow multiple winning combinations, market-wide special payouts, and market-specific voiding. Distinguish missing source data from an official empty or unavailable market.

Proposed layout:

```text
data/boatrace/
  raw/<source-kind>/<download-date>/<sha256>.<original-extension>
  _tables/race_date=YYYY-MM-DD/versions/<version-id>/*.parquet
  _tables/race_date=YYYY-MM-DD/CURRENT.json
  dimensions/<table>/versions/<version-id>/*.parquet
  manifests/<version-id>.json
```

Use Zstandard compression, matching the existing exporter. Publish immutable versions, verify round-trip schema/rows/content, then atomically update `CURRENT.json`. A manifest records domain/schema version, source hashes, parser/layout versions, table paths, hashes, bytes, row counts, schema fingerprints and coverage. Load only requested dates/venues/columns; keep odds separate from entries to avoid multiplying six entry rows by hundreds of quotes. Start with daily partitions; compact older odds by month/venue when measured file sizes justify it. Keep generated data/raw captures local by default and add explicit ignore rules; current exceptions for football `_tables` do not cover this new root.

## 4. Parsing and ingestion contracts

The example files were inspected as bytes. These are acceptance fixtures for their identified versions, not a specification for every historical format.

| Example | Verified structure |
|---|---|
| `fan2510.txt` | 1,625 nonempty records of 416 CP932 bytes; embedded **2026 term 1**, calculation window **2025-05-01–2025-10-31**; trailing blank line |
| `B260306.TXT` | 2026-03-06; 11 venues, 132 races, 792 entries; entry records 79 bytes |
| `K050104.TXT` | 2005-01-04; 21 venues, 251 races, 1,506 results; result records 66 bytes; one venue has eleven races |
| `odds_sample.csv` | 2026-10-23; venue 04, races 1–3; 9,954 rows, 158 receipts: 79 win snapshots × 6 and 79 trifecta snapshots × 120 |

```python
read_raw_source(path, *, source_kind, source_url=None,
                retrieved_at=None) -> RawSource
parse_fan(raw, *, layout_version) -> ParseResult
parse_program(raw, *, layout_version) -> ParseResult
parse_results(raw, *, layout_version) -> ParseResult
normalize_odds(rows, *, source, schedule_snapshots=None) -> ParseResult
reconcile_races(programs, results, *, strict=True) -> ReconciliationReport
publish_boatrace_tables(tables, root, *, schema_version,
                       scope, provenance, compression="zstd") -> Manifest
load_boatrace(root, *, dates=None, venues=None, tables=None,
              version=None, verify_hashes=True) -> BoatRaceData
```

`RawSource` preserves original bytes and hashes. `ParseResult` contains typed tables and structured issues; parsing never invents publication times. `reconcile_races` joins on date/venue/race/boat number, verifies racer identity, and returns matched, missing and conflicting records. Never silently join on names or choose conflicting revisions by file order.

Read B/K/FAN as bytes, remove line terminators for parsing only, slice fields by versioned byte offsets, then decode each field with strict `cp932`. Retain source bytes, positional spaces and line numbers. Normalize full-width digits only after slicing. Decode the two explanatory documents as UTF-8; they are not raw feeds. Quarantine unknown/truncated layouts and contradictory identities; do not use decoding replacement characters to conceal errors.

B/K require a state machine: file start → venue start → meeting/date → optional venue payout-summary block → repeated race-detail sections → venue end → file end. Each race detail contains a header, entries/results, and any payout/continuation lines. K's venue summary can precede the first race detail. Use markers such as `STARTB`, `NNBBGN`, `NNBEND`, `FINALB` and their K equivalents. Parse race headings independently, including distance, deadline and `進入固定`. Check embedded dates against archive metadata with explicit century handling.

The fan layout changed in late 2014. Derive its term/window from the record, not its filename. Store an explicit layout version and the official specification used. [Official byte-layout definition](https://www.boatrace.jp/owpc/pc/extra/data/layout.html).

`勝率` is a points-per-start performance score, not a probability of winning. Name it `win_score`; reserve `win_probability` for a modeled probability. Preserve source percentages and provide explicitly named fractions. [Official score definition](https://www.boatrace.jp/owpc/pc/extra/enjoy/guide/jiten/12/y_100.html).

The K fixture includes `F`, `K1`, `S0`, `S1`, `S2`, `L1`, raw timings such as `F0.04`, empty payout fields and 21 `特払い 70` lines. Keep status codes separate from rank; nonfinishers are not sixth-place finishers. Parse payout continuation rows and cross-check summary versus detailed payout sections without duplicating payments. Historical status-code semantics require a versioned codebook, not guesses based on the initial letter.

### Initial byte-layout fixtures

Offsets are zero-based, half-open, excluding CR/LF. B/K offsets below are verified against these examples; require additional fixtures before declaring historical-version support.

```text
FAN (416 bytes)
0:4 racer ID; 4:20 name; 20:35 kana; 35:39 branch; 39:41 class
41:42 birth era; 42:48 birth digits; 48:49 sex; 49:51 age
51:54 height; 54:56 weight; 56:58 blood group
58:62 score /100; 62:66 top-two percent /10
66:69 firsts; 69:72 seconds; 72:75 starts; 75:77 finals; 77:79 titles
79:82 mean start /100
82:160 six 13-byte course blocks:
  entries(3), top-two percent(4)/10, mean start(3)/100, start rank(3)/100
160:166 three prior classes; 166:174 previous/current ability (4 each)/100
174:178 term year; 178:179 half; 179:187 window start; 187:195 window end
195:198 training term; 198:402 six 34-byte course outcome blocks
402:410 four course-less status counts; 410:416 birthplace

B entry (79 bytes)
0:1 boat no.; 2:6 racer; 6:14 short name; 14:16 age; 16:20 branch
20:22 weight; 22:24 class; 24:29 national score; 29:35 national top-two %
35:40 local score; 40:46 local top-two %; 46:49 motor; 49:55 motor top-two %
55:58 hull; 58:64 hull top-two %; 64:76 meeting results; 76:79 other race no.

K result (66 bytes)
2:4 finish/status; 6:7 boat no.; 8:12 racer; 13:29 name
29:32 motor; 34:37 hull; 38:43 exhibition; 44:47 actual course
48:55 raw start timing; 56:66 raw race time
```

B values already contain decimal points; do not apply fan scaling. For a course with zero observations, preserve source zeros but emit missing modeled averages and an observation-count feature. Implement the full FAN field-spec list from the supplied/official layout, including named incident counts and era conversion; assert that its total width matches the declared version.

## 5. Collector output contract

The analytics boundary accepts source bytes plus a receipt manifest and normalized typed rows. CSV is acceptable as an exchange format; Parquet is the canonical analytical storage.

The existing odds columns map as follows:

```text
date → race_date_jst; venue → venue_id; race → race_no
combination → validated canonical selection_key + boat tuple
market → versioned market enum; phase → collector_phase
observed_at → original capture timestamp (explicit +00:00; clock semantics to verify)
odds → nullable decimal; observation_state/raw_text → preserved unchanged
receipt_id → original opaque identity (not assumed to be a hash)
```

The fixture contains 73 `quoted_zero` rows with blank numeric odds and raw `0.0`; these are unavailable prices. Its `opening` phase contains 16–27 receipts per race. Define `opening_observed` as the earliest eligible priced snapshot in a stated collection window, without claiming it was the market's first published price. Define cutoff selection as the latest eligible snapshot received before the decision. Do not treat phase as a timestamp or overwrite repeated captures. Markets have different receipt times; select each independently under the same decision cutoff.

Extend collector receipts with `source_url`, raw body/archive reference and SHA256, requested/received times, official update time when present, parser version, response status, schedule revision and deadline as observed, expected combinations, completeness and failure reason. Verify whether the existing `observed_at` represents request start, response completion or another collector clock before using it as strict availability; UTC formatting alone does not establish this. Preserve fetch failures and closed/unavailable responses in coverage, rather than writing synthetic prices. A CSV export alone cannot establish these missing fields retrospectively.

For prices used in a decision, require receipt time ≤ decision time and any known source-update time ≤ decision time. Measure quote age against official update time when supplied, otherwise receipt time with a weaker freshness flag. Check valid combination, priced state, active field as known then, market completeness policy and configured maximum age. Valid normal odds can equal 1.0; do not apply football's `odds > 1` validator. Permit low/high price ranges for future place/wide capture.

Collection implementation order:

1. Enumerate B/K archive links for requested dates and fan term links; save compressed archives and extracted original bytes. Validate archive members and use a supported LZH extractor. Replay local captures for parser development. [Official download page](https://www.boatrace.jp/owpc/pc/extra/data/download.html), [B archive](https://www1.mbrace.or.jp/od2/B/dindex.html), [K archive](https://www1.mbrace.or.jp/od2/K/dindex.html).
2. Discover all venue-data links from the official index; capture page versions and each statistic's calculation window. Collect on observed revisions, rather than on every race. [Venue index](https://www.boatrace.jp/owpc/pc/extra/data/stadium/index.html).
3. Reuse the existing odds collector's receipts where available. Add schedule revisions and optional pre-race exhibition/conditions captures. A reasonable configurable policy is program/day capture plus decision horizons such as T−10 and T−2 minutes, with bounded retries and request pacing; this is a proposal, not a claim about the current collector.
4. Capture official results, refunds and payouts after availability; reconcile later revisions. Keep open, closed, final-result and settlement states distinct. Do not derive decisions from the eventual deadline if it was revised after the decision.

The archive landing pages are legacy framed pages; exact archive discovery/extraction still needs an integration check during implementation. This assessment has not changed or bulk-run any collector.

## 6. Availability and feature construction

Use three distinct clocks: what a statistic describes (`period_start/end` or event time), when the publisher made it available (`published_at`), and when the collector obtained it (`observed_at`). Store ingestion time separately. Resolve `available_at` with an explicit basis: `observed`, `documented_publication`, `conservative_proxy`, or `unknown`.

For strict prospective replay, information must have been received by the decision. For historical archives, use documented publication evidence where available; an explicitly configured proxy is a separate retrospective experiment mode. Never backdate today's receipt silently, equate fan period-end with publication, or backfill today's venue statistics into earlier races. If historical K release times are unavailable, a declared next-day-or-later policy permits conservative daily histories but does not validate intraday replay. Unknown availability cannot enter a strict as-of join.

Current-race finishing order, actual start timing, actual course, final conditions and payouts are excluded from predictors. Exhibition is substantively pre-race, but exhibition copied from K has post-race provenance; use it only from an independent pre-race capture known by the cutoff. Apply the same rule to weather and wind.

```python
build_decisions(races, policy) -> DataFrame
# race_id, decision_id, decision_at, schedule_revision, horizon

build_race_snapshots(data, decisions, *, availability_policy) -> RaceSnapshots
# latest eligible program, terms, venue priors and observations per decision

build_racer_history(results, decisions, *, windows, update_policy) -> HistoryData
# racer, racer/course, racer/venue, meeting and equipment histories;
# only earlier results with known availability, never current-race data

evaluate_boat_features(snapshots, history, spec) -> BoatFeatureData
# keyed entry_features[E,F], race_features[N,C], lineage and missingness

create_boat_labels(results, payouts, spec) -> BoatLabelData
# winner, observed ranks/statuses, target availability and separate settlement data

assemble_race_dataset(features, labels, decisions, *,
                      drop_missing_targets=False) -> ModelDataset

prepare_boatrace(data, *, prediction_policy, features,
                 targets, splitter) -> PreparedExperiment
```

Feature families for the first release: boat-number indicators; B national/local score and top-two rates; racer class/age/weight; published fan course statistics with sample counts; motor/hull rates; lagged racer finishes and start timing; course/venue effects; verified meeting history; distance/stage/fixed-entry context; missingness and history length. Add pre-race exhibition/conditions and odds in separate named ablations when their availability evidence supports them.

Use past official results to construct rolling venue priors for historical periods. Smooth sparse racer/course/venue estimates using only permitted history or fit-scope counts, recording denominators. Treat current-meeting strings as published snapshots; do not reconstruct them using future results. Use lane-to-course priors explicitly if estimating expected course effects; do not rename course-1 performance as boat-1 performance.

Keep numerical rolling/weighted/moment calculations reusable where they are independent of football context. Build a new history index/context for racers and equipment. Do not call football's team/opponent history builder. All fitted imputation, scaling, encoding, feature selection and learned priors remain inside the candidate's permitted training scope.

`ModelDataset.metadata` contains identities, decision/schedule clocks and availability controls, with a prediction-safe field allowlist in boat adapters. Keep ranks, incident outcomes and payouts in `y` or post-report resources. The current runner passes metadata to custom adapters, so merely keeping outcomes out of `X` is insufficient.

## 7. Model shapes and probability contract

Use one row per race decision, with one horizon per experiment initially. Keep all decisions for the same race together if multi-horizon runs are later added.

```text
Entry feature table: E rows, usually E = 6N, keyed by decision + boat_no
Packed features:    racer_X[N,6,F], race_X[N,C], known_active_mask[N,6]
ModelDataset.X:     [N,6F+C+6], fixed boat_1__* ... boat_6__* order
ModelDataset.y:     winner [N,1], or rank_by_boat [N,6] for a rank adapter
metadata:           [N,*], exactly aligned with X/y on one RangeIndex
identity_columns:   (race_id, decision_id); event group: (race_id,)
```

Never renumber remaining boats after a withdrawal. Masks reflect what was known before prediction, not later F/L incidents. Unknown outcomes stay missing; preserve prediction rows even when they are ineligible for a particular score. Long entry tables remain useful for history and internal rank-model fitting, but do not emit one race's probability vector six times.

The initial full-rank adapter fits, validates and calibrates only complete ordinary rankings, with explicit eligibility/exclusion counts. The current runner rejects any missing selected training target (`training/runner.py:77`); nullable rank targets cannot flow through it unchanged. Retain predictions and ticket settlements for the wider issued population and disclose the resulting training selection. Supporting partial rankings later requires an explicit target mask, compatible eligibility/runner validation and a partial-ranking likelihood; never fill missing ranks with six.

Implement `RaceWinnerAdapter` first: six-class probabilities with a fixed class map 1–6, including folds where a class is absent. Add `RacePlackettLuceAdapter` as a transparent joint-ranking baseline: fit boat-sensitive utilities from the race feature tensor and a declared likelihood, then enumerate ordered outcomes. For distinct boats i,j,k with positive strengths w, the ordinary top-three probability is

```text
P(i,j,k) = w_i/sum(w) × w_j/(sum(w)−w_i) × w_k/(sum(w)−w_i−w_j).
```

This sequential-ranking assumption requires validation; winner probabilities alone do not determine a valid ranking model. A later conditional ranking model can account for interactions beyond this baseline.

`predict(context)` must return DataFrames with exactly `context.X.index`, as required by the shared runner. Standard outputs: `predict_proba` [N,6] using the existing `(target,class)` column contract, `trifecta_proba` [N,120], optionally `permutation_proba` [N,720]. Fix canonical class/selection ordering in `definitions`. Derive exacta/quinella/trio/place/wide probabilities by summing the same joint distribution.

Joint calibration needs an explicit shared extension: the runner currently accepts only `ProbabilityCalibrator`, and `CalibratedAdapter` changes only `predict_proba`, leaving custom outputs unchanged. Introduce a `CalibrationPolicy` contract exposing `partition(dataset, train, fold_metadata)`, `validate_model(...)`, `fit_outputs(outputs, labels, context)` and `wrap(model, fitted_calibrator, calibration_positions)`. Adapt the existing calibrator without changing football behavior. A `RaceJointCalibratedAdapter` calibrates one supported joint distribution, then regenerates every marginal/output from it. For temperature calibration, transform positive supported masses and renormalize over that support; preserve exact zeros for impossible outcomes. The generic clipping of zero to a positive epsilon is unsuitable for known withdrawals. Abstain from top-three markets when fewer than three boats are known available. Persist and reload the wrapper, support/class map and split audit together.

Normal six-boat markets:

| Market | Atomic selections | Probability derivation |
|---|---:|---|
| Win / 単勝 | 6 | First-place marginal |
| Place / 複勝 | 6 | Top-two marginal under the ordinary six-starter rules |
| Exacta / 2連単 | 30 | Ordered first two |
| Quinella / 2連複 | 15 | Sum the two orders of a pair |
| Trifecta / 3連単 | 120 | Ordered first three |
| Trio / 3連複 | 20 | Sum the six orders of a triple |
| Wide / 拡連複 | 15 | Pair contained in the first three |

These counts follow enumeration for six boats; market meanings follow the [official ticket guide](https://www.boatrace.jp/owsp/sp/extra/enjoy/guide/faq/buy_ticket/f_05_05.html). Place/wide selection probabilities do not sum to one; ordinarily they sum to two/three. Reduced fields and exceptional race states require versioned rules.

A normalized 120-outcome forecast describes a distinct ordinary top three. Persist `probability_definition`; do not label this automatically as an unconditional probability of monetary return. Ties, non-establishment, refunds and special payouts need exception-state treatment for a full financial model. Start by reporting ordinary-race forecast scores and all-issued-ticket settlement separately, with exclusion counts. Never remove exceptional races retrospectively from the betting ledger.

## 8. Cross-validation and evaluation

Implement `RaceWalkForwardSplit.folds(dataset, *, cutoffs, available_at) -> list[Fold]` using shared event grouping and block-window utilities. The output remains a standard `SplitPlan`.

**Primary protocol:** globally chronological expanding windows across all venues, grouped by JST day. A concrete initial configuration, subject to corpus length, is at least twelve months of initial development, one-month test windows, one-month steps, and a final three-month untouched holdout. Compare an expanding history against a fixed 24-month history through inner validation if enough data exists. These are initial configurations, not empirically optimal window sizes.

For each outer fold:

1. Define `fit_at` as the earliest test decision. Include training races only when required labels are available by that time. Keep all entries, quote snapshots and decision variants for a race in one event group. No future races from other venues may enter training.
2. Use `ModelSelection.run_nested` with three chronological inner validation windows wholly inside outer training. Select features, model parameters, history windows and any ticket threshold here. Refit the winner afresh for the outer evaluation.
3. Reserve ordered, disjoint fitting → optional early-stopping → calibration populations within development, for example a 30-day calibration tail preceded by a 14-day early-stopping tail when sample counts support this. Implement `partition_race_training(dataset, train_positions, policy) -> {fit, validation, calibration, excluded, audit}` and wire it into shared training selection. `ValidationTail` currently orders batches but does not purge fitting labels at the first validation decision. Require fitting labels available before that decision, validation labels available before calibration prediction begins, and calibration labels available by outer issue time. Keep whole race/day prediction groups. Fit transforms only on fitting rows; never reuse one tail for both early stopping and calibration.
4. Configure calibration explicitly with `time_column="scheduled_close_at"`, `cutoff_column="decision_at"`, `availability_column="result_available_at"` and the declared prediction grouping. Use a boat joint calibrator for ranking outputs, reusing the shared reservation/audit mechanism.
5. Score untouched outer test predictions; keep the model frozen for the stated test block. Record model fit cadence separately from feature update cadence. Never tune on the final holdout.

Declare the decision policy before building features:

| Policy | Permitted historical updates |
|---|---|
| Day card | One issue time before the day's first selected race; freeze the entire day's inputs then. Later same-day results are unavailable to every forecast in that card. |
| Per race | Inputs reconstructed at a fixed lead before the deadline known then. Earlier same-day outcomes may update history only after their recorded availability. |
| Frozen block | Optional stricter diagnostic: feature state as well as model state frozen at block issue time. |

Under the per-race policy, earlier test outcomes can legitimately become historical features for later test races after release; they cannot update the fitted model, feature selection or calibrator unless a separately declared scheduled-refit protocol permits it. Recompute this replay within every evaluation scope.

Add a secondary **new-meeting** evaluation: test meetings that begin after the boundary, remove overlapping meeting IDs from fitting, and apply one global time boundary. This answers generalization to a new meeting; the primary daily/per-race evaluation can legitimately forecast later days of an ongoing meeting. Optional held-out-venue evaluation measures a further, different generalization claim.

Random K-fold and future-to-past CPCV are not the primary deployment estimate. Historical window overlap alone does not justify a blanket embargo: purge unavailable labels and decision/meeting overlap according to the forecast contract. Stateful learned ratings need fold-aware reconstruction; a calendar gap cannot repair future information already embedded in state.

Report race-level log loss/Brier and calibration for winner and joint top-three forecasts, with venue, boat number, meeting stage and horizon breakdowns. Compare uniform, training-only smoothed venue/boat-frequency, and same-cutoff market baselines where quotes exist. Normalize inverse odds only over a complete mutually exclusive market and label this as an indicative market baseline. Report exclusions and quote coverage. Use date blocks for pooled confidence intervals and meeting blocks for meeting analyses; tickets from the same race are not independent observations.

For rank-model selection, implement a score-scoped `RaceMetricReporter` that derives winner/top-three labels from the rank target and emits the shared `metrics` table schema. Supply it through existing `ModelSelection.evidence_reporters` with an explicit minimizing decision rule; the generic multi-target metrics must not interpret each boat's finishing rank as a separate winner class. Tune ticket policies only on inner out-of-sample predictions with frozen, scoped quote/settlement resources, then apply the chosen policy unchanged to outer predictions. For overlapping evaluation folds, declare which one out-of-sample forecast per race/horizon enters a chronological bankroll; repeated CV occurrences are not separate live opportunities.

## 9. Tickets, settlement and bankroll

A trifecta is one atomic selection `(race_id, trifecta, (1,2,3))`. A box or formation generates a set of separately staked elementary tickets. It is not a football parlay. Canonicalize unordered pairs/triples in ascending order; retain order for exacta/trifecta; reject repeated boats.

```python
derive_market_probabilities(joint, market_specs) -> MarketProbabilities
enumerate_race_tickets(race, market, selection_spec) -> TicketCandidates
select_quotes(snapshots, quotes, decisions, *, policy) -> SelectedQuotes
price_race_tickets(probabilities, quotes, *, policy) -> TicketDecisions
settle_race_tickets(tickets, market_settlements, payouts,
                    *, rules_version) -> SettlementResult
```

Selection receives no result/payout data. `TicketDecisions` includes accepted and rejected candidates with reasons. Persist:

```text
ticket_id, slip_id, model_run_id, fold_id, race_id, decision_id,
market, selection_key, boat_1/2/3, stake_yen, probability,
probability_definition, quote_id, quote/source/receipt timestamps,
decision_at, odds_low/high, policy_version, selected, rejection_reason
```

Settlement appends `settlement_kind`, official payout per ¥100, gross return/refund/net profit in yen, source/revision and official availability. Resolve `win`, `loss`, `refund`, `special_payout`, `void`, and `unresolved` from authoritative market data. An ordinary nonwinning selection becomes a loss only when the relevant market's settlement is known complete. Missing payout rows remain unresolved. Handle multiple winners and market-specific invalidity; do not infer all market states from rank alone.

For stake `s` in integer multiples of ¥100 and authoritative payout `D` per ¥100, gross return is `(s / 100) × D`; net is gross minus stake. A refund returns `s`; a ¥70 special payout returns `0.7s`. The source fixture and a [current official example](https://boatrace.jp/owpc/pc/race/raceresult?hd=20261006&jcd=13&rno=6) contain this special payout. It is neither a full refund nor a zero return.

Use normal quotes ≥1.0 when explicitly priced, while allowing every authoritative nonnegative payout amount. F/L refund handling and dead-heat combinations belong in versioned settlement rules backed by official evidence; the wide market has specific tie handling. [Refund definition](https://www.boatrace.jp/owsp/sp/extra/enjoy/guide/jiten/29/y_251.html), [wide definition](https://boatrace.jp/owpc/pc/extra/enjoy/guide/jiten/06/y_037.html).

`p × quoted_odds − 1` is a quote-based return proxy under stated assumptions. Pari-mutuel prices are not locked when observed; final payout can change, including after refunds. A full EV requires the joint expectation over outcome, final payout and exception states. Ordinary-finish conditional probabilities alone cannot establish unconditional EV. [Official odds/update explanation](https://www.boatrace.jp/owpc/pc/extra/about.html).

Start with fixed ¥100 research stakes and explicit race/day exposure limits. Do not apply independent binary Kelly to correlated tickets in the same race. Later portfolio allocation must use a shared outcome/payoff matrix. Reuse `BankrollLedger` for chronological reserves, cash and settlement availability through a JPY adapter. It uses floats internally; validate integer-money boundaries and round trips instead of claiming exact-money internals. Release stakes only when settlement information becomes available.

Report gross return/staked amount, net profit/staked amount, cash/reserve, drawdown, stake concentration, ordinary hits, refunds, special payouts and unresolved exposure separately. Include all selected tickets even when results are exceptional or quotes were later revised. A backtest ticket is a simulated decision, not evidence of a placed bet.

## 10. Reporters and experiment API

Implement the existing reporter protocols and return `StudyResult` with reusable tables and `Artifact` objects:

| Reporter | Required output |
|---|---|
| `RaceDataQualityReporter` | Parse/reconciliation coverage, availability evidence, unknown layouts/statuses, missing feature/quote rates, excluded populations |
| `RaceForecastReporter` | Venue/meeting/race card, six boat slots, racers, cutoff/horizon, forecast distribution, known conditions, source lineage |
| `RaceCalibrationReporter` | Winner/joint scores, reliability and baseline comparisons by venue/boat/horizon, block uncertainty |
| `RaceTicketReporter` | Elementary tickets and slips, probabilities and their meaning, quote age, stake, official settlement, rejection reasons, complete ledger |
| `RaceMeetingReporter` | Meeting chronology and permitted history updates; exposure/performance by day and stage |

Reuse suitable feature-importance, correlation, model-training and experiment-leaderboard reporters through their existing contracts. Add boat presentation templates without home/away labels or independent-leg wording. Bind only selected quote/settlement/audit frames to post-report resources; retain immutable source references instead of copying the entire odds archive into every recovery bundle. Implement the resource rebinding/persistence change in section 1 so payout corrections refresh reports without a model refit, and reopening restores the resources for that analysis revision.

Illustrative proposed API, not currently runnable:

```python
experiment = BoatRaceExperiment(
    "Boat winner baseline", output_dir="experiment/boatrace",
    prepare=lambda: prepare_boatrace(
        data, prediction_policy=RaceDecisionPolicy(mode="per_race", lead="2min"),
        features=BoatFeatureSpec.prematch(), targets=BoatTargetSpec.winner(),
        splitter=RaceWalkForwardSplit(initial_months=12, test_months=1),
    ),
)
result = experiment.run(
    model=Candidate("winner", model_factory=make_winner_adapter),
    pre_analysis=pre_reports, post_analysis=post_reports,
)
```

The same shared `run` call supports nested selection, checkpoints, refits and reopening. First deliver the code API; then add a domain selector and boat-specific stage controls to the existing UI.

## 11. Implementation sequence and acceptance

| Step | Concrete deliverable | Acceptance gate |
|---|---|---|
| 1. Contracts and shared seams | Domain schema, IDs/clocks, engine extraction, neutral Parquet I/O, backward-compatible facades | Existing football paths, saved-run loading and relevant regression suites pass; cache changes documented |
| 2. Ingestion | Versioned FAN/B/K parsers, odds importer, reconciliation, manifests and loader | Supplied fixture counts/byte maps; representative matched corpus dates; round-trip/hash checks; source-level quarantine |
| 3. Causal dataset | Decisions, as-of snapshots, racer/equipment histories, feature/label builders, six-slot assembly | No source after cutoff; no current-result predictors; whole-race alignment; known withdrawals and unavailable outcomes preserved |
| 4. Winner workflow | Baselines and winner adapter through the shared runner, nested temporal validation and basic reports | Fixed class order, row identity, fold-local preprocessing/calibration, prediction/reload equivalence |
| 5. Rank and tickets | Joint ranking baseline, market marginals, win/trifecta quotes first, ticket and settlement reports | Probability identities, no marginal multiplication, actual official payouts, exception settlement and cash conservation |
| 6. Product integration | Recipe/UI domain dispatch, remaining markets, optional live observations/odds features | Separate domain catalogs; saved recipes/runs refresh correctly; declared update policies replay consistently |

Required edge fixtures: CP932 boundaries/truncation, old/new fan layouts/scaling, zero-observation statistics, preserved B positional spaces, K incident codes, empty versus missing payouts, ¥100/¥70 returns, refunds, ties, partial field, canceled/invalid markets, multiple payouts, duplicate/conflicting revisions, repeated opening captures, quoted-zero, asynchronous market captures, revised deadlines, unknown publication times and equipment turnover.

Required temporal tests: every source joined as of the decision; every training label available at fit; every calibration label available at issue; no race split across folds or horizons; no cross-venue future leakage; per-race versus day-card replay; meeting-overlap policy; shifting future results cannot change earlier features or selections. Test outcome-free ticket selection independently from settlement.

Before comparing model quality, profile the actual corpus by year, venue, layout, matched coverage and available timestamp evidence. The user's near-complete matching makes this a coverage characterization task. Remaining uncertainties are historical layout variants, publication timing, meeting/equipment identity evidence and the timestamp/provenance fields exposed by the existing collector. None requires imposing a football-shaped schema.
