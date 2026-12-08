# First XGB Zoo · Euro13 development recipes

Open the experiment builder with `xdiyo-ui --workspace <workspace>`. Choose **Import recipe** and select one of the twenty JSON files here. After saving, use **Open recipe** to reopen it from the workspace. Under Data, set the SofaScore data root to the native library. Features lists the inputs in fitting order and distinguishes training-median columns from those passed to XGBoost with missing values. Model shows the four saved winners. Use **Prepare** to inspect the inputs or **Run** to evaluate the four development folds. Install this checkout with `python -m pip install ".[euro13,training,reporting]"` in a dedicated environment.

The default run uses XGBoost 3.1.2 with one fresh booster and median fit per fold. **Retune on the preceding season** explicitly enables the eight configurations and six boosting checkpoints in the supplied recipe. All three outcome columns use home/draw/away order. The sealed holdout is outside the recipe calendar.

## Data and provenance

The package pins the 78 development publications at native source revision `0cb13cac57255f5e2f8e0eeb692e2b6f22344381`. If a reviewed file has since changed, the loader can read the exact older blob from a local checkout containing that revision. A standalone data root must supply the pinned native bytes. The six-season clock fixes the identity, eligibility, decision and release information. Match observations, geometry, rolling inputs and contrasts are constructed from the native tables.

The shared opening asset contains the original five native checkpoint members, the warm-up schedule, the post-frontier results and the movement table. The model's processed frontier is 2020-08-01 00:00 UTC and its activation is 10:30 UTC. Late releases from 2019/20 enter once. Earlier shared-season fixtures provide schedule and roster context with null scores and null release. The posterior updates use the supplied calibration without parameter fitting. Archived feature matrices and probability vectors are used only for verification.

## Contrast histories

The two contrasts use full-match observations with a `sofascore|` source key. For CPI, the opponent's blocked scoring attempts count as the focal team's defensive blocks. A finished fixture enters the raw-stat history once its known release is at or before the query and its archived kickoff is strictly earlier. Eligible fixtures are ordered by archived kickoff and event ID, including late completions.

The team reference uses its last 20 matches in the competition, taking match slots before skipping missing values. At season entry, the legacy EMA starts from the preceding season's available team mean or, if absent, the previous destination-league mean. With neither prior, the ordinary rolling mean applies. The EMA uses `alpha=2/21` and its weight fades from one to zero over 20 completed league rounds. The league reference takes both sides of the last 20 eligible league fixtures at the query and uses sample standard deviation. Each index requires every component.

## Reproducing the development checks

With the v3 bundle extracted, run the following from the repository root. Replace `<bundle>` and `<native data root>` with local paths.

```shell
python examples/verify_first_xgb_zoo.py "<bundle>/development-reference" "<native data root>" folds.csv --feature-receipt features.csv --native-contrasts native-contrasts.parquet --native-predictions native-probabilities.parquet
```

The checker requires exact fixture/query identities, pinned recipe column order, float32 feature values and missingness, including when the optional output files are omitted. The four folds for 19 recipes have 351,006 archived H/D/A vectors. Every finite probability must agree within absolute tolerance `2e-7`. M423 uses absolute tolerance `1e-8` for each archived fold log loss. Both comparisons use zero relative tolerance. The CSV retains exact vector counts, maximum differences and decision flips by recipe and fold.

### Windows verification

Both contrasts matched on 27,996 development keys and all 106 distinct inputs matched at float32. All 351,006 archived vectors passed, including 344,978 exact matches. The largest absolute probability difference was 1.1920928955078125e-7. All four M423 fold losses passed. Its pooled log loss was 1.0087201370199799 versus 1.0087201369564915 archived. M423 has no archived per-fixture probabilities for checking picks or tickets.

All 351,006 top-class picks agreed. The ticket check uses the published Footiqo opening FT 1X2 triplets at snapshot `29a84259c0b8a53578d8b6bc` and crosswalk `2d830f97d6799add94b50663` under the sibling `odds/` directory. The original 18,437-fixture cohort uses ordered-team/calendar-date matches. Two additional fixtures have reviewed schedule exceptions and 35 lack complete usable prices. The original cohort reproduced the archived counts of home, draw and away tickets and flat PnL for all 138 published control cases. [Archived replay evidence](https://drive.google.com/file/d/1qNFX4wxhB5Uz1wPNVGKTu8eWTDScyALD/view)

For each priced fixture, choose the more probable of home and away (home wins ties) and require strict positive EV at the same opening price in both runs. Check no veto, then each draw veto from 20% through 30% inclusive. At each threshold check dropping the ticket and replacing it with a draw when the draw probability is at least 30% and its EV is positive. All 23 rules agreed on every priced recipe-fixture, including the two additional fixtures. This comparison covers ticket selection. Historical publication times and bookmaker identities are unavailable for the workbook prices.

See the [per-recipe and per-fold Windows receipt](windows-development-folds.csv).
