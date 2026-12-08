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
python "<bundle>/verify_native_parity.py" --native-contrasts native-contrasts.parquet --native-predictions native-probabilities.parquet
```

The first command exports raw contrasts before imputation, native probabilities and a comparison for each of the 80 development folds. The independent bundle checker compares both contrasts at float32, including missingness, and checks the 19 archived sets of forecast vectors exactly. M423 has four archived fold log losses, with a tolerance of `1e-12`. Its original per-fixture probabilities are unavailable.

### Windows verification

Both contrasts matched on 27,996 development keys, including missingness. All 106 distinct model inputs matched their references at float32 across the 20 recipes. In the Windows XGBoost 3.1.2 replay, 344,978 of 351,006 archived H/D/A vectors matched exactly. The largest absolute probability difference was 1.1920928955078125e-7. M423's pooled log loss was 1.0087201370199799 versus 1.0087201369564915 archived. All four M423 fold losses exceeded the specified tolerance.

For all 80 folds, native and archived inputs produced identical post-imputation float32 training and test matrices. Direct calls to XGBoost using the archived inputs, fold winners and an independent reconstruction of the fold membership reproduced the native predictions exactly. An M399 run through the installed wheel matched 18,390 of 18,474 archived vectors. The exact forecast acceptance check remains open. The v3 bundle includes neither a fitted original booster nor a binary fingerprint of the originating XGBoost build. A booster and raw margins for M399's 2022/23 fold from the reference environment would distinguish differences introduced during fitting from differences introduced during prediction.

See the [per-recipe and per-fold Windows receipt](windows-development-folds.csv).
