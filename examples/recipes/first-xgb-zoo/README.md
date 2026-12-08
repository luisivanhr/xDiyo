# First XGB Zoo · Euro13 development recipes

Open the experiment builder with `xdiyo-ui --workspace <workspace>`. Choose **Import recipe** and select one of the twenty JSON files here. After saving, use **Open recipe** to reopen it from the workspace. Under Data, set the SofaScore data root to the native library. Features lists the inputs in fitting order and distinguishes training-median columns from those passed to XGBoost with missing values. Model shows the four saved winners. Use **Prepare** to inspect the inputs or **Run** to evaluate the four development folds. Install this checkout with `python -m pip install ".[euro13,training,reporting]"` in a dedicated environment.

The default run uses XGBoost 3.1.2 with one fresh booster and median fit per fold. **Retune on the preceding season** explicitly enables the eight configurations and six boosting checkpoints in the supplied recipe. All three outcome columns use home/draw/away order. The sealed holdout is outside the recipe calendar.

## Data and provenance

The package pins the 78 development publications at native source revision `0cb13cac57255f5e2f8e0eeb692e2b6f22344381`. If a reviewed file has since changed, the loader can read the exact older blob from a local checkout containing that revision. A standalone data root must supply the pinned native bytes. The six-season clock fixes the identity, eligibility, decision and release information. Match observations, geometry, rolling inputs and contrasts are constructed from the native tables.

The shared opening asset contains the original five native checkpoint members, the warm-up schedule, the post-frontier results and the movement table. The model's processed frontier is 2020-08-01 00:00 UTC and its activation is 10:30 UTC. Late releases from 2019/20 enter once. Earlier shared-season fixtures provide schedule and roster context with null scores and null release. The posterior updates use the supplied calibration without parameter fitting. Archived feature matrices and probability vectors are used only for verification.

## Reproduction status

The 382 opening team/competition posteriors and 13 league posteriors matched exactly. All 11 archived core columns matched at float32 on 27,990 development queries. The largest local float64 difference was 2.67e-15. The native implementation reproduces the archived fold populations. Its XGBoost forecasts differ from the originals. The original per-team contrast table, `fixture-v3.parquet`, is unavailable, so the two reconstructed contrasts cannot yet be checked directly. The expanded Bayesian bank is also unavailable for per-column checks. M423 has four archived test losses and no original per-fixture probability vector in the handoff.

Run the development comparison with:

```shell
python examples/verify_first_xgb_zoo.py "<extracted Euro13 development reference>" "<SofaScore data root>" "<output CSV>" --feature-receipt "<feature checks CSV>"
```

The command constructs the features from the native library and writes all 80 fold comparisons. Its exit status is nonzero when a forecast or reference loss differs. The default run and this comparison leave the holdout sealed.
