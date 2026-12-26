# Team form in Recipe Builder

The **Result delay minutes** option in historical timing sets
`feature_options.result_delay_minutes` for the shared feature history. With any team-form
operation present, including a regulation observation inside a rolling mean, the default
is 120 minutes from kickoff. Later explicit availability still applies. Recipes without
team-form operations retain their existing behavior when the option is disabled.
This option affects feature histories. Standalone models retain their own label splits.

Open **Features & ratings → Team form** in an ordinary native match recipe. Choose an operation and select **Add team feature**. Edit its source, window or output in **Named features**. Add it twice to compare settings. Each insertion gets a distinct name. Changing models keeps the feature definitions.

[team-form.json](team-form.json) is an editable example for the Premier League, 2022/23 through 2024/25. It uses a home/draw/away target and a scikit-learn classifier. Use **Prepare** to inspect the inputs without fitting. No saved neural weights, prepared tensors or backfill are required.

| Operation | What it adds |
| --- | --- |
| Regulation Goals | Scored or conceded goals with shootout kicks removed. |
| Regulation Exposure | Nominal minutes leading or a player down, reconstructed from verified incidents. |
| Score Points | Ordinary 3/1/0 points from the regulation result. |
| Appearance Window | Mean or number observed in the last N eligible match slots. Missing observations occupy slots. |
| Game State Summary | Goals, attempts, time leading, time a player down or a support flag. Both teams must meet the minimum history for the numeric outputs. |
| Seasonal Count Contrast | One signed home-minus-away column for a paired count. Choose for or against. The prior fades over completed rounds or weeks. |
| Projected Table | Progress, points, goal margin, projected rank or a win-versus-loss change in table prospects. Set matches per pair for a balanced league of at least seven clubs. The cutoffs are proxies. |
| Daily Bayesian Means | Team attack or defensive vulnerability before the UTC day. The shared Bayesian parameters are editable. |
| Team Spells | Appearances, rest days or season boundaries in the current uninterrupted spell. |
| Decayed Team History | A level shrunk toward zero or its effective support. Add several half-lives as separate features. |
| Opponent Walk | Indirect strength from earlier opponents, using a selected statistic. A missing pair contributes zero difference. |
| Lagged CUSUM | A switching flag from cumulative signed evidence, by team or league. The shortcut uses goal difference. |

### Reading the inputs

- The first three operations are observations. The shortcut wraps each in a five-match rolling mean. Change the window or use them under a lag or another historical operator. Raw current results are rejected as predictors.
- Choose a single period, perspective and numeric output as a source. For a seasonal contrast choose nonnegative integer counts. League CUSUM uses one home observation per match. Each closed UTC day or Monday-to-Monday week contributes the sum of (observation − center) / scale. Later releases wait until available. The threshold controls both switching directions. These are configurable signals, with no fitted error model.
- Ordinary appearance and game-state windows follow the recipe cutoff. Seasonal, table, Bayesian and graph features use earlier UTC days and honor earlier cutoffs. Team memory resets on movement. A retained team's accumulated weight halves at season rollover.
- Builder requests the required tables automatically. Minutes and game state need native incident coverage and unique fixture IDs. Game state uses original full-match shot and red-card observations. Unverified timelines stay missing. Movement-aware operations need the league rosters. Spells and opponent history assume at most one game per team per UTC day.
- **Data → Statistics backfill** optionally fills missing statistic cells from a pinned native release. Supply its manifest path, SHA-256 and selected keys. An observed zero stays zero.
- These controls are for recipes that use named features from native publications. Frozen named selections have their own capability checks. Models that own their entire input pipeline, including the 19 retained NN recipes, keep their dedicated preparation controls.
