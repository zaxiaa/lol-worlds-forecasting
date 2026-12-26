# Does Fearless champion-pool depth predict late-series results?

Snapshot: `2026-10-29`. Available sampled games run from 2025-01-12 09:24:17 through 2026-10-28 23:50:17.
Reproduce offline from the repository root:

```powershell
.venv/Scripts/python -m lolworlds.cli pool-depth --bootstrap 2000 --seed 20261029
.venv/Scripts/python -m pytest -q tests
```

## Finding

This analysis does not establish that remaining comfort share improves late-game prediction beyond ratings. In 741 held-out games 3-5, the additive share model's log-loss gain is -0.0009 [-0.0073, +0.0029], and its interaction model's gain is -0.0033 [-0.0192, +0.0052]. The available-champion-count model's additive gain is +0.0036 [-0.0018, +0.0092]. Positive gain means improvement; intervals include uncertainty from resampling and refitting training series as well as resampling test series. These are predictive associations, not causal effects of Fearless restrictions.

The pooled association is positive: the share coefficient is +0.2498 [+0.1161, +0.3940] per 10-percentage-point difference, and the count coefficient is +0.0667 [+0.0241, +0.1082] per champion per player. However, the change in effect per later game is uncertain: +0.0357 [-0.1270, +0.1966] for share and +0.0198 [-0.0320, +0.0745] for count. Thus the pooled coefficients do not establish that the depth advantage grows later in a series. The count placebo already has a large win-rate gradient before any locks: 33.1% in the lowest bin versus 72.6% in the highest (rating expectations 37.6% and 66.2%). That pattern is consistent with general experience or residual team-strength differences, so a count-depth association cannot by itself be attributed to Fearless restrictions.

## Method and leakage controls

- **Population:** `MAJORS = CBLOL, EWC, FST, LCK, LCP, LCS, LEC, LPL, MSI, WLDs`; 2025-01-01 onward, through 2026 in the selected snapshot. Primary models use games 2-5 of observed multi-game series. Game 1 of those same series is a separate placebo set. Single-game series are excluded from the placebo for comparability. Existing league aliases are applied by `load_drafts`; series use `build_drafts`' same-team-pair, at-most-eight-hour-gap definition.
- **History:** `load_drafts(snap)` supplies all leagues from 2024, so 2024 provides a one-year warm-up. A new `FeatureStore` is replayed in time order. Depth is read before the current game's update; all equal-time games are read before any equal-time update. The current game's picks, bans, played champion-role assignments, and outcome never enter its depth. Only the starting roster and its `series_used` are read. Prior games in the same series do enter history. Series with ambiguous equal-time ordering cannot contribute an ambiguous later game. All loaded games, including games outside the analysis sample, update history after measurement.
- **Primary depth (share):** for each player, sum their decayed champion counts over champions outside `series_used`, divided by their decayed `player_games`. Both counters have the existing 120-day half-life. Average over the five starting players, then subtract the second-pick team's value from the first-pick team's value. Coefficients use **0.10 (10 percentage points)** of team-share difference as one unit.
- **Secondary depth (count):** number of available champions with decayed player count **>=2**, averaged over the five players; take the same first-minus-second difference. One coefficient unit is **one champion per player**. The two depth definitions are fitted separately, not selected by test performance. A missing role, duplicate player in a lineup, or player with zero prior history makes a row unusable for both metrics; zero history is not imputed as shallow depth.
- **Ratings:** `elo_by_game(snap)` replays `RegionElo` with the cached backtest parameters. Its pre-game blue logit is multiplied by -1 when the first-pick team is red. The existing backtest code tunes those rating parameters on 2022-2024 international games; this analysis does not tune or calibrate them on 2026. The supplied rating implementation uses a team's full-year modal home league as a season-membership lookup; the no-future-information claim for that metadata assumes membership was known at season start, as in the existing model.
- **Models:** unpenalized logistic regression with an intercept. `rating`: rating logit + first_blue. `share`/`count`: add depth difference D. `+interaction`: additionally include `(game_in_series - 2)` and `D * (game_in_series - 2)`. Centering at game 2 makes the depth coefficient the game-2 slope; the interaction is the change in that slope per later game. Including the game-number main effect respects interaction hierarchy. A `rating+stage` control isolates that main effect when judging interaction gains.
- **Inference:** pooled 2025-2026 coefficients describe association. Their percentile 95% CIs use 2,000 bootstrap draws of complete series, not individual games. Each drawn series keeps all its sampled games and original game weights. The bootstrap treats the already constructed histories and ratings as fixed. Games remain equally weighted, so longer series contribute more games. Seed: 20261029. Failed pooled/holdout replicates: 0/0; failures above 5% abort the run. Failure messages: none.
- **Prediction:** freeze regression coefficients fitted on all eligible 2025 games and score 2026. FeatureStore histories and Elo continue to update after earlier 2026 games, as a live forecast would; regression coefficients and feature definitions do not update. Gain is baseline log loss minus augmented-model log loss, in natural-log units per game. Holdout CIs independently resample complete 2025 training series and 2026 test series, **refitting on each training draw**. They include training uncertainty as well as paired test uncertainty. No outcome-based feature or model selection is performed.

**Side identification:** 2025 has 0 first-pick-on-red training games. The constant first_blue column is collinear with the intercept and is omitted in the 2025-only fits (its coefficient is fixed to zero, not estimated to be zero). The rating logit itself retains its existing side adjustment. Predicting red-first games in 2026 therefore assumes the fitted intercept transfers across sides; the additional blue effect cannot be learned from 2025. The pooled 2025-2026 coefficient fits can identify that effect. The holdout tables separate blue-first and red-first games.

## Sample and data audit

The primary sample has **3,438 games in 1,957 series**: 1,699 training games in 959 series, and 1,739 test games in 998 series. There are 1,927 eligible multi-game-series placebo games. Across multi-game series, 39 rows are excluded for missing/zero history, missing ratings, ambiguous order, or game number outside 1-5. The raw eligible-league era table contains 5,722 games, including 318 single-game-series rows.

|   year |   game_in_series |   games |   series |   first_pick_wins |   first_pick_blue |
|-------:|-----------------:|--------:|---------:|------------------:|------------------:|
|   2025 |                1 |     942 |      942 |               534 |               942 |
|   2025 |                2 |     958 |      958 |               441 |               958 |
|   2025 |                3 |     528 |      528 |               283 |               528 |
|   2025 |                4 |     153 |      153 |                86 |               153 |
|   2025 |                5 |      60 |       60 |                37 |                60 |
|   2026 |                1 |     985 |      985 |               484 |               378 |
|   2026 |                2 |     998 |      998 |               502 |               408 |
|   2026 |                3 |     537 |      537 |               266 |               212 |
|   2026 |                4 |     142 |      142 |                69 |                54 |
|   2026 |                5 |      62 |       62 |                28 |                27 |

Exclusion audit across the observed multi-game series (including game 1):

| reason (can overlap)                          |   games |
|:----------------------------------------------|--------:|
| Missing/zero player history or invalid lineup |      39 |
| Missing/nonfinite rating                      |       0 |
| Ambiguous series timestamp                    |       0 |
| Game number outside 1-5                       |       0 |

Minimum decayed history across the ten starting players (counts are not calendar games):

|    year |   games |   min_player_history_p10 |   min_player_history_median |   all_players_at_least_10 |
|--------:|--------:|-------------------------:|----------------------------:|--------------------------:|
| 2025.00 | 1699.00 |                     8.63 |                       25.93 |                   1490.00 |
| 2026.00 | 1739.00 |                    11.11 |                       31.85 |                   1588.00 |

Observed repeat-pick audit on the primary sample:

|   year | league   |   games |   series |   repeated_locked_pick |   prior_violation |
|-------:|:---------|--------:|---------:|-----------------------:|------------------:|
|   2025 | CBLOL    |     108 |       56 |                      0 |                 0 |
|   2025 | EWC      |      15 |        8 |                      0 |                 0 |
|   2025 | FST      |      22 |       13 |                      0 |                 0 |
|   2025 | LCK      |     346 |      209 |                      0 |                 0 |
|   2025 | LCP      |     340 |      213 |                      0 |                 0 |
|   2025 | LCS      |     103 |       56 |                      0 |                 0 |
|   2025 | LEC      |     163 |       97 |                      0 |                 0 |
|   2025 | LPL      |     489 |      264 |                      0 |                 0 |
|   2025 | MSI      |      61 |       19 |                      0 |                 0 |
|   2025 | WLDs     |      52 |       24 |                      0 |                 0 |
|   2026 | CBLOL    |     158 |       89 |                      0 |                 0 |
|   2026 | EWC      |     129 |       91 |                      0 |                 0 |
|   2026 | FST      |      32 |       13 |                      0 |                 0 |
|   2026 | LCK      |     314 |      187 |                      0 |                 0 |
|   2026 | LCP      |     232 |      123 |                      0 |                 0 |
|   2026 | LCS      |     165 |       94 |                      0 |                 0 |
|   2026 | LEC      |     197 |      120 |                      0 |                 0 |
|   2026 | LPL      |     428 |      246 |                      0 |                 0 |
|   2026 | MSI      |      51 |       20 |                      0 |                 0 |
|   2026 | WLDs     |      33 |       15 |                      0 |                 0 |

0 games pick a champion already in `series_used`. These are retained in the specified era sample: excluding a game based on its own picks, or earlier games based on later compliance, would use future draft information for sample selection. The sensitivity row "No known prior rule violation" uses only violations observed before the current game. The snapshot does not provide a validated per-series Fearless-rule flag, so this is an era-based analysis with a strong observed compliance check, not independently verified tournament-rule classification.

No repeat-pick exceptions.

## Coefficients and series-bootstrap confidence intervals

These are log-odds coefficients fitted on the pooled games 2-5 sample; they are not the coefficients used to score the holdout. CIs are pointwise, without multiple-testing correction.

Primary share definition:

| model             | term                      | coefficient [95% CI]       |
|:------------------|:--------------------------|:---------------------------|
| rating            | intercept                 | +0.0740 [-0.0624, +0.2077] |
| rating            | rating_logit              | +1.3824 [+1.2056, +1.5665] |
| rating            | first_blue                | -0.1333 [-0.2956, +0.0296] |
| share             | intercept                 | +0.0646 [-0.0707, +0.1990] |
| share             | rating_logit              | +1.3313 [+1.1543, +1.5179] |
| share             | first_blue                | -0.1126 [-0.2747, +0.0491] |
| share             | share_diff                | +0.2498 [+0.1161, +0.3940] |
| share+interaction | intercept                 | +0.0417 [-0.1039, +0.1856] |
| share+interaction | rating_logit              | +1.3277 [+1.1507, +1.5164] |
| share+interaction | first_blue                | -0.1117 [-0.2732, +0.0523] |
| share+interaction | share_diff                | +0.2263 [+0.0680, +0.4100] |
| share+interaction | game_minus_2              | +0.0366 [-0.0549, +0.1262] |
| share+interaction | share_diff_x_game_minus_2 | +0.0357 [-0.1270, +0.1966] |

Count definition and game-stage control:

| model             | term                      | coefficient [95% CI]       |
|:------------------|:--------------------------|:---------------------------|
| rating+stage      | intercept                 | +0.0495 [-0.0988, +0.1952] |
| rating+stage      | rating_logit              | +1.3783 [+1.2025, +1.5626] |
| rating+stage      | first_blue                | -0.1319 [-0.2943, +0.0316] |
| rating+stage      | game_minus_2              | +0.0393 [-0.0516, +0.1277] |
| count             | intercept                 | +0.0466 [-0.0900, +0.1825] |
| count             | rating_logit              | +1.2190 [+1.0207, +1.4316] |
| count             | first_blue                | -0.0813 [-0.2495, +0.0863] |
| count             | count_diff                | +0.0667 [+0.0241, +0.1082] |
| count+interaction | intercept                 | +0.0239 [-0.1263, +0.1674] |
| count+interaction | rating_logit              | +1.2191 [+1.0195, +1.4352] |
| count+interaction | first_blue                | -0.0820 [-0.2470, +0.0857] |
| count+interaction | count_diff                | +0.0575 [+0.0106, +0.1061] |
| count+interaction | game_minus_2              | +0.0367 [-0.0564, +0.1267] |
| count+interaction | count_diff_x_game_minus_2 | +0.0198 [-0.0320, +0.0745] |

Implied depth slope by game in each interaction model (combined coefficients within each bootstrap draw):

| metric   |   game | depth slope [95% CI]       |
|:---------|-------:|:---------------------------|
| share    |      2 | +0.2263 [+0.0680, +0.4100] |
| share    |      3 | +0.2620 [+0.1151, +0.4167] |
| share    |      4 | +0.2978 [+0.0368, +0.5654] |
| share    |      5 | +0.3335 [-0.0690, +0.7535] |
| count    |      2 | +0.0575 [+0.0106, +0.1061] |
| count    |      3 | +0.0773 [+0.0251, +0.1297] |
| count    |      4 | +0.0971 [+0.0058, +0.1926] |
| count    |      5 | +0.1170 [-0.0251, +0.2650] |

## Out-of-sample prediction: train 2025, test 2026

Positive gain means lower log loss than `rating`. The comparison uses exactly the same games for every model.

| group     | model             |   games |   series |   log_loss | gain vs rating [95% CI]    |
|:----------|:------------------|--------:|---------:|-----------:|:---------------------------|
| Games 2-5 | rating            |    1739 |      998 |     0.6417 | +0.0000 [+0.0000, +0.0000] |
| Games 2-5 | rating+stage      |    1739 |      998 |     0.6427 | -0.0010 [-0.0058, +0.0008] |
| Games 2-5 | share             |    1739 |      998 |     0.6391 | +0.0026 [-0.0007, +0.0056] |
| Games 2-5 | share+interaction |    1739 |      998 |     0.6427 | -0.0010 [-0.0097, +0.0036] |
| Games 2-5 | count             |    1739 |      998 |     0.6388 | +0.0029 [-0.0014, +0.0064] |
| Games 2-5 | count+interaction |    1739 |      998 |     0.6408 | +0.0009 [-0.0075, +0.0053] |
| Game 2    | rating            |     998 |      998 |     0.6316 | +0.0000 [+0.0000, +0.0000] |
| Game 2    | rating+stage      |     998 |      998 |     0.6337 | -0.0021 [-0.0073, +0.0004] |
| Game 2    | share             |     998 |      998 |     0.6264 | +0.0052 [+0.0009, +0.0100] |
| Game 2    | share+interaction |     998 |      998 |     0.6309 | +0.0007 [-0.0079, +0.0069] |
| Game 2    | count             |     998 |      998 |     0.6292 | +0.0023 [-0.0026, +0.0067] |
| Game 2    | count+interaction |     998 |      998 |     0.6315 | +0.0001 [-0.0084, +0.0049] |
| Games 3-5 | rating            |     741 |      537 |     0.6553 | +0.0000 [+0.0000, +0.0000] |
| Games 3-5 | rating+stage      |     741 |      537 |     0.6549 | +0.0004 [-0.0069, +0.0050] |
| Games 3-5 | share             |     741 |      537 |     0.6563 | -0.0009 [-0.0073, +0.0029] |
| Games 3-5 | share+interaction |     741 |      537 |     0.6586 | -0.0033 [-0.0192, +0.0052] |
| Games 3-5 | count             |     741 |      537 |     0.6518 | +0.0036 [-0.0018, +0.0092] |
| Games 3-5 | count+interaction |     741 |      537 |     0.6532 | +0.0021 [-0.0130, +0.0103] |

Interaction models versus the control that also includes game stage, restricted to test games 3-5:

| model             | late-game gain vs rating+stage [95% CI]   |
|:------------------|:------------------------------------------|
| share+interaction | -0.0037 [-0.0173, +0.0030]                |
| count+interaction | +0.0017 [-0.0103, +0.0084]                |

Side overlap and history/compliance sensitivities, using the same frozen 2025 fits (subsets of 2026 games, not independently refitted models):

| group                                | model             |   games |   series |   log_loss | gain vs rating [95% CI]    |
|:-------------------------------------|:------------------|--------:|---------:|-----------:|:---------------------------|
| First pick blue                      | rating            |     701 |      524 |     0.6414 | +0.0000 [+0.0000, +0.0000] |
| First pick blue                      | rating+stage      |     701 |      524 |     0.6435 | -0.0021 [-0.0092, +0.0007] |
| First pick blue                      | share             |     701 |      524 |     0.6362 | +0.0053 [+0.0001, +0.0111] |
| First pick blue                      | share+interaction |     701 |      524 |     0.6411 | +0.0003 [-0.0114, +0.0079] |
| First pick blue                      | count             |     701 |      524 |     0.6382 | +0.0032 [-0.0017, +0.0087] |
| First pick blue                      | count+interaction |     701 |      524 |     0.6414 | -0.0000 [-0.0113, +0.0075] |
| First pick red                       | rating            |    1038 |      694 |     0.6419 | +0.0000 [+0.0000, +0.0000] |
| First pick red                       | rating+stage      |    1038 |      694 |     0.6422 | -0.0003 [-0.0052, +0.0021] |
| First pick red                       | share             |    1038 |      694 |     0.6411 | +0.0007 [-0.0035, +0.0040] |
| First pick red                       | share+interaction |    1038 |      694 |     0.6438 | -0.0019 [-0.0113, +0.0036] |
| First pick red                       | count             |    1038 |      694 |     0.6392 | +0.0026 [-0.0025, +0.0070] |
| First pick red                       | count+interaction |    1038 |      694 |     0.6403 | +0.0016 [-0.0078, +0.0067] |
| Games 3-5, first pick blue           | rating            |     293 |      244 |     0.6491 | +0.0000 [+0.0000, +0.0000] |
| Games 3-5, first pick blue           | rating+stage      |     293 |      244 |     0.6509 | -0.0018 [-0.0137, +0.0046] |
| Games 3-5, first pick blue           | share             |     293 |      244 |     0.6477 | +0.0015 [-0.0062, +0.0086] |
| Games 3-5, first pick blue           | share+interaction |     293 |      244 |     0.6508 | -0.0017 [-0.0245, +0.0128] |
| Games 3-5, first pick blue           | count             |     293 |      244 |     0.6465 | +0.0027 [-0.0034, +0.0104] |
| Games 3-5, first pick blue           | count+interaction |     293 |      244 |     0.6496 | -0.0005 [-0.0215, +0.0133] |
| Games 3-5, first pick red            | rating            |     448 |      361 |     0.6594 | +0.0000 [+0.0000, +0.0000] |
| Games 3-5, first pick red            | rating+stage      |     448 |      361 |     0.6575 | +0.0019 [-0.0060, +0.0085] |
| Games 3-5, first pick red            | share             |     448 |      361 |     0.6619 | -0.0025 [-0.0112, +0.0025] |
| Games 3-5, first pick red            | share+interaction |     448 |      361 |     0.6638 | -0.0044 [-0.0227, +0.0072] |
| Games 3-5, first pick red            | count             |     448 |      361 |     0.6552 | +0.0042 [-0.0025, +0.0115] |
| Games 3-5, first pick red            | count+interaction |     448 |      361 |     0.6556 | +0.0037 [-0.0144, +0.0149] |
| All players >=10 prior decayed games | rating            |    1588 |      903 |     0.6399 | +0.0000 [+0.0000, +0.0000] |
| All players >=10 prior decayed games | rating+stage      |    1588 |      903 |     0.6413 | -0.0014 [-0.0065, +0.0005] |
| All players >=10 prior decayed games | share             |    1588 |      903 |     0.6386 | +0.0012 [-0.0019, +0.0038] |
| All players >=10 prior decayed games | share+interaction |    1588 |      903 |     0.6419 | -0.0020 [-0.0107, +0.0025] |
| All players >=10 prior decayed games | count             |    1588 |      903 |     0.6376 | +0.0023 [-0.0020, +0.0056] |
| All players >=10 prior decayed games | count+interaction |    1588 |      903 |     0.6399 | +0.0000 [-0.0090, +0.0044] |
| No known prior rule violation        | rating            |    1739 |      998 |     0.6417 | +0.0000 [+0.0000, +0.0000] |
| No known prior rule violation        | rating+stage      |    1739 |      998 |     0.6427 | -0.0010 [-0.0058, +0.0008] |
| No known prior rule violation        | share             |    1739 |      998 |     0.6391 | +0.0026 [-0.0007, +0.0056] |
| No known prior rule violation        | share+interaction |    1739 |      998 |     0.6427 | -0.0010 [-0.0097, +0.0036] |
| No known prior rule violation        | count             |    1739 |      998 |     0.6388 | +0.0029 [-0.0014, +0.0064] |
| No known prior rule violation        | count+interaction |    1739 |      998 |     0.6408 | +0.0009 [-0.0075, +0.0053] |

## Win rate by depth-difference quintile

Bins are defined separately within each metric and game group on the pooled 2025-2026 descriptive sample. They are not prediction features and their cutoffs never inform a held-out model. Q1 is the smallest first-minus-second depth difference. Count differences are rounded to ten decimal places to remove arithmetic noise from their exact 0.2-champion grid. Ties remain together, so bin sizes can differ and duplicate boundaries can reduce the number of bins. Share difference is **exactly zero in game 1** for players with history: every champion remains available. A five-quintile share placebo would be artificial, so that placebo is one tied bin. Count depth does vary before any locks and has a conventional game-1 placebo. Ranges are unscaled share fractions or champions per player.

`rating_expected` is the pooled rating-only fitted first-pick win probability and `residual` is observed minus expected (percentage points). These descriptive adjustments are in-sample; use the holdout table for predictive evidence. Raw quintile win rates alone do not test incremental predictive power, and game-1 expected probabilities extrapolate a baseline fitted on games 2-5.

| metric   | group          | bin        |     min |     max |   games |   series |   wins | win_rate   | rating_expected   | residual   |
|:---------|:---------------|:-----------|--------:|--------:|--------:|---------:|-------:|:-----------|:------------------|:-----------|
| share    | Game 2         | Q1         | -0.4735 | -0.0359 |     392 |      392 |    154 | 39.3%      | 44.3%             | -5.0%      |
| share    | Game 2         | Q2         | -0.0359 | -0.0127 |     391 |      391 |    165 | 42.2%      | 46.4%             | -4.2%      |
| share    | Game 2         | Q3         | -0.0126 |  0.0077 |     391 |      391 |    215 | 55.0%      | 49.5%             | 5.5%       |
| share    | Game 2         | Q4         |  0.0079 |  0.0301 |     391 |      391 |    197 | 50.4%      | 50.2%             | 0.2%       |
| share    | Game 2         | Q5         |  0.0301 |  0.4817 |     391 |      391 |    212 | 54.2%      | 53.4%             | 0.8%       |
| share    | Games 3-5      | Q1         | -0.2320 | -0.0402 |     297 |      272 |    121 | 40.7%      | 46.8%             | -6.0%      |
| share    | Games 3-5      | Q2         | -0.0402 | -0.0113 |     296 |      267 |    141 | 47.6%      | 49.3%             | -1.7%      |
| share    | Games 3-5      | Q3         | -0.0112 |  0.0120 |     296 |      262 |    171 | 57.8%      | 50.1%             | 7.6%       |
| share    | Games 3-5      | Q4         |  0.0121 |  0.0429 |     296 |      277 |    158 | 53.4%      | 53.0%             | 0.4%       |
| share    | Games 3-5      | Q5         |  0.0431 |  0.2613 |     297 |      272 |    178 | 59.9%      | 56.7%             | 3.2%       |
| share    | Game 1 placebo | All (tied) |  0.0000 |  0.0000 |    1927 |     1927 |   1018 | 52.8%      | 52.7%             | 0.2%       |
| count    | Game 2         | Q1         | -6.6000 | -2.2000 |     406 |      406 |    128 | 31.5%      | 34.8%             | -3.3%      |
| count    | Game 2         | Q2         | -2.0000 | -0.8000 |     417 |      417 |    189 | 45.3%      | 44.0%             | 1.3%       |
| count    | Game 2         | Q3         | -0.6000 |  0.2000 |     365 |      365 |    152 | 41.6%      | 48.6%             | -7.0%      |
| count    | Game 2         | Q4         |  0.4000 |  1.6000 |     403 |      403 |    235 | 58.3%      | 54.5%             | 3.9%       |
| count    | Game 2         | Q5         |  1.8000 |  7.6000 |     365 |      365 |    239 | 65.5%      | 63.5%             | 2.0%       |
| count    | Games 3-5      | Q1         | -6.6000 | -1.4000 |     315 |      283 |    106 | 33.7%      | 40.1%             | -6.4%      |
| count    | Games 3-5      | Q2         | -1.2000 | -0.4000 |     294 |      256 |    157 | 53.4%      | 48.9%             | 4.5%       |
| count    | Games 3-5      | Q3         | -0.2000 |  0.4000 |     297 |      231 |    153 | 51.5%      | 51.5%             | 0.0%       |
| count    | Games 3-5      | Q4         |  0.6000 |  1.4000 |     297 |      268 |    177 | 59.6%      | 55.1%             | 4.5%       |
| count    | Games 3-5      | Q5         |  1.6000 |  6.2000 |     279 |      249 |    176 | 63.1%      | 61.6%             | 1.5%       |
| count    | Game 1 placebo | Q1         | -8.2000 | -2.0000 |     408 |      408 |    135 | 33.1%      | 37.6%             | -4.5%      |
| count    | Game 1 placebo | Q2         | -1.8000 | -0.4000 |     394 |      394 |    180 | 45.7%      | 48.3%             | -2.6%      |
| count    | Game 1 placebo | Q3         | -0.2000 |  0.8000 |     401 |      401 |    214 | 53.4%      | 53.8%             | -0.4%      |
| count    | Game 1 placebo | Q4         |  1.0000 |  2.2000 |     345 |      345 |    214 | 62.0%      | 59.3%             | 2.7%       |
| count    | Game 1 placebo | Q5         |  2.4000 |  7.8000 |     379 |      379 |    275 | 72.6%      | 66.2%             | 6.4%       |

## Interpretation and limitations

1. The relevant test is incremental **2026 late-game log loss**, supported by depth coefficients and their game interaction. A raw win-rate gradient can reflect strength, experience, or selection into longer series. A coefficient association without held-out improvement does not establish useful prediction; a small gain whose CI includes zero is inconclusive. The secondary count metric and multiple game/subgroup views are sensitivity checks, with no adjustment for multiple comparisons.
2. Game-1 share is a mathematical identity, so its null difference is a code/leakage sanity check, not an independent falsification of the hypothesis. Count depth's game-1 association can reveal general experience/strength confounding even without any Fearless locks. Neither measure observes scrims, solo queue, skill on a champion, or genuinely viable off-meta choices. The >=2 threshold and 120-day half-life are fixed choices, not optimized.
3. First pick is inseparable from blue side during 2025. The 2026 red-first regime is outside that training support; the side-specific holdout results must accompany any overall claim. Pooled side effects use 2026 labels for descriptive inference only, never for holdout prediction.
4. Series are inferred with the existing eight-hour heuristic, not official match IDs. Missing or ambiguous first-pick rows were already removed by `build_drafts`; they can omit earlier picks, undercount locks, or split a true series. A roster is assumed known at game start; player display-name changes/aliases and substitutes can fragment recorded histories. The snapshot is a retrospective record and cannot prove when every source correction became available.
5. Which champions became locked reflects earlier drafting, player strengths, and outcomes. Reaching game 3, 4, or 5 also depends on earlier outcomes. The analysis is conditional on a game being played and does not estimate a causal effect, a series-win probability, or what would happen if a team's pool were expanded. Ratings update after earlier games and may already absorb some pool-related strength.
6. Series resampling handles within-series dependence but does not account for all repeated-team/player dependence across series, patch-level shocks, uncertainty in historical counters, or rating-parameter uncertainty. League and patch fixed effects are not in the requested models. Results cover the available portion of 2026, not its unobserved remainder.
