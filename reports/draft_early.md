# Does the draft predict early gold, and does scaling help?

Snapshot: 2026-10-29. Reproduce: `.venv/Scripts/python -m lolworlds.cli draft-early --snapshot 2026-10-29 --bootstrap 2000 --seed 20261030`.

## Draft to early gold

Train/validation/test games: 4049/892/781. Blue perspective; MAE is gold. Same complete-case test games for every row.

| Target | Model | Test games | R² | MAE |
|---|---|---:|---:|---:|
| gold10 | ratings | 781 | 0.0436 | 960.7 |
| gold10 | draft | 781 | 0.0427 | 958.8 |
| gold15 | ratings | 781 | 0.0795 | 1789.4 |
| gold15 | draft | 781 | 0.0787 | 1787.5 |

Paired series-bootstrap gains (positive favors draft):

- gold10 r2: -0.00089, 95% CI [-0.01031, 0.00844].
- gold10 mae: 1.88913, 95% CI [-3.79410, 7.46246].
- gold15 r2: -0.00078, 95% CI [-0.01034, 0.00838].
- gold15 mae: 1.95703, 95% CI [-8.81314, 12.92133].

## Predicted gold to draft-end win probability

Stage 2 trains on 2237 time-ordered out-of-fold games. Ratings-only and augmented models use identical rows.

| Features added to ratings | Test log-loss | Gain | 95% series-bootstrap CI |
|---|---:|---:|---|
| None | 0.638135 | — | — |
| gold10 | 0.637285 | 0.000850 | [-0.006467, 0.008229] |
| gold15 | 0.635727 | 0.002408 | [-0.003312, 0.008061] |
| both | 0.638804 | -0.000669 | [-0.009466, 0.008054] |

Validation-selected feature: **gold15**. Eligibility for an optional model: False.

## Composition scaling conditional on in-game state

Champion score = shrunk win rate in games >=35 minutes minus that in games <=30 minutes; 180-day half-life, 20 pseudo-appearances at 50% per duration bucket. Team score is the mean of its five picks. The extension adds blue-minus-red score / 0.1 and score / 0.1 × minute / 30 to the existing time-varying logit.

Pro frames only, using ingame.split; train/validation/test games: 840/181/405. Excluded 0 unmatched-draft games (0 frames) from both models.

| Minute | Games | Frames | Baseline log-loss | Scaling log-loss | Gain [95% game-bootstrap CI] |
|---|---:|---:|---:|---:|---|
| (0, 5] | 405 | 2023 | 0.641218 | 0.633856 | 0.007362 [-0.002046, 0.017171] |
| (5, 10] | 403 | 2010 | 0.618056 | 0.612214 | 0.005843 [-0.003589, 0.015897] |
| (10, 15] | 401 | 2001 | 0.561090 | 0.557131 | 0.003959 [-0.005285, 0.012887] |
| (15, 20] | 396 | 1952 | 0.486546 | 0.482756 | 0.003789 [-0.004386, 0.011584] |
| (20, 25] | 386 | 1907 | 0.407285 | 0.405789 | 0.001496 [-0.005972, 0.009392] |
| (25, 30] | 355 | 1560 | 0.345902 | 0.343973 | 0.001929 [-0.006449, 0.010313] |
| (30, 35] | 241 | 903 | 0.323649 | 0.316318 | 0.007330 [-0.001933, 0.018445] |
| (35, 40] | 105 | 377 | 0.406898 | 0.404252 | 0.002646 [-0.013102, 0.018253] |
| (40, 45] | 38 | 102 | 0.335127 | 0.346240 | -0.011113 [-0.033575, 0.010380] |
| (45, 50] | 6 | 17 | 0.397002 | 0.411660 | -0.014657 [-0.042261, 0.000680] |

Overall frame-weighted log-loss gain: **0.004206**, 95% CI [-0.003666, 0.012824].

## Leakage controls and interpretation

- All champion, matchup, player and scaling statistics read only preceding games; equal timestamps are read before any updates. Draft history warms up on all leagues from 2024; supervised early-gold fitting starts in 2025, matching the existing draft model.
- Current-game realized roles, game duration, XP, CS, gold snapshots and result never enter draft predictors. Current duration/outcome only update scaling after its features have been read.
- Ridge penalties and stage-2 logistic C are selected on May-July validation only. No validation or test games are used to fit either stage; test stage-1 predictions come strictly from pre-May training fits.
- Stage-2 training predictions use expanding calendar folds after a six-month warm-up, fixed OOF ridge alpha=1000, and fold-specific standardization. The final stage-1 alpha is selected using validation. Horizon selection uses validation only.
- The ratings comparator includes first-pick/side control. Blue orientation is fixed, so the intercept represents side. Both regression models and both win models use exactly the same held-out rows.
- The in-game comparison refits the current pro-only time-varying logit and its extension on identical rows, with the existing C grid, validation rule, and nonnegative gold coefficients. No solo queue or snapshots are fitted.
- CIs use 2000 paired cluster resamples (series for draft, games retaining all frames for in-game), fixed fitted models and seed 20261030. Frame log-loss is weighted by frames, not equally by game. CIs do not include model-refitting uncertainty.
- Minute-bucket CIs are descriptive, unadjusted for multiple comparisons. Sparse late buckets condition on games still running. Duration-conditioned champion win rates are an observational proxy for scaling, confounded by teams, patch, game length and survivorship; they cannot establish a causal change in gold-lead conversion or a different gold slope.

## Conclusion

The evaluated draft features explain 4.3% of held-out gold variation at 10 minutes and 7.9% of held-out gold variation at 15 minutes. Neither horizon demonstrates improved R² or MAE over ratings with a CI excluding zero. Predicted early gold does not demonstrate a reliable win-prediction improvement over ratings. The scaling extension does not demonstrate a reliable overall held-out improvement. Production defaults are unchanged. Bucket results and duration associations alone do not establish that scaling compositions convert a given lead differently.
