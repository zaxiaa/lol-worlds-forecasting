# Strong-favourite calibration evaluation

Snapshot `2026-10-31`; rolling test years 2020–2026.

## Adoption protocol (frozen before results)

Frozen at 2026-10-31T10:29:34Z in [calibration_protocol.json](calibration_protocol.json).
Adopt only if pooled international-series mean baseline-minus-candidate log-loss is positive with paired bootstrap percentile 95% CI strictly above zero; pooled cross-league game gain CI is not wholly negative; and pooled series gain is strictly positive after leaving out each test year. If several qualify, choose the largest pooled series gain (listed order breaks ties). Otherwise leave production defaults byte-identical.

10000 paired draws, seed 20261031. Resample whole series for series losses and game-loss clusters (all games of a series stay together), stratified by test year. Diagnostic calibration intercept/slope 95% intervals use 2000 paired cluster draws. Report unadjusted 95% and Bonferroni 98.75% series gain sensitivity; four comparisons and no refitting within bootstrap.

Four candidates; no combinations. Hyperparameters and every fitted coefficient use physically filtered date < January 1 of test year. Inner holdouts end before the outer test year. Earlier outer test years may train later folds. Fallback to identity for an insufficient two-class inner history.

- **series_slope:** Multiply the baseline series logit by a nonnegative slope fitted on all prior international Bo3/Bo5 series since 2014; penalize (slope-1)^2 * lambda/2, lambda in [4,16,64]. Select lambda by fitting before Y-1 and scoring Y-1, then refit all prior series. No series intercept, to preserve team-swap symmetry. Games unchanged.
- **extra_sd:** Extend the constant series Gaussian rating noise grid to [0,50,100,150,200,250,300,350,400,450,500,550,600], choosing minimum log-loss on the same two prior years as baseline. Games unchanged. This tests larger noise; duration/roster dependence is not searched.
- **league_shrink:** Multiply only the pre-game league-rating difference by q in [0,0.25,0.5,0.75,1], with frozen baseline game calibration. Choose q on cross-league games in Y-2..Y-1, then select baseline extra_sd grid on prior series with that q. Rating updates unchanged.
- **recency:** Exponentially weight game logistic calibration in Y-2..Y-1; half-life in [180,365,730,infinity] days. Select half-life by fitting on Y-2 and scoring Y-1, then refit both years; weights normalized to mean 1, C=1e6 as baseline. Select baseline extra_sd grid with the new calibration on prior series. Infinity explicitly uses the original fitter.

## Pooled held-out results

Positive gains mean lower log-loss than baseline. 253 series and 1243 cross-league games.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.56754 | +0.00000 [+0.00000, +0.00000] | 0.59723 | +0.00000 [+0.00000, +0.00000] | -0.171 / 0.745 | +0.054 / 0.904 |
| series_slope | 0.57353 | -0.00599 [-0.01564, +0.00298] | 0.59723 | +0.00000 [+0.00000, +0.00000] | -0.172 / 0.692 | +0.054 / 0.904 |
| extra_sd | 0.56944 | -0.00191 [-0.00364, +0.00028] | 0.59723 | +0.00000 [+0.00000, +0.00000] | -0.177 / 0.742 | +0.054 / 0.904 |
| league_shrink | 0.56754 | +0.00000 [+0.00000, +0.00000] | 0.59723 | +0.00000 [+0.00000, +0.00000] | -0.171 / 0.745 | +0.054 / 0.904 |
| recency | 0.56627 | +0.00127 [-0.00069, +0.00349] | 0.59530 | +0.00193 [+0.00044, +0.00344] | -0.174 / 0.761 | +0.049 / 0.944 |

Calibration diagnostics with 95% intervals (conditional on frozen fitted models):

| Cohort / candidate | Intercept [95% CI] | Slope [95% CI] |
|---|---:|---:|
| series / baseline | -0.171 [-0.463, 0.105] | 0.745 [0.563, 0.984] |
| series / series_slope | -0.172 [-0.461, 0.105] | 0.692 [0.530, 0.913] |
| series / extra_sd | -0.177 [-0.468, 0.099] | 0.742 [0.561, 0.978] |
| series / league_shrink | -0.171 [-0.463, 0.105] | 0.745 [0.563, 0.984] |
| series / recency | -0.174 [-0.465, 0.100] | 0.761 [0.575, 1.003] |
| games / baseline | 0.054 [-0.067, 0.175] | 0.904 [0.779, 1.036] |
| games / series_slope | 0.054 [-0.067, 0.175] | 0.904 [0.779, 1.036] |
| games / extra_sd | 0.054 [-0.067, 0.175] | 0.904 [0.779, 1.036] |
| games / league_shrink | 0.054 [-0.067, 0.175] | 0.904 [0.779, 1.036] |
| games / recency | 0.049 [-0.072, 0.170] | 0.944 [0.814, 1.080] |

Recency weighting is the closest candidate: its game gain excludes zero, and its series gain stays positive after omitting any year, but its pooled series 95% interval includes zero. Finite half-lives are selected only for 2024 and 2025; 2026 retains the baseline. League shrinkage chooses q=1 in every fold. Larger noise changes only 2020 and 2021 and worsens pooled series loss. The series-slope fit sharpens predictions in 2026 (slope 1.230), which hurts that year; removing 2026 changes its pooled gain from negative to positive.

The pooled baseline diagnostic slope is below 1, with its conditional 95% interval narrowly excluding 1. This is evidence of residual overconfidence in this pool, even though none of the prior-trained remedies earns adoption. Yearly series slopes vary sharply (2025: 1.416; 2026: 0.564). These diagnostic slopes use held-out outcomes and cannot themselves be deployed.

## Decision and year sensitivity

- **series_slope: reject**. Gates: `{'series_ci95_positive': False, 'games_not_significantly_worse': True, 'every_leave_one_year_out_gain_positive': False}`. without 2020: -0.00626, without 2021: -0.00783, without 2022: -0.00616, without 2023: -0.00945, without 2024: -0.00805, without 2025: -0.00893, without 2026: +0.00598.
- **extra_sd: reject**. Gates: `{'series_ci95_positive': False, 'games_not_significantly_worse': True, 'every_leave_one_year_out_gain_positive': False}`. without 2020: -0.00179, without 2021: -0.00018, without 2022: -0.00199, without 2023: -0.00236, without 2024: -0.00245, without 2025: -0.00241, without 2026: -0.00257.
- **league_shrink: reject**. Gates: `{'series_ci95_positive': False, 'games_not_significantly_worse': True, 'every_leave_one_year_out_gain_positive': False}`. without 2020: +0.00000, without 2021: +0.00000, without 2022: +0.00000, without 2023: +0.00000, without 2024: +0.00000, without 2025: +0.00000, without 2026: +0.00000.
- **recency: reject**. Gates: `{'series_ci95_positive': False, 'games_not_significantly_worse': True, 'every_leave_one_year_out_gain_positive': True}`. without 2020: +0.00131, without 2021: +0.00133, without 2022: +0.00133, without 2023: +0.00157, without 2024: +0.00061, without 2025: +0.00100, without 2026: +0.00171.

Decision: **no adoption**. Production default code, backtest artifacts and existing forecast artifacts remain byte-identical (SHA-256 verified). Title-odds change is 0.000 percentage points for every team; no new simulation is needed. prereg.py retains its existing fit_model/_series_prob path.

## Small-sample overconfidence

Recovered exactly the original 80 Polymarket-covered series, using the original 2026-10-30T0939 snapshot and the existing benchmark matching/quote cutoff. Model and market log-loss reproduce the committed benchmark to 1e-10. The model slope is 0.594, 95% year-stratified series-bootstrap CI [0.311, 1.035]. A slope of 1 lies inside this interval: the apparent overconfidence can be sampling noise. This does not establish persistent miscalibration, nor prove calibration: the cohort was selected after noticing the pattern, repeated teams/events remain dependent, and fitting uncertainty is omitted. The original benchmark fits 2022-24 once; the rolling probabilities fit anew before each year, so their slopes should not be conflated. These subset diagnostics are descriptive and do not change adoption.

- original_fixed_model_80: n=80; intercept -0.425 [-0.978, 0.029]; slope 0.594 [0.311, 1.035] (95% bootstrap CI).
- polymarket_80: n=80; intercept -0.487 [-1.088, -0.014]; slope 0.626 [0.344, 1.047] (95% bootstrap CI).
- rolling_baseline_covered: n=80; intercept -0.450 [-1.030, 0.013]; slope 0.697 [0.404, 1.202] (95% bootstrap CI).
- rolling_series_slope_covered: n=80; intercept -0.451 [-1.024, 0.009]; slope 0.565 [0.323, 0.980] (95% bootstrap CI).
- rolling_extra_sd_covered: n=80; intercept -0.450 [-1.030, 0.013]; slope 0.697 [0.404, 1.202] (95% bootstrap CI).
- rolling_league_shrink_covered: n=80; intercept -0.450 [-1.030, 0.013]; slope 0.697 [0.404, 1.202] (95% bootstrap CI).
- rolling_recency_covered: n=80; intercept -0.452 [-1.031, 0.011]; slope 0.698 [0.402, 1.208] (95% bootstrap CI).

The benchmark's 0.897 predicted / 0.636 observed top bin contains 11 series in the existing team-a orientation. Folding both directions to the favourite gives 29 strong-favourite series, predicted 0.889 and observed 0.793. Both views are descriptive; the directional intercept depends on team orientation.

## Per-year results and fitted choices

### 2020

Cutoff audit: `{'test_year': 2020, 'cutoff_exclusive': '2020-01-01T00:00:00', 'n_training': 27313, 'latest_training': '2019-12-31T12:40:06', 'validation_years': [2018, 2019], 'latest_game_calibration': '2019-11-10T14:26:06', 'latest_series_calibration': '2019-11-10T11:55:25', 'inner_fit_end_exclusive': '2019-01-01', 'inner_score_end_exclusive': '2020-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': 'fc0028bd6ee66ef822bbea9a3c29cd3d4670e1a527648e4ed5ae9a38e18297b3'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.58319 | +0.00000 [+0.00000, +0.00000] | 0.62329 | +0.00000 [+0.00000, +0.00000] | -2.577 / -1.060 | +0.023 / 0.855 |
| series_slope | 0.58083 | +0.00236 [-0.00668, +0.01004] | 0.62329 | +0.00000 [+0.00000, +0.00000] | -2.577 / -1.013 | +0.023 / 0.855 |
| extra_sd | 0.58876 | -0.00557 [-0.02540, +0.01753] | 0.62329 | +0.00000 [+0.00000, +0.00000] | -2.588 / -1.211 | +0.023 / 0.855 |
| league_shrink | 0.58319 | +0.00000 [+0.00000, +0.00000] | 0.62329 | +0.00000 [+0.00000, +0.00000] | -2.577 / -1.060 | +0.023 / 0.855 |
| recency | 0.58319 | +0.00000 [+0.00000, +0.00000] | 0.62329 | +0.00000 [+0.00000, +0.00000] | -2.577 / -1.060 | +0.023 / 0.855 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.042714359818930965, 0.9568442292538824] | 300 | {} |
| series_slope | [-0.042714359818930965, 0.9568442292538824] | 300 | {'series_slope': 1.0462032053174646, 'penalty': 64.0} |
| extra_sd | [-0.042714359818930965, 0.9568442292538824] | 350 | {} |
| league_shrink | [-0.042714359818930965, 0.9568442292538824] | 300 | {'league_factor': 1.0} |
| recency | [-0.042714359818930965, 0.9568442292538824] | 300 | {'half_life_days': None} |

### 2021

Cutoff audit: `{'test_year': 2021, 'cutoff_exclusive': '2021-01-01T00:00:00', 'n_training': 37060, 'latest_training': '2020-12-27T11:06:48', 'validation_years': [2019, 2020], 'latest_game_calibration': '2020-10-31T13:23:26', 'latest_series_calibration': '2020-10-31T09:27:01', 'inner_fit_end_exclusive': '2020-01-01', 'inner_score_end_exclusive': '2021-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': 'c4902de9ad1dfd5514a42c2a7fe36324d33361aec64a99c9d6ba314cd7d4dd12'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.56221 | +0.00000 [+0.00000, +0.00000] | 0.58730 | +0.00000 [+0.00000, +0.00000] | +1.739 / 5.183 | +0.042 / 1.005 |
| series_slope | 0.52775 | +0.03446 [-0.02712, +0.08089] | 0.58730 | +0.00000 [+0.00000, +0.00000] | +1.739 / 3.532 | +0.042 / 1.005 |
| extra_sd | 0.60200 | -0.03979 [-0.07740, +0.00741] | 0.58730 | +0.00000 [+0.00000, +0.00000] | +1.899 / 8.314 | +0.042 / 1.005 |
| league_shrink | 0.56221 | +0.00000 [+0.00000, +0.00000] | 0.58730 | +0.00000 [+0.00000, +0.00000] | +1.739 / 5.183 | +0.042 / 1.005 |
| recency | 0.56221 | +0.00000 [+0.00000, +0.00000] | 0.58730 | +0.00000 [+0.00000, +0.00000] | +1.739 / 5.183 | +0.042 / 1.005 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.113099241812273, 1.123098936095012] | 300 | {} |
| series_slope | [-0.113099241812273, 1.123098936095012] | 300 | {'series_slope': 1.4675295408655191, 'penalty': 4.0} |
| extra_sd | [-0.113099241812273, 1.123098936095012] | 500 | {} |
| league_shrink | [-0.113099241812273, 1.123098936095012] | 300 | {'league_factor': 1.0} |
| recency | [-0.113099241812273, 1.123098936095012] | 300 | {'half_life_days': None} |

### 2022

Cutoff audit: `{'test_year': 2022, 'cutoff_exclusive': '2022-01-01T00:00:00', 'n_training': 49362, 'latest_training': '2021-12-26T13:22:45', 'validation_years': [2020, 2021], 'latest_game_calibration': '2021-11-06T16:03:26', 'latest_series_calibration': '2021-11-06T11:32:24', 'inner_fit_end_exclusive': '2021-01-01', 'inner_score_end_exclusive': '2022-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': '3ca9b2d5ee7f1254381736988fde9373c73c0b05b8461d3d33fff04bd62a8542'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.36392 | +0.00000 [+0.00000, +0.00000] | 0.50405 | +0.00000 [+0.00000, +0.00000] | -0.813 / 1.815 | +0.029 / 1.288 |
| series_slope | 0.36629 | -0.00237 [-0.00446, +0.00009] | 0.50405 | +0.00000 [+0.00000, +0.00000] | -0.813 / 1.853 | +0.029 / 1.288 |
| extra_sd | 0.36392 | +0.00000 [+0.00000, +0.00000] | 0.50405 | +0.00000 [+0.00000, +0.00000] | -0.813 / 1.815 | +0.029 / 1.288 |
| league_shrink | 0.36392 | +0.00000 [+0.00000, +0.00000] | 0.50405 | +0.00000 [+0.00000, +0.00000] | -0.813 / 1.815 | +0.029 / 1.288 |
| recency | 0.36392 | +0.00000 [+0.00000, +0.00000] | 0.50405 | +0.00000 [+0.00000, +0.00000] | -0.813 / 1.815 | +0.029 / 1.288 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.07296729665543143, 1.1330354825666678] | 0 | {} |
| series_slope | [-0.07296729665543143, 1.1330354825666678] | 0 | {'series_slope': 0.9790570285643883, 'penalty': 64.0} |
| extra_sd | [-0.07296729665543143, 1.1330354825666678] | 0 | {} |
| league_shrink | [-0.07296729665543143, 1.1330354825666678] | 0 | {'league_factor': 1.0} |
| recency | [-0.07296729665543143, 1.1330354825666678] | 0 | {'half_life_days': None} |

### 2023

Cutoff audit: `{'test_year': 2023, 'cutoff_exclusive': '2023-01-01T00:00:00', 'n_training': 61891, 'latest_training': '2022-12-27T12:43:43', 'validation_years': [2021, 2022], 'latest_game_calibration': '2022-10-29T23:50:51', 'latest_series_calibration': '2022-10-29T20:11:43', 'inner_fit_end_exclusive': '2022-01-01', 'inner_score_end_exclusive': '2023-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': '3b7a35a98df5a0b7da5bbdef3d002b9abb45de95e04538de0940987178abbb07'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.60493 | +0.00000 [+0.00000, +0.00000] | 0.57816 | +0.00000 [+0.00000, +0.00000] | -0.026 / 0.566 | +0.002 / 0.904 |
| series_slope | 0.59653 | +0.00840 [-0.00151, +0.02025] | 0.57816 | +0.00000 [+0.00000, +0.00000] | -0.026 / 0.601 | +0.002 / 0.904 |
| extra_sd | 0.60493 | +0.00000 [+0.00000, +0.00000] | 0.57816 | +0.00000 [+0.00000, +0.00000] | -0.026 / 0.566 | +0.002 / 0.904 |
| league_shrink | 0.60493 | +0.00000 [+0.00000, +0.00000] | 0.57816 | +0.00000 [+0.00000, +0.00000] | -0.026 / 0.566 | +0.002 / 0.904 |
| recency | 0.60493 | +0.00000 [+0.00000, +0.00000] | 0.57816 | +0.00000 [+0.00000, +0.00000] | -0.026 / 0.566 | +0.002 / 0.904 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.04153379250723665, 1.1067299629998215] | 0 | {} |
| series_slope | [-0.04153379250723665, 1.1067299629998215] | 0 | {'series_slope': 0.9420350590869062, 'penalty': 64.0} |
| extra_sd | [-0.04153379250723665, 1.1067299629998215] | 0 | {} |
| league_shrink | [-0.04153379250723665, 1.1067299629998215] | 0 | {'league_factor': 1.0} |
| recency | [-0.04153379250723665, 1.1067299629998215] | 0 | {'half_life_days': None} |

### 2024

Cutoff audit: `{'test_year': 2024, 'cutoff_exclusive': '2024-01-01T00:00:00', 'n_training': 73010, 'latest_training': '2023-12-31T11:48:06', 'validation_years': [2022, 2023], 'latest_game_calibration': '2023-11-19T10:44:06', 'latest_series_calibration': '2023-11-19T08:56:48', 'inner_fit_end_exclusive': '2023-01-01', 'inner_score_end_exclusive': '2024-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': '3673edacd83edb7e8fc009ae94a5fb92585fce10aada2feefe53574c3f62c2f2'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.55872 | +0.00000 [+0.00000, +0.00000] | 0.66159 | +0.00000 [+0.00000, +0.00000] | -0.095 / 0.720 | +0.064 / 0.539 |
| series_slope | 0.55748 | +0.00124 [-0.00100, +0.00380] | 0.66159 | +0.00000 [+0.00000, +0.00000] | -0.095 / 0.733 | +0.064 / 0.539 |
| extra_sd | 0.55872 | +0.00000 [+0.00000, +0.00000] | 0.66159 | +0.00000 [+0.00000, +0.00000] | -0.095 / 0.720 | +0.064 / 0.539 |
| league_shrink | 0.55872 | +0.00000 [+0.00000, +0.00000] | 0.66159 | +0.00000 [+0.00000, +0.00000] | -0.095 / 0.720 | +0.064 / 0.539 |
| recency | 0.55514 | +0.00358 [-0.00454, +0.01303] | 0.65092 | +0.01066 [+0.00321, +0.01786] | -0.096 / 0.770 | +0.058 / 0.600 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.0010912148553141863, 1.019574960669677] | 150 | {} |
| series_slope | [-0.0010912148553141863, 1.019574960669677] | 150 | {'series_slope': 0.9822856367654423, 'penalty': 64.0} |
| extra_sd | [-0.0010912148553141863, 1.019574960669677] | 150 | {} |
| league_shrink | [-0.0010912148553141863, 1.019574960669677] | 150 | {'league_factor': 1.0} |
| recency | [0.009392017744999644, 0.9152925959041149] | 150 | {'half_life_days': 180} |

### 2025

Cutoff audit: `{'test_year': 2025, 'cutoff_exclusive': '2025-01-01T00:00:00', 'n_training': 83209, 'latest_training': '2024-12-08T09:03:13', 'validation_years': [2023, 2024], 'latest_game_calibration': '2024-11-02T17:53:48', 'latest_series_calibration': '2024-11-02T14:35:39', 'inner_fit_end_exclusive': '2024-01-01', 'inner_score_end_exclusive': '2025-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': '110555cf08ea649568e9670123ec301529d947050b7498c4f2e19557fd72f394'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.46566 | +0.00000 [+0.00000, +0.00000] | 0.63157 | +0.00000 [+0.00000, +0.00000] | +0.534 / 1.416 | -0.041 / 0.814 |
| series_slope | 0.46055 | +0.00511 [-0.00994, +0.01801] | 0.63157 | +0.00000 [+0.00000, +0.00000] | +0.534 / 1.250 | -0.041 / 0.814 |
| extra_sd | 0.46566 | +0.00000 [+0.00000, +0.00000] | 0.63157 | +0.00000 [+0.00000, +0.00000] | +0.534 / 1.416 | -0.041 / 0.814 |
| league_shrink | 0.46566 | +0.00000 [+0.00000, +0.00000] | 0.63157 | +0.00000 [+0.00000, +0.00000] | +0.534 / 1.416 | -0.041 / 0.814 |
| recency | 0.46339 | +0.00227 [-0.00126, +0.00637] | 0.62940 | +0.00217 [-0.00372, +0.00810] | +0.531 / 1.467 | -0.066 / 0.922 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.05611570899661772, 0.9213775547154003] | 100 | {} |
| series_slope | [-0.05611570899661772, 0.9213775547154003] | 100 | {'series_slope': 1.1328814271242933, 'penalty': 4.0} |
| extra_sd | [-0.05611570899661772, 0.9213775547154003] | 100 | {} |
| league_shrink | [-0.05611570899661772, 0.9213775547154003] | 100 | {'league_factor': 1.0} |
| recency | [-0.022743350500070803, 0.8138481776692443] | 50 | {'half_life_days': 180} |

### 2026

Cutoff audit: `{'test_year': 2026, 'cutoff_exclusive': '2026-01-01T00:00:00', 'n_training': 93262, 'latest_training': '2025-12-29T10:52:27', 'validation_years': [2024, 2025], 'latest_game_calibration': '2025-11-02T09:00:36', 'latest_series_calibration': '2025-11-02T07:15:05', 'inner_fit_end_exclusive': '2025-01-01', 'inner_score_end_exclusive': '2026-01-01', 'n_on_or_after_cutoff_used': 0, 'training_sha256': '249d01d3c320dff0a766267ff72014815190a1d4e4cc38c59924414d58668605'}`.

| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.66344 | +0.00000 [+0.00000, +0.00000] | 0.60349 | +0.00000 [+0.00000, +0.00000] | -0.497 / 0.564 | +0.235 / 1.076 |
| series_slope | 0.70405 | -0.04061 [-0.07452, -0.01058] | 0.60349 | +0.00000 [+0.00000, +0.00000] | -0.497 / 0.459 | +0.235 / 1.076 |
| extra_sd | 0.66344 | +0.00000 [+0.00000, +0.00000] | 0.60349 | +0.00000 [+0.00000, +0.00000] | -0.497 / 0.564 | +0.235 / 1.076 |
| league_shrink | 0.66344 | +0.00000 [+0.00000, +0.00000] | 0.60349 | +0.00000 [+0.00000, +0.00000] | -0.497 / 0.564 | +0.235 / 1.076 |
| recency | 0.66344 | +0.00000 [+0.00000, +0.00000] | 0.60349 | +0.00000 [+0.00000, +0.00000] | -0.497 / 0.564 | +0.235 / 1.076 |

| Candidate | Game calibration (a,b) | extra_sd | Additional choice |
|---|---|---:|---|
| baseline | [-0.045437764731483726, 0.7563611986349426] | 0 | {} |
| series_slope | [-0.045437764731483726, 0.7563611986349426] | 0 | {'series_slope': 1.2297637393887026, 'penalty': 4.0} |
| extra_sd | [-0.045437764731483726, 0.7563611986349426] | 0 | {} |
| league_shrink | [-0.045437764731483726, 0.7563611986349426] | 0 | {'league_factor': 1.0} |
| recency | [-0.045437764731483726, 0.7563611986349426] | 0 | {'half_life_days': None} |

## Reliability

Five equal-width bins. Each cell is count / mean prediction / observed rate. Directional probabilities use the existing team-a or blue orientation; favourite bins fold p below 0.5. All per-year and pooled bins, including empty bins, are also in calibration.json.

### pooled

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 56 / 0.097 / 0.143 | 63 / 0.294 / 0.270 | 43 / 0.501 / 0.558 | 55 / 0.701 / 0.600 | 36 / 0.906 / 0.778 |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 43 / 0.556 / 0.581 | 118 / 0.703 / 0.669 | 92 / 0.904 / 0.826 |
| series / series_slope / directional | 63 / 0.096 / 0.175 | 59 / 0.295 / 0.237 | 38 / 0.504 / 0.605 | 53 / 0.704 / 0.566 | 40 / 0.909 / 0.800 |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 38 / 0.556 / 0.553 | 112 / 0.704 / 0.670 | 103 / 0.906 / 0.816 |
| series / extra_sd / directional | 56 / 0.097 / 0.143 | 63 / 0.301 / 0.270 | 44 / 0.504 / 0.568 | 54 / 0.702 / 0.593 | 36 / 0.906 / 0.778 |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 44 / 0.554 / 0.591 | 117 / 0.700 / 0.667 | 92 / 0.904 / 0.826 |
| series / league_shrink / directional | 56 / 0.097 / 0.143 | 63 / 0.294 / 0.270 | 43 / 0.501 / 0.558 | 55 / 0.701 / 0.600 | 36 / 0.906 / 0.778 |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 43 / 0.556 / 0.581 | 118 / 0.703 / 0.669 | 92 / 0.904 / 0.826 |
| series / recency / directional | 55 / 0.099 / 0.145 | 63 / 0.295 / 0.254 | 44 / 0.499 / 0.568 | 56 / 0.700 / 0.589 | 35 / 0.906 / 0.800 |
| series / recency / favourite | 0 / — / — | 0 / — / — | 44 / 0.556 / 0.568 | 119 / 0.703 / 0.672 | 90 / 0.903 / 0.833 |
| games / baseline / directional | 102 / 0.140 / 0.186 | 282 / 0.307 / 0.316 | 343 / 0.500 / 0.536 | 355 / 0.698 / 0.690 | 161 / 0.868 / 0.832 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 343 / 0.551 / 0.531 | 637 / 0.696 / 0.688 | 263 / 0.865 / 0.825 |
| games / series_slope / directional | 102 / 0.140 / 0.186 | 282 / 0.307 / 0.316 | 343 / 0.500 / 0.536 | 355 / 0.698 / 0.690 | 161 / 0.868 / 0.832 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 343 / 0.551 / 0.531 | 637 / 0.696 / 0.688 | 263 / 0.865 / 0.825 |
| games / extra_sd / directional | 102 / 0.140 / 0.186 | 282 / 0.307 / 0.316 | 343 / 0.500 / 0.536 | 355 / 0.698 / 0.690 | 161 / 0.868 / 0.832 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 343 / 0.551 / 0.531 | 637 / 0.696 / 0.688 | 263 / 0.865 / 0.825 |
| games / league_shrink / directional | 102 / 0.140 / 0.186 | 282 / 0.307 / 0.316 | 343 / 0.500 / 0.536 | 355 / 0.698 / 0.690 | 161 / 0.868 / 0.832 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 343 / 0.551 / 0.531 | 637 / 0.696 / 0.688 | 263 / 0.865 / 0.825 |
| games / recency / directional | 94 / 0.141 / 0.181 | 276 / 0.306 / 0.319 | 360 / 0.498 / 0.528 | 362 / 0.697 / 0.688 | 151 / 0.866 / 0.841 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 360 / 0.551 / 0.542 | 638 / 0.695 / 0.685 | 245 / 0.863 / 0.833 |

### 2020

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 0 / — / — | 5 / 0.304 / 0.200 | 2 / 0.446 / 0.000 | 1 / 0.625 / 0.000 | 0 / — / — |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 2 / 0.554 / 1.000 | 6 / 0.684 / 0.667 | 0 / — / — |
| series / series_slope / directional | 0 / — / — | 5 / 0.296 / 0.200 | 2 / 0.443 / 0.000 | 1 / 0.631 / 0.000 | 0 / — / — |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 2 / 0.557 / 1.000 | 6 / 0.692 / 0.667 | 0 / — / — |
| series / extra_sd / directional | 0 / — / — | 5 / 0.324 / 0.200 | 2 / 0.450 / 0.000 | 1 / 0.609 / 0.000 | 0 / — / — |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 2 / 0.550 / 1.000 | 6 / 0.665 / 0.667 | 0 / — / — |
| series / league_shrink / directional | 0 / — / — | 5 / 0.304 / 0.200 | 2 / 0.446 / 0.000 | 1 / 0.625 / 0.000 | 0 / — / — |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 2 / 0.554 / 1.000 | 6 / 0.684 / 0.667 | 0 / — / — |
| series / recency / directional | 0 / — / — | 5 / 0.304 / 0.200 | 2 / 0.446 / 0.000 | 1 / 0.625 / 0.000 | 0 / — / — |
| series / recency / favourite | 0 / — / — | 0 / — / — | 2 / 0.554 / 1.000 | 6 / 0.684 / 0.667 | 0 / — / — |
| games / baseline / directional | 6 / 0.183 / 0.167 | 24 / 0.293 / 0.250 | 28 / 0.498 / 0.607 | 34 / 0.691 / 0.706 | 11 / 0.844 / 0.636 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 28 / 0.554 / 0.607 | 58 / 0.698 / 0.724 | 17 / 0.834 / 0.706 |
| games / series_slope / directional | 6 / 0.183 / 0.167 | 24 / 0.293 / 0.250 | 28 / 0.498 / 0.607 | 34 / 0.691 / 0.706 | 11 / 0.844 / 0.636 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 28 / 0.554 / 0.607 | 58 / 0.698 / 0.724 | 17 / 0.834 / 0.706 |
| games / extra_sd / directional | 6 / 0.183 / 0.167 | 24 / 0.293 / 0.250 | 28 / 0.498 / 0.607 | 34 / 0.691 / 0.706 | 11 / 0.844 / 0.636 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 28 / 0.554 / 0.607 | 58 / 0.698 / 0.724 | 17 / 0.834 / 0.706 |
| games / league_shrink / directional | 6 / 0.183 / 0.167 | 24 / 0.293 / 0.250 | 28 / 0.498 / 0.607 | 34 / 0.691 / 0.706 | 11 / 0.844 / 0.636 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 28 / 0.554 / 0.607 | 58 / 0.698 / 0.724 | 17 / 0.834 / 0.706 |
| games / recency / directional | 6 / 0.183 / 0.167 | 24 / 0.293 / 0.250 | 28 / 0.498 / 0.607 | 34 / 0.691 / 0.706 | 11 / 0.844 / 0.636 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 28 / 0.554 / 0.607 | 58 / 0.698 / 0.724 | 17 / 0.834 / 0.706 |

### 2021

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 0 / — / — | 5 / 0.314 / 0.200 | 5 / 0.467 / 0.600 | 1 / 0.636 / 1.000 | 0 / — / — |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 5 / 0.557 / 0.600 | 6 / 0.678 / 0.833 | 0 / — / — |
| series / series_slope / directional | 2 / 0.189 / 0.000 | 5 / 0.318 / 0.200 | 3 / 0.500 / 1.000 | 1 / 0.694 / 1.000 | 0 / — / — |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 3 / 0.558 / 0.333 | 6 / 0.684 / 0.833 | 2 / 0.811 / 1.000 |
| series / extra_sd / directional | 0 / — / — | 5 / 0.375 / 0.200 | 6 / 0.492 / 0.667 | 0 / — / — | 0 / — / — |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 6 / 0.546 / 0.667 | 5 / 0.625 / 0.800 | 0 / — / — |
| series / league_shrink / directional | 0 / — / — | 5 / 0.314 / 0.200 | 5 / 0.467 / 0.600 | 1 / 0.636 / 1.000 | 0 / — / — |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 5 / 0.557 / 0.600 | 6 / 0.678 / 0.833 | 0 / — / — |
| series / recency / directional | 0 / — / — | 5 / 0.314 / 0.200 | 5 / 0.467 / 0.600 | 1 / 0.636 / 1.000 | 0 / — / — |
| series / recency / favourite | 0 / — / — | 0 / — / — | 5 / 0.557 / 0.600 | 6 / 0.678 / 0.833 | 0 / — / — |
| games / baseline / directional | 16 / 0.150 / 0.250 | 45 / 0.293 / 0.267 | 59 / 0.505 / 0.525 | 48 / 0.707 / 0.729 | 21 / 0.860 / 0.810 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 59 / 0.542 / 0.525 | 93 / 0.707 / 0.731 | 37 / 0.855 / 0.784 |
| games / series_slope / directional | 16 / 0.150 / 0.250 | 45 / 0.293 / 0.267 | 59 / 0.505 / 0.525 | 48 / 0.707 / 0.729 | 21 / 0.860 / 0.810 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 59 / 0.542 / 0.525 | 93 / 0.707 / 0.731 | 37 / 0.855 / 0.784 |
| games / extra_sd / directional | 16 / 0.150 / 0.250 | 45 / 0.293 / 0.267 | 59 / 0.505 / 0.525 | 48 / 0.707 / 0.729 | 21 / 0.860 / 0.810 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 59 / 0.542 / 0.525 | 93 / 0.707 / 0.731 | 37 / 0.855 / 0.784 |
| games / league_shrink / directional | 16 / 0.150 / 0.250 | 45 / 0.293 / 0.267 | 59 / 0.505 / 0.525 | 48 / 0.707 / 0.729 | 21 / 0.860 / 0.810 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 59 / 0.542 / 0.525 | 93 / 0.707 / 0.731 | 37 / 0.855 / 0.784 |
| games / recency / directional | 16 / 0.150 / 0.250 | 45 / 0.293 / 0.267 | 59 / 0.505 / 0.525 | 48 / 0.707 / 0.729 | 21 / 0.860 / 0.810 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 59 / 0.542 / 0.525 | 93 / 0.707 / 0.731 | 37 / 0.855 / 0.784 |

### 2022

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 1 / 0.116 / 0.000 | 4 / 0.308 / 0.250 | 2 / 0.545 / 0.000 | 0 / — / — | 4 / 0.916 / 1.000 |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 2 / 0.545 / 0.000 | 4 / 0.692 / 0.750 | 5 / 0.909 / 1.000 |
| series / series_slope / directional | 1 / 0.120 / 0.000 | 4 / 0.312 / 0.250 | 2 / 0.544 / 0.000 | 0 / — / — | 4 / 0.912 / 1.000 |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 2 / 0.544 / 0.000 | 4 / 0.688 / 0.750 | 5 / 0.906 / 1.000 |
| series / extra_sd / directional | 1 / 0.116 / 0.000 | 4 / 0.308 / 0.250 | 2 / 0.545 / 0.000 | 0 / — / — | 4 / 0.916 / 1.000 |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 2 / 0.545 / 0.000 | 4 / 0.692 / 0.750 | 5 / 0.909 / 1.000 |
| series / league_shrink / directional | 1 / 0.116 / 0.000 | 4 / 0.308 / 0.250 | 2 / 0.545 / 0.000 | 0 / — / — | 4 / 0.916 / 1.000 |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 2 / 0.545 / 0.000 | 4 / 0.692 / 0.750 | 5 / 0.909 / 1.000 |
| series / recency / directional | 1 / 0.116 / 0.000 | 4 / 0.308 / 0.250 | 2 / 0.545 / 0.000 | 0 / — / — | 4 / 0.916 / 1.000 |
| series / recency / favourite | 0 / — / — | 0 / — / — | 2 / 0.545 / 0.000 | 4 / 0.692 / 0.750 | 5 / 0.909 / 1.000 |
| games / baseline / directional | 24 / 0.136 / 0.042 | 40 / 0.288 / 0.225 | 47 / 0.493 / 0.532 | 49 / 0.705 / 0.796 | 33 / 0.875 / 0.879 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 47 / 0.555 / 0.532 | 89 / 0.708 / 0.787 | 57 / 0.870 / 0.912 |
| games / series_slope / directional | 24 / 0.136 / 0.042 | 40 / 0.288 / 0.225 | 47 / 0.493 / 0.532 | 49 / 0.705 / 0.796 | 33 / 0.875 / 0.879 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 47 / 0.555 / 0.532 | 89 / 0.708 / 0.787 | 57 / 0.870 / 0.912 |
| games / extra_sd / directional | 24 / 0.136 / 0.042 | 40 / 0.288 / 0.225 | 47 / 0.493 / 0.532 | 49 / 0.705 / 0.796 | 33 / 0.875 / 0.879 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 47 / 0.555 / 0.532 | 89 / 0.708 / 0.787 | 57 / 0.870 / 0.912 |
| games / league_shrink / directional | 24 / 0.136 / 0.042 | 40 / 0.288 / 0.225 | 47 / 0.493 / 0.532 | 49 / 0.705 / 0.796 | 33 / 0.875 / 0.879 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 47 / 0.555 / 0.532 | 89 / 0.708 / 0.787 | 57 / 0.870 / 0.912 |
| games / recency / directional | 24 / 0.136 / 0.042 | 40 / 0.288 / 0.225 | 47 / 0.493 / 0.532 | 49 / 0.705 / 0.796 | 33 / 0.875 / 0.879 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 47 / 0.555 / 0.532 | 89 / 0.708 / 0.787 | 57 / 0.870 / 0.912 |

### 2023

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 13 / 0.078 / 0.154 | 10 / 0.288 / 0.300 | 8 / 0.501 / 0.750 | 10 / 0.730 / 0.600 | 8 / 0.934 / 0.750 |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 8 / 0.548 / 0.750 | 20 / 0.721 / 0.650 | 21 / 0.927 / 0.810 |
| series / series_slope / directional | 13 / 0.087 / 0.154 | 10 / 0.299 / 0.300 | 8 / 0.500 / 0.750 | 11 / 0.726 / 0.545 | 7 / 0.945 / 0.857 |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 8 / 0.546 / 0.750 | 21 / 0.714 / 0.619 | 20 / 0.924 / 0.850 |
| series / extra_sd / directional | 13 / 0.078 / 0.154 | 10 / 0.288 / 0.300 | 8 / 0.501 / 0.750 | 10 / 0.730 / 0.600 | 8 / 0.934 / 0.750 |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 8 / 0.548 / 0.750 | 20 / 0.721 / 0.650 | 21 / 0.927 / 0.810 |
| series / league_shrink / directional | 13 / 0.078 / 0.154 | 10 / 0.288 / 0.300 | 8 / 0.501 / 0.750 | 10 / 0.730 / 0.600 | 8 / 0.934 / 0.750 |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 8 / 0.548 / 0.750 | 20 / 0.721 / 0.650 | 21 / 0.927 / 0.810 |
| series / recency / directional | 13 / 0.078 / 0.154 | 10 / 0.288 / 0.300 | 8 / 0.501 / 0.750 | 10 / 0.730 / 0.600 | 8 / 0.934 / 0.750 |
| series / recency / favourite | 0 / — / — | 0 / — / — | 8 / 0.548 / 0.750 | 20 / 0.721 / 0.650 | 21 / 0.927 / 0.810 |
| games / baseline / directional | 23 / 0.130 / 0.174 | 33 / 0.331 / 0.333 | 43 / 0.498 / 0.512 | 27 / 0.687 / 0.593 | 25 / 0.880 / 0.920 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 43 / 0.546 / 0.535 | 60 / 0.677 / 0.633 | 48 / 0.875 / 0.875 |
| games / series_slope / directional | 23 / 0.130 / 0.174 | 33 / 0.331 / 0.333 | 43 / 0.498 / 0.512 | 27 / 0.687 / 0.593 | 25 / 0.880 / 0.920 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 43 / 0.546 / 0.535 | 60 / 0.677 / 0.633 | 48 / 0.875 / 0.875 |
| games / extra_sd / directional | 23 / 0.130 / 0.174 | 33 / 0.331 / 0.333 | 43 / 0.498 / 0.512 | 27 / 0.687 / 0.593 | 25 / 0.880 / 0.920 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 43 / 0.546 / 0.535 | 60 / 0.677 / 0.633 | 48 / 0.875 / 0.875 |
| games / league_shrink / directional | 23 / 0.130 / 0.174 | 33 / 0.331 / 0.333 | 43 / 0.498 / 0.512 | 27 / 0.687 / 0.593 | 25 / 0.880 / 0.920 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 43 / 0.546 / 0.535 | 60 / 0.677 / 0.633 | 48 / 0.875 / 0.875 |
| games / recency / directional | 23 / 0.130 / 0.174 | 33 / 0.331 / 0.333 | 43 / 0.498 / 0.512 | 27 / 0.687 / 0.593 | 25 / 0.880 / 0.920 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 43 / 0.546 / 0.535 | 60 / 0.677 / 0.633 | 48 / 0.875 / 0.875 |

### 2024

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 15 / 0.073 / 0.133 | 14 / 0.291 / 0.286 | 8 / 0.490 / 0.500 | 13 / 0.695 / 0.692 | 6 / 0.888 / 0.667 |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 8 / 0.566 / 0.625 | 27 / 0.702 / 0.704 | 21 / 0.916 / 0.810 |
| series / series_slope / directional | 14 / 0.067 / 0.143 | 15 / 0.288 / 0.267 | 8 / 0.490 / 0.500 | 13 / 0.692 / 0.692 | 6 / 0.885 / 0.667 |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 8 / 0.565 / 0.625 | 28 / 0.703 / 0.714 | 20 / 0.919 / 0.800 |
| series / extra_sd / directional | 15 / 0.073 / 0.133 | 14 / 0.291 / 0.286 | 8 / 0.490 / 0.500 | 13 / 0.695 / 0.692 | 6 / 0.888 / 0.667 |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 8 / 0.566 / 0.625 | 27 / 0.702 / 0.704 | 21 / 0.916 / 0.810 |
| series / league_shrink / directional | 15 / 0.073 / 0.133 | 14 / 0.291 / 0.286 | 8 / 0.490 / 0.500 | 13 / 0.695 / 0.692 | 6 / 0.888 / 0.667 |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 8 / 0.566 / 0.625 | 27 / 0.702 / 0.704 | 21 / 0.916 / 0.810 |
| series / recency / directional | 14 / 0.074 / 0.143 | 15 / 0.297 / 0.267 | 8 / 0.491 / 0.500 | 14 / 0.693 / 0.643 | 5 / 0.890 / 0.800 |
| series / recency / favourite | 0 / — / — | 0 / — / — | 8 / 0.562 / 0.625 | 29 / 0.698 / 0.690 | 19 / 0.916 / 0.842 |
| games / baseline / directional | 17 / 0.110 / 0.353 | 39 / 0.314 / 0.359 | 42 / 0.502 / 0.524 | 51 / 0.708 / 0.647 | 36 / 0.887 / 0.750 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 42 / 0.555 / 0.571 | 90 / 0.699 / 0.644 | 53 / 0.888 / 0.717 |
| games / series_slope / directional | 17 / 0.110 / 0.353 | 39 / 0.314 / 0.359 | 42 / 0.502 / 0.524 | 51 / 0.708 / 0.647 | 36 / 0.887 / 0.750 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 42 / 0.555 / 0.571 | 90 / 0.699 / 0.644 | 53 / 0.888 / 0.717 |
| games / extra_sd / directional | 17 / 0.110 / 0.353 | 39 / 0.314 / 0.359 | 42 / 0.502 / 0.524 | 51 / 0.708 / 0.647 | 36 / 0.887 / 0.750 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 42 / 0.555 / 0.571 | 90 / 0.699 / 0.644 | 53 / 0.888 / 0.717 |
| games / league_shrink / directional | 17 / 0.110 / 0.353 | 39 / 0.314 / 0.359 | 42 / 0.502 / 0.524 | 51 / 0.708 / 0.647 | 36 / 0.887 / 0.750 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 42 / 0.555 / 0.571 | 90 / 0.699 / 0.644 | 53 / 0.888 / 0.717 |
| games / recency / directional | 17 / 0.133 / 0.353 | 35 / 0.325 / 0.343 | 48 / 0.500 / 0.542 | 53 / 0.703 / 0.642 | 32 / 0.876 / 0.750 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 48 / 0.556 / 0.583 | 88 / 0.692 / 0.648 | 49 / 0.873 / 0.714 |

### 2025

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 14 / 0.130 / 0.143 | 13 / 0.290 / 0.308 | 8 / 0.529 / 0.625 | 12 / 0.693 / 0.833 | 6 / 0.921 / 1.000 |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 8 / 0.551 / 0.625 | 25 / 0.702 / 0.760 | 20 / 0.886 / 0.900 |
| series / series_slope / directional | 16 / 0.116 / 0.188 | 11 / 0.280 / 0.273 | 7 / 0.523 / 0.714 | 12 / 0.696 / 0.750 | 7 / 0.924 / 1.000 |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 7 / 0.551 / 0.714 | 23 / 0.707 / 0.739 | 23 / 0.896 / 0.870 |
| series / extra_sd / directional | 14 / 0.130 / 0.143 | 13 / 0.290 / 0.308 | 8 / 0.529 / 0.625 | 12 / 0.693 / 0.833 | 6 / 0.921 / 1.000 |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 8 / 0.551 / 0.625 | 25 / 0.702 / 0.760 | 20 / 0.886 / 0.900 |
| series / league_shrink / directional | 14 / 0.130 / 0.143 | 13 / 0.290 / 0.308 | 8 / 0.529 / 0.625 | 12 / 0.693 / 0.833 | 6 / 0.921 / 1.000 |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 8 / 0.551 / 0.625 | 25 / 0.702 / 0.760 | 20 / 0.886 / 0.900 |
| series / recency / directional | 14 / 0.136 / 0.143 | 12 / 0.284 / 0.250 | 9 / 0.516 / 0.667 | 12 / 0.693 / 0.833 | 6 / 0.917 / 1.000 |
| series / recency / favourite | 0 / — / — | 0 / — / — | 9 / 0.556 / 0.556 | 24 / 0.704 / 0.792 | 20 / 0.880 / 0.900 |
| games / baseline / directional | 12 / 0.166 / 0.250 | 50 / 0.311 / 0.300 | 50 / 0.498 / 0.540 | 66 / 0.695 / 0.621 | 18 / 0.846 / 0.833 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 50 / 0.561 / 0.600 | 116 / 0.693 / 0.655 | 30 / 0.841 / 0.800 |
| games / series_slope / directional | 12 / 0.166 / 0.250 | 50 / 0.311 / 0.300 | 50 / 0.498 / 0.540 | 66 / 0.695 / 0.621 | 18 / 0.846 / 0.833 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 50 / 0.561 / 0.600 | 116 / 0.693 / 0.655 | 30 / 0.841 / 0.800 |
| games / extra_sd / directional | 12 / 0.166 / 0.250 | 50 / 0.311 / 0.300 | 50 / 0.498 / 0.540 | 66 / 0.695 / 0.621 | 18 / 0.846 / 0.833 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 50 / 0.561 / 0.600 | 116 / 0.693 / 0.655 | 30 / 0.841 / 0.800 |
| games / league_shrink / directional | 12 / 0.166 / 0.250 | 50 / 0.311 / 0.300 | 50 / 0.498 / 0.540 | 66 / 0.695 / 0.621 | 18 / 0.846 / 0.833 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 50 / 0.561 / 0.600 | 116 / 0.693 / 0.655 | 30 / 0.841 / 0.800 |
| games / recency / directional | 4 / 0.166 / 0.250 | 48 / 0.301 / 0.333 | 61 / 0.491 / 0.475 | 71 / 0.691 / 0.620 | 12 / 0.840 / 0.917 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 61 / 0.560 / 0.639 | 119 / 0.695 / 0.639 | 16 / 0.839 / 0.875 |

### 2026

| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |
|---|---|---|---|---|---|
| series / baseline / directional | 13 / 0.105 / 0.154 | 12 / 0.292 / 0.250 | 10 / 0.507 / 0.600 | 18 / 0.701 / 0.389 | 12 / 0.884 / 0.667 |
| series / baseline / favourite | 0 / — / — | 0 / — / — | 10 / 0.560 / 0.400 | 30 / 0.704 / 0.533 | 25 / 0.889 / 0.760 |
| series / series_slope / directional | 17 / 0.095 / 0.235 | 9 / 0.302 / 0.111 | 8 / 0.511 / 0.625 | 15 / 0.709 / 0.333 | 16 / 0.896 / 0.688 |
| series / series_slope / favourite | 0 / — / — | 0 / — / — | 8 / 0.564 / 0.250 | 24 / 0.705 / 0.542 | 33 / 0.901 / 0.727 |
| series / extra_sd / directional | 13 / 0.105 / 0.154 | 12 / 0.292 / 0.250 | 10 / 0.507 / 0.600 | 18 / 0.701 / 0.389 | 12 / 0.884 / 0.667 |
| series / extra_sd / favourite | 0 / — / — | 0 / — / — | 10 / 0.560 / 0.400 | 30 / 0.704 / 0.533 | 25 / 0.889 / 0.760 |
| series / league_shrink / directional | 13 / 0.105 / 0.154 | 12 / 0.292 / 0.250 | 10 / 0.507 / 0.600 | 18 / 0.701 / 0.389 | 12 / 0.884 / 0.667 |
| series / league_shrink / favourite | 0 / — / — | 0 / — / — | 10 / 0.560 / 0.400 | 30 / 0.704 / 0.533 | 25 / 0.889 / 0.760 |
| series / recency / directional | 13 / 0.105 / 0.154 | 12 / 0.292 / 0.250 | 10 / 0.507 / 0.600 | 18 / 0.701 / 0.389 | 12 / 0.884 / 0.667 |
| series / recency / favourite | 0 / — / — | 0 / — / — | 10 / 0.560 / 0.400 | 30 / 0.704 / 0.533 | 25 / 0.889 / 0.760 |
| games / baseline / directional | 4 / 0.150 / 0.000 | 51 / 0.314 / 0.431 | 74 / 0.500 / 0.541 | 80 / 0.692 / 0.713 | 17 / 0.847 / 0.941 |
| games / baseline / favourite | 0 / — / — | 0 / — / — | 74 / 0.549 / 0.432 | 131 / 0.690 / 0.656 | 21 / 0.847 / 0.952 |
| games / series_slope / directional | 4 / 0.150 / 0.000 | 51 / 0.314 / 0.431 | 74 / 0.500 / 0.541 | 80 / 0.692 / 0.713 | 17 / 0.847 / 0.941 |
| games / series_slope / favourite | 0 / — / — | 0 / — / — | 74 / 0.549 / 0.432 | 131 / 0.690 / 0.656 | 21 / 0.847 / 0.952 |
| games / extra_sd / directional | 4 / 0.150 / 0.000 | 51 / 0.314 / 0.431 | 74 / 0.500 / 0.541 | 80 / 0.692 / 0.713 | 17 / 0.847 / 0.941 |
| games / extra_sd / favourite | 0 / — / — | 0 / — / — | 74 / 0.549 / 0.432 | 131 / 0.690 / 0.656 | 21 / 0.847 / 0.952 |
| games / league_shrink / directional | 4 / 0.150 / 0.000 | 51 / 0.314 / 0.431 | 74 / 0.500 / 0.541 | 80 / 0.692 / 0.713 | 17 / 0.847 / 0.941 |
| games / league_shrink / favourite | 0 / — / — | 0 / — / — | 74 / 0.549 / 0.432 | 131 / 0.690 / 0.656 | 21 / 0.847 / 0.952 |
| games / recency / directional | 4 / 0.150 / 0.000 | 51 / 0.314 / 0.431 | 74 / 0.500 / 0.541 | 80 / 0.692 / 0.713 | 17 / 0.847 / 0.941 |
| games / recency / favourite | 0 / — / — | 0 / — / — | 74 / 0.549 / 0.432 | 131 / 0.690 / 0.656 | 21 / 0.847 / 0.952 |

## Limits and reproduction

Retrospective snapshot, partial 2026, bootstrap conditional on fitted models; repeated teams/events may remain dependent across series. Larger constant noise is the only candidate-2 form tested. No raw odds or network required.

The four 95% intervals are unadjusted; Bonferroni 98.75% intervals are provided in JSON. Calibration slopes are diagnostics fitted on held-out observations, never deployment parameters. Game forecasts update after previous games; series forecasts use the first game's ratings. Within-series clustering is respected for game intervals. Event and repeated-team dependence, parameter uncertainty, and selection among calibrations can make intervals optimistic. Inner hyperparameter holdouts are conditional on the outer training fit's base ratings and game calibration; the base model is not re-tuned inside each inner split. All of these inputs still precede the outer test year. The fitted series slope is bounded to [0,3]; no optimum reaches a bound. The missing historical cache required 36-point base re-tunes in every fold; unrelated player/MOV/roster variants were not refitted.

Runtime: 3.38 minutes. Reproduce offline: `.venv/Scripts/python -m lolworlds.calibration --snapshot 2026-10-31`.

Verification: 286 tests passed (54.50s), including future-data invariance, exact rolling baseline identity, and exact default-output equality on the original and latest snapshots. Production/default-artifact SHA-256 hashes match before and after; all seven fold cutoff audits report zero violations. Original 80-series market/model losses reproduced to 1e-10.

Recover the original market subset, if its offline cache is available: `.venv/Scripts/python -m lolworlds.calibration_diagnostics --odds-dir <cached-data/odds>`.
