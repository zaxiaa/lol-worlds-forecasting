# Margin-of-victory and player-based Elo

## Method

MOV uses a bounded blended post-game label:

$$y^*=(1-w)y+w\,\operatorname{sigmoid}(\mathrm{golddiffat15_b}/s),\qquad d=y^*-p.$$

The team and international league steps use the same error d. With w=0 the
original update arithmetic is preserved exactly. Missing, invalid or infinite
gold leads use the binary result. A fixed 15-minute observation avoids the
game-duration effect of final gold totals; `load_team_rows` also has `totalgold`,
`kills` and `teamkills`, but these were not searched. Gold15 is a mid-game
dominance proxy, not the final winning margin: a comeback win receives a
smaller update and can receive a negative update if its blended target is below
its pre-game probability.

This is the blended-target alternative, rather than a win-step multiplier:
the target is bounded, the sigmoid saturates at extreme margins, and subtracting
the pre-game p accounts for the favorite's expectation. There is no unbounded
bonus for a favorite's large lead and no additional autocorrelation parameter.
It does not assert that the sigmoid is a separately calibrated margin forecast.
Targets are consumed only after storing that game's prediction. Current or
future margins never enter a pre-game strength.

For players, let alpha=`player_share`. Strength is league rating + team offset
+ the mean of the current five starters' player offsets. Each known starter
receives alpha*k*d and the team receives (1-alpha)*k*d. Thus a stable starting
five retains the original total k*d step instead of increasing its learning
rate. Player offsets are keyed by player name and follow transfers, including
across regions; no league rating is carried by the player. Unseen players start
at zero. Team and player offsets use the existing annual `regress`, once at
their first appearance in a new year. With no complete starting five, that
appearance uses team-only strength and a full team step. Future forecasts use
the last observed complete starting five (unless the last appearance lacked
one). Player names are the source's identities; renamed or colliding names
are not resolved. No role or individual performance statistics are introduced.

Both `mov_weight` and `player_share` default to zero; `mov_scale=3000` is inert
while MOV is off. `roster_shrink=0` and the older `player_carry=False` are retained.
Only true international events with distinct known home leagues update league
ratings. Home-league assignment remains the modal domestic league observed so
far that year, with the previous membership retained until domestic evidence.

## Protocol fixed before test evaluation

History starts in 2019. Selection minimizes raw cross-league game log-loss on
2022-24 (`cli._split`, n=529). Every search uses the existing joint grid:
`k=[12,16,24]`, `k_league=[16,32,48,64]`, `side=[30]`,
`regress=[0.25,0.5,0.75]`. The MOV grid adds w in {0,.25,.5} and gold scale in
{1500,3000}; the duplicate scale at w=0 is evaluated once (180 candidates).
Then player_share in {0,.25,.5,.75} is searched jointly with all existing
parameters (144 candidates per parent). MOV settings remain fixed at the
parent's validation-selected values. No refinements were made after test scores.

Tuning physically removes every row after 2024. Both player searches (on the
baseline and on validation-selected MOV) and all logistic calibration/noise
choices are frozen before evaluating any candidate on 2025-26. After the MOV
gate, only the corresponding frozen player branch is evaluated. This avoids
using the MOV test verdict to guide a later hyperparameter search. Calibration
uses only the 2022-24 cross-league predictions; extra_sd is selected on 2022-24
international series from {0,50,100,150,200,250,300}, exactly as `fit_model`.

The three held-out definitions are unchanged: calibrated cross-league games,
international Bo3/Bo5 series with validation-selected extra noise, and all games
using raw probabilities. Series use `_intl_series` and the pre-game-one rating
gap; `_series_prob` uses the original 4,000 draws and seed zero. Test outcomes
and margins may update later test-period states in this online evaluation;
they never choose parameters or calibration. This uses the fixed retrospective
snapshot, not archived historical data vintages.

Adoption requires lower calibrated cross-league game log-loss, lower
international series log-loss, and a paired **game-level** bootstrap 95% CI for
the log-loss gain whose lower endpoint is strictly positive. Player adoption
is tested incrementally against the MOV configuration that passed the gate,
or baseline if MOV did not pass. The report also compares players to baseline.
Positive gain means before minus after; lower log-loss is better.

Bootstrap intervals are paired IID percentile intervals with 10,000 draws,
seed 20261030. The same resampled indices score both models. Games are sampled
as individual games, as requested; series as whole series. These intervals do
not account for dependence within series/events, parameter-selection
uncertainty, or multiplicity across the two sequential gates. Individual
before/after intervals and paired gain intervals are included in JSON.

Snapshot: `2026-10-29`. Validation search took 869.8 seconds; 64,021 training-history games.

## Frozen tuned values

| Configuration | k | k_league | side | regress | mov_weight | mov_scale | player_share | calibration a | calibration b | extra_sd | Validation raw LL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 12 | 32 | 30 | 0.75 | 0 | 3000 | 0 | -0.027024297 | 0.949258231 | 150 | 0.572122 |
| mov | 12 | 48 | 30 | 0.75 | 0.5 | 1500 | 0 | -0.066438832 | 1.247919188 | 100 | 0.563650 |
| players_on_baseline | 12 | 32 | 30 | 0.75 | 0 | 3000 | 0.75 | -0.025996370 | 0.957669959 | 150 | 0.570334 |
| players_on_mov | 12 | 48 | 30 | 0.75 | 0.5 | 1500 | 0.75 | -0.064723467 | 1.256284725 | 100 | 0.562611 |

The evaluated player branch is `players_on_baseline`. The other branch was frozen for the conditional protocol and was not scored on held-out data.

## Held-out 2025-26 log-loss

| Test set | n | Baseline | MOV | MOV gain [95% CI] | Players | Player gain vs baseline [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Cross-league games, calibrated | 417 | 0.626910 | 0.623064 | +0.003846 [-0.006691, +0.014364] | 0.626266 | +0.000644 [-0.001296, +0.002496] |
| International series, extra noise | 116 | 0.599970 | 0.595703 | +0.004267 [-0.019384, +0.028805] | 0.596410 | +0.003559 [-0.002997, +0.010150] |
| All games, raw | 19876 | 0.649388 | 0.654321 | -0.004933 [-0.005883, -0.003995] | 0.650567 | -0.001179 [-0.001980, -0.000362] |

## Paired intervals and absolute intervals

| Change | Cohort | Before [95% CI] | After [95% CI] | Gain [95% CI] |
|---|---|---:|---:|---:|
| mov | Cross-league games, calibrated | 0.626910 [0.583602, 0.669746] | 0.623064 [0.584666, 0.662573] | +0.003846 [-0.006691, +0.014364] |
| mov | International series, extra noise | 0.599970 [0.502492, 0.705913] | 0.595703 [0.506486, 0.691473] | +0.004267 [-0.019384, +0.028805] |
| mov | All games, raw | 0.649388 [0.646150, 0.652631] | 0.654321 [0.651702, 0.656952] | -0.004933 [-0.005883, -0.003995] |
| players | Cross-league games, calibrated | 0.626910 [0.583602, 0.669746] | 0.626266 [0.582999, 0.669170] | +0.000644 [-0.001296, +0.002496] |
| players | International series, extra noise | 0.599970 [0.502492, 0.705913] | 0.596410 [0.501220, 0.700117] | +0.003559 [-0.002997, +0.010150] |
| players | All games, raw | 0.649388 [0.646150, 0.652631] | 0.650567 [0.647567, 0.653587] | -0.001179 [-0.001980, -0.000362] |

## Decision

**MOV: null; opt-in only.** Cross-league game gain +0.003846 [-0.006691, +0.014364]; series gain +0.004267 [-0.019384, +0.028805]. Failed conditions: the paired game-level gain CI must exclude zero in the positive direction.

**Player ratings: null; opt-in only.** Cross-league game gain +0.000644 [-0.001296, +0.002496]; series gain +0.003559 [-0.002997, +0.010150]. Failed conditions: the paired game-level gain CI must exclude zero in the positive direction.

Both candidates improve international point estimates, but both game-gain intervals include zero. Both also worsen all-game raw log-loss, with negative all-game gain intervals. The required evidence for adoption is absent; there is no test-driven retuning.

No change was adopted. The production backtest and forecast files remain byte-for-byte unchanged and were not regenerated. Title odds change: 0 percentage points for every team.

## Verification

.venv/Scripts/python -m pytest -q tests -p no:cacheprovider: 153 passed.

The off model reproduces all 83,897 original pre-game probabilities byte for byte (SHA256 6be6d77e9d579c0f8b7ab172ba544cb5778fede6c8f386850596fabfa7256ace). Synthetic causality, transfer, missing-data, regression and tuning-cutoff tests pass.

All three baseline point estimates match reports/backtest_2026-10-29.json exactly. For both evaluated candidates, every test point estimate, fitted calibration coefficient and extra_sd exactly matches cli.fit_model(params=...).

The existing backtest JSON and both forecast files were verified byte-for-byte unchanged.

## Reproduce offline

```powershell
.venv/Scripts/python -m lolworlds.cli backtest-mov --snapshot 2026-10-29 --tune-only
.venv/Scripts/python -m lolworlds.cli backtest-mov --snapshot 2026-10-29
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```

The first command writes a validation-only artifact; the second consumes it. To rerun selection, use --tune-only. Neither command writes under data/. Explicit opt-in API: `Params(mov_weight=..., mov_scale=..., player_share=...)`; `cli.fit_model(snapshot, params=...)` automatically loads lineups for player ratings.
