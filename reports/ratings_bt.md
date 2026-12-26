# Dynamic Bayesian paired-comparison challenger

## Model and inference

Strength is $s_i(t)=L_{h(i,t)}(t)+d_i(t)$. Independent latent innovations give
$L_l(t+\Delta)\sim N(L_l(t),q_L\Delta)$ and
$d_i(t+\Delta)\sim N(d_i(t),q_T\Delta)$, with elapsed time in days.
At each calendar-year boundary add $v_{L,season}$ and $v_{T,season}$ to the
corresponding innovation variances (including skipped years). Means do not
regress or reset. New league and team effects have independent zero-mean
Gaussian priors with variances $v_{L,0}$ and $v_{T,0}$.

This is the **probit / Thurstone variant** of Bradley-Terry:
$P(y=1\mid s_b,s_r)=\Phi(s_b-s_r+\gamma)$. The latent performance noise variance
is fixed to one, identifying the scale. If the current gap has mean $m$ and
variance $v$, its variance-integrated pre-game probability is exactly
$\Phi((m+\gamma)/\sqrt{1+v})$.

The filter maintains $q(L)\prod_i q(d_i\mid L_{h(i)})$, with a dense league
covariance $S$ and conditional $d_i=a_i+b_i L_{h(i)}+\epsilon_i$,
$\epsilon_i\sim N(0,r_i)$. This preserves team/league covariance; it is not
independent league and team rating noise. The joint strength covariance is
$HSH^T+\operatorname{diag}(r)$, where $H_{i,h(i)}=1+b_i$.

For a result let $u=2y-1$, $z=u(m+\gamma)/\sqrt{1+v}$ and
$\lambda=\phi(z)/\Phi(z)$. Define
$\alpha=u\lambda/\sqrt{1+v}$ and
$\beta=\lambda(\lambda+z)/(1+v)$. If $c=\operatorname{Cov}(x,s_b-s_r)$,
the exact tilted first two moments are $\mu^+=\mu+c\alpha$ and
$\Sigma^+=\Sigma-\beta cc^T$. The posterior is then projected into the
conditional family, retaining the dense league marginal and each participating
team's joint marginal with its home league. Independent random-walk propagation
is projected the same way, preserving each team deviation's marginal moments
and its covariance with its home league. Team diffusion is applied lazily.

This is assumed-density filtering, **not an exact Bayesian posterior**. Projection
discards residual team/team correlations and conditional dependence on other
leagues; uncertainty can consequently be understated. Each observation costs
$O(K^2+T)$ and storage is $O(K^2+T)$ for K leagues and T observed team identities,
without a dense T-by-T filter. The online loop uses numpy and Python's math
functions; vectorized forecast CDFs use the already installed SciPy.

`run(g)` returns pre-game probabilities, strength means/variances and gap
covariance, plus post-update marginal means/variances. `posterior(ids)` supplies
joint strength moments, and `advance_to(date)` adds time uncertainty without
observations. League membership uses only the domestic observations seen so far
(the same LTA/PCS aliases as the data layer); missing IDs use names. Twelve
source games with the same ID on both sides carry no strength evidence.

## Tuning and evaluation protocol

All games from 2019 onward inform sequential states, but hyperparameters are
selected **only by 2022-24 cross-league game log-loss**. The tuner physically
removes 2025-26 rows before preparing identities or running candidates. The
search is fixed in advance: seed 2026, the default plus 24 log-uniform candidates,
then two coordinate passes (factors 2.0 and 1.4, including side refinements).
The full candidate table is saved alongside the backtest. No extra noise or
probability recalibration is fitted to BT. Series are not a tuning target.

Game and series cohorts use `cli._split` and `cli._intl_series` unchanged.
Series use only the posterior before game one; their outcome-based best-of
inference, eight-hour grouping and side-neutral assumptions match the champion.
The shared gap is integrated with 40-node Gauss-Hermite quadrature **outside**
the best-of calculation. The frozen Elo params, calibration and extra_sd are
replayed; its test log-loss must match the existing report to 1e-10.
Test-period outcomes update later online states, as in Elo, but never tune
hyperparameters. These are snapshot-based retrospective evaluations, not a
claim to have archived historical data vintages.

## Tuned hyperparameters

| Parameter | Value |
|---|---:|
| team_process_var | 0.0002 |
| league_process_var | 6.77297381e-05 |
| team_prior_var | 2 |
| league_prior_var | 3 |
| team_season_var | 0.0178690769 |
| league_season_var | 0.0588808247 |
| side | 0.0514458528 |

All variances are in squared probit units; process rates are per day. Side is in probit units. Validation game log-loss: 0.569901 on 529 games. Full walk-forward: 83,897 games in 14.42 seconds on this machine.

## Held-out 2025-26 head-to-head

| Test set | Model | n | Log-loss | Brier | Accuracy |
|---|---|---:|---:|---:|---:|
| Games | RegionElo, calibrated | 417 | 0.638777 | 0.224790 | 62.350% |
| Games | Dynamic BT | 417 | 0.641269 | 0.224427 | 62.110% |
| Bo3/Bo5 series | RegionElo + fitted noise | 116 | 0.638094 | 0.220081 | 64.655% |
| Bo3/Bo5 series | Dynamic BT posterior | 116 | 0.656839 | 0.222275 | 64.655% |

| Year | Games n | BT game LL | Elo game LL | Series n | BT series LL | Elo series LL |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 196 | 0.660114 | 0.651731 | 53 | 0.524634 | 0.492946 |
| 2026 | 221 | 0.624555 | 0.627289 | 63 | 0.768059 | 0.760203 |

## Reliability (equal-width bins)

Empty bins are omitted here and retained with null rates in JSON.

### Games: RegionElo, calibrated

| Bin | n | Mean prediction | Observed win rate |
|---|---:|---:|---:|
| 0.0-0.1 | 3 | 0.0811 | 0.0000 |
| 0.1-0.2 | 20 | 0.1663 | 0.2500 |
| 0.2-0.3 | 45 | 0.2424 | 0.4222 |
| 0.3-0.4 | 41 | 0.3440 | 0.3659 |
| 0.4-0.5 | 55 | 0.4478 | 0.5455 |
| 0.5-0.6 | 75 | 0.5566 | 0.5333 |
| 0.6-0.7 | 63 | 0.6451 | 0.5397 |
| 0.7-0.8 | 60 | 0.7517 | 0.8000 |
| 0.8-0.9 | 43 | 0.8451 | 0.7442 |
| 0.9-1.0 | 12 | 0.9299 | 0.9167 |

### Games: Dynamic BT

| Bin | n | Mean prediction | Observed win rate |
|---|---:|---:|---:|
| 0.0-0.1 | 6 | 0.0617 | 0.1667 |
| 0.1-0.2 | 27 | 0.1544 | 0.2222 |
| 0.2-0.3 | 51 | 0.2584 | 0.4314 |
| 0.3-0.4 | 46 | 0.3492 | 0.4565 |
| 0.4-0.5 | 47 | 0.4569 | 0.5532 |
| 0.5-0.6 | 67 | 0.5469 | 0.5075 |
| 0.6-0.7 | 57 | 0.6502 | 0.5965 |
| 0.7-0.8 | 59 | 0.7517 | 0.7288 |
| 0.8-0.9 | 35 | 0.8439 | 0.7714 |
| 0.9-1.0 | 22 | 0.9273 | 0.9091 |

### Bo3/Bo5 series: RegionElo + fitted noise

| Bin | n | Mean prediction | Observed win rate |
|---|---:|---:|---:|
| 0.0-0.1 | 8 | 0.0545 | 0.1250 |
| 0.1-0.2 | 16 | 0.1481 | 0.1875 |
| 0.2-0.3 | 14 | 0.2585 | 0.4286 |
| 0.3-0.4 | 10 | 0.3532 | 0.3000 |
| 0.4-0.5 | 16 | 0.4615 | 0.5000 |
| 0.5-0.6 | 10 | 0.5381 | 0.5000 |
| 0.6-0.7 | 14 | 0.6491 | 0.4286 |
| 0.7-0.8 | 11 | 0.7471 | 0.8182 |
| 0.8-0.9 | 11 | 0.8461 | 0.6364 |
| 0.9-1.0 | 6 | 0.9411 | 0.8333 |

### Bo3/Bo5 series: Dynamic BT posterior

| Bin | n | Mean prediction | Observed win rate |
|---|---:|---:|---:|
| 0.0-0.1 | 16 | 0.0484 | 0.2500 |
| 0.1-0.2 | 14 | 0.1565 | 0.2143 |
| 0.2-0.3 | 13 | 0.2366 | 0.3077 |
| 0.3-0.4 | 6 | 0.3606 | 0.3333 |
| 0.4-0.5 | 7 | 0.4658 | 0.5714 |
| 0.5-0.6 | 13 | 0.5440 | 0.3846 |
| 0.6-0.7 | 11 | 0.6557 | 0.3636 |
| 0.7-0.8 | 11 | 0.7411 | 0.8182 |
| 0.8-0.9 | 12 | 0.8519 | 0.6667 |
| 0.9-1.0 | 13 | 0.9485 | 0.7692 |

## Worlds 2026 recommendation

Keep RegionElo as the Worlds 2026 production forecast. The BT challenger does not improve held-out log-loss on both games and series, so explicit uncertainty alone is not enough reason to replace the champion. The existing default remains unchanged. The test contains only 417 games and 116 series, with dependent games within events and series; differences are descriptive, not proof of superiority. This approximation does not model rosters, Fearless depth, changing strengths within a tournament, or future side selection. Its Gaussian variance is conditional on fixed fitted hyperparameters, not uncertainty about those hyperparameters.

For each BT tournament simulation, one correlated posterior strength vector is drawn and held fixed through Swiss and knockouts. Shared league uncertainty and retained team/league covariance are included; there is no fitted extra_sd and no second integration of game probabilities. The forecast's `rating` column is a posterior mean in native probit units, not Elo points.

## Reproduce (offline, existing venv)

```powershell
.venv/Scripts/python -m lolworlds.cli backtest-bt --snapshot 2026-10-29
.venv/Scripts/python -m lolworlds.cli forecast --model bt --snapshot 2026-10-29 --config config/worlds2026.yaml -n 20000
.venv/Scripts/python -m pytest -q tests
```
