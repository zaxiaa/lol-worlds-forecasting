# Bookmaker closing-line benchmark

Snapshot `2026-10-30T0939`, book `kalshi`, generated 2026-10-30 12:47:25.

> Derived statistics only. Raw prices are stored under `data/odds/` (gitignored) and must not be redistributed (OddsPapi terms).

## Odds coverage and matching

- fixtures in index: 113; with raw odds: 113; with `kalshi`: 113; with a closing line: 113
- matched to ChainCC series: 113/113 (match rate 1.000); outcomes: matched 113
- mean overround 0.0000; median closing staleness 0.21 h

| league | fixtures | matched |
|---|---|---|
| unknown | 113 | 113 |

## Held-out 2025-26 international series

Coverage: 13/117 test items have a closing line (0.111), in 13 series. Model log-loss on the full test set 0.5961, on uncovered items 0.5956.

| forecaster | log-loss | Brier | accuracy | cal. intercept | cal. slope |
|---|---|---|---|---|---|
| model | 0.6001 | 0.2161 | 0.538 | -0.225 | 0.686 |
| market | 0.6528 | 0.2338 | 0.615 | -0.324 | 0.525 |
| market_power | 0.6528 | 0.2338 | 0.615 | -0.324 | 0.525 |
| blend | 0.6235 | 0.2241 | 0.615 | -0.278 | 0.608 |

Paired differences (negative = first forecaster better), 95% series-bootstrap CI:

| comparison | Δ log-loss | CI | Δ Brier | CI |
|---|---|---|---|---|
| model − market | -0.0526 | [-0.1319, +0.0270] | -0.0177 | [-0.0493, +0.0167] |
| blend − market | -0.0293 | [-0.0705, +0.0102] | -0.0097 | [-0.0253, +0.0065] |
| blend − model | +0.0234 | [-0.0165, +0.0615] | +0.0079 | [-0.0102, +0.0240] |
| market_power − market | +0.0000 | [+0.0000, +0.0000] | +0.0000 | [+0.0000, +0.0000] |

Reliability (bins with < 5 items are suppressed):

| bin | model n / pred / actual | market n / pred / actual | blend n / pred / actual |
|---|---|---|---|
| 0.0-0.2 | 4 / n/a / n/a | 5 / 0.153 / 0.200 | 5 / 0.157 / 0.200 |
| 0.2-0.4 | 3 / n/a / n/a | 2 / n/a / n/a | 2 / n/a / n/a |
| 0.4-0.6 | 2 / n/a / n/a | 0 / n/a / n/a | 1 / n/a / n/a |
| 0.6-0.8 | 3 / n/a / n/a | 5 / 0.683 / 0.400 | 4 / n/a / n/a |
| 0.8-1.0 | 1 / n/a / n/a | 1 / n/a / n/a | 1 / n/a / n/a |

## Held-out 2025-26 cross-league games

Coverage: 55/419 test items have a closing line (0.131), in 30 series. Model log-loss on the full test set 0.6248, on uncovered items 0.6232.

| forecaster | log-loss | Brier | accuracy | cal. intercept | cal. slope |
|---|---|---|---|---|---|
| model | 0.6356 | 0.2256 | 0.564 | 0.070 | 0.723 |
| market | 0.6520 | 0.2315 | 0.582 | 0.254 | 0.740 |
| market_power | 0.6520 | 0.2315 | 0.582 | 0.254 | 0.740 |
| blend | 0.6381 | 0.2263 | 0.564 | 0.161 | 0.766 |

Paired differences (negative = first forecaster better), 95% series-bootstrap CI:

| comparison | Δ log-loss | CI | Δ Brier | CI |
|---|---|---|---|---|
| model − market | -0.0164 | [-0.0792, +0.0469] | -0.0058 | [-0.0341, +0.0223] |
| blend − market | -0.0140 | [-0.0462, +0.0179] | -0.0052 | [-0.0196, +0.0090] |
| blend − model | +0.0025 | [-0.0293, +0.0330] | +0.0006 | [-0.0135, +0.0145] |
| market_power − market | +0.0000 | [+0.0000, +0.0000] | +0.0000 | [+0.0000, +0.0000] |

Reliability (bins with < 5 items are suppressed):

| bin | model n / pred / actual | market n / pred / actual | blend n / pred / actual |
|---|---|---|---|
| 0.0-0.2 | 4 / n/a / n/a | 4 / n/a / n/a | 3 / n/a / n/a |
| 0.2-0.4 | 10 / 0.268 / 0.300 | 21 / 0.316 / 0.381 | 14 / 0.287 / 0.429 |
| 0.4-0.6 | 19 / 0.502 / 0.579 | 7 / 0.472 / 0.714 | 14 / 0.456 / 0.571 |
| 0.6-0.8 | 11 / 0.696 / 0.364 | 20 / 0.679 / 0.600 | 21 / 0.702 / 0.571 |
| 0.8-1.0 | 11 / 0.829 / 1.000 | 3 / n/a / n/a | 3 / n/a / n/a |

## Method

- **closing_line**: per outcome, last snapshot strictly before the scheduled start
- **devig**: proportional (headline); power as sensitivity (market_power)
- **blend**: linear pool, 0.5 * model + 0.5 * proportional market
- **games**: series closing probability inverted to a per-game probability via p_series (iid games)
- **bootstrap**: paired, resampling whole series, 2000 draws, seed 20261030
- **matching**: date +-1 day, fuzzy team names, best-of when the fixture states it; never results
- Proportional de-vigging is the headline because it is the standard, assumption-light choice; the power method shades longshots more (favourite-longshot bias) and is shown as `market_power`.
- Game-level market probabilities are pre-series; the model's in-series games use ratings updated by earlier games of the series.
