# Bookmaker closing-line benchmark

Snapshot `2026-10-30T0939`, book `polymarket`, generated 2026-10-30 12:47:18.

> Derived statistics only. Raw prices are stored under `data/odds/` (gitignored) and must not be redistributed (OddsPapi terms).

## Odds coverage and matching

- fixtures in index: 1086; with raw odds: 1086; with `polymarket`: 1086; with a closing line: 1086
- matched to ChainCC series: 1086/1086 (match rate 1.000); outcomes: matched 1086
- mean overround 0.0000; median closing staleness 0.12 h

| league | fixtures | matched |
|---|---|---|
| unknown | 1086 | 1086 |

## Held-out 2025-26 international series

Coverage: 80/117 test items have a closing line (0.684), in 80 series. Model log-loss on the full test set 0.5961, on uncovered items 0.5052.

| forecaster | log-loss | Brier | accuracy | cal. intercept | cal. slope |
|---|---|---|---|---|---|
| model | 0.6381 | 0.2225 | 0.625 | -0.425 | 0.594 |
| market | 0.6122 | 0.2080 | 0.662 | -0.487 | 0.626 |
| market_power | 0.6122 | 0.2080 | 0.662 | -0.487 | 0.626 |
| blend | 0.6152 | 0.2125 | 0.662 | -0.452 | 0.647 |

Paired differences (negative = first forecaster better), 95% series-bootstrap CI:

| comparison | Δ log-loss | CI | Δ Brier | CI |
|---|---|---|---|---|
| model − market | +0.0258 | [-0.0382, +0.0869] | +0.0145 | [-0.0074, +0.0376] |
| blend − market | +0.0030 | [-0.0337, +0.0350] | +0.0045 | [-0.0056, +0.0153] |
| blend − model | -0.0229 | [-0.0550, +0.0061] | -0.0100 | [-0.0227, +0.0013] |
| market_power − market | +0.0000 | [+0.0000, +0.0000] | +0.0000 | [+0.0000, +0.0000] |

Reliability (bins with < 5 items are suppressed):

| bin | model n / pred / actual | market n / pred / actual | blend n / pred / actual |
|---|---|---|---|
| 0.0-0.2 | 18 / 0.116 / 0.111 | 20 / 0.109 / 0.150 | 18 / 0.110 / 0.167 |
| 0.2-0.4 | 17 / 0.297 / 0.353 | 16 / 0.282 / 0.250 | 18 / 0.292 / 0.278 |
| 0.4-0.6 | 12 / 0.504 / 0.417 | 9 / 0.507 / 0.333 | 11 / 0.535 / 0.455 |
| 0.6-0.8 | 22 / 0.713 / 0.545 | 17 / 0.698 / 0.529 | 20 / 0.711 / 0.500 |
| 0.8-1.0 | 11 / 0.897 / 0.636 | 18 / 0.899 / 0.722 | 13 / 0.898 / 0.692 |

## Held-out 2025-26 cross-league games

Coverage: 284/419 test items have a closing line (0.678), in 124 series. Model log-loss on the full test set 0.6248, on uncovered items 0.6828.

| forecaster | log-loss | Brier | accuracy | cal. intercept | cal. slope |
|---|---|---|---|---|---|
| model | 0.5973 | 0.2083 | 0.634 | 0.111 | 0.862 |
| market | 0.6018 | 0.2084 | 0.655 | 0.265 | 0.926 |
| market_power | 0.6018 | 0.2084 | 0.655 | 0.265 | 0.926 |
| blend | 0.5937 | 0.2061 | 0.648 | 0.181 | 0.945 |

Paired differences (negative = first forecaster better), 95% series-bootstrap CI:

| comparison | Δ log-loss | CI | Δ Brier | CI |
|---|---|---|---|---|
| model − market | -0.0045 | [-0.0326, +0.0198] | -0.0001 | [-0.0117, +0.0104] |
| blend − market | -0.0081 | [-0.0227, +0.0043] | -0.0022 | [-0.0082, +0.0030] |
| blend − model | -0.0035 | [-0.0161, +0.0101] | -0.0021 | [-0.0075, +0.0038] |
| market_power − market | +0.0000 | [+0.0000, +0.0000] | +0.0000 | [+0.0000, +0.0000] |

Reliability (bins with < 5 items are suppressed):

| bin | model n / pred / actual | market n / pred / actual | blend n / pred / actual |
|---|---|---|---|
| 0.0-0.2 | 22 / 0.155 / 0.182 | 25 / 0.165 / 0.280 | 17 / 0.150 / 0.118 |
| 0.2-0.4 | 55 / 0.308 / 0.400 | 75 / 0.312 / 0.387 | 70 / 0.306 / 0.414 |
| 0.4-0.6 | 75 / 0.496 / 0.507 | 66 / 0.503 / 0.576 | 69 / 0.494 / 0.536 |
| 0.6-0.8 | 82 / 0.701 / 0.659 | 80 / 0.687 / 0.675 | 89 / 0.691 / 0.674 |
| 0.8-1.0 | 50 / 0.861 / 0.900 | 38 / 0.845 / 0.921 | 39 / 0.856 / 0.897 |

## Method

- **closing_line**: per outcome, last snapshot strictly before the scheduled start
- **devig**: proportional (headline); power as sensitivity (market_power)
- **blend**: linear pool, 0.5 * model + 0.5 * proportional market
- **games**: series closing probability inverted to a per-game probability via p_series (iid games)
- **bootstrap**: paired, resampling whole series, 2000 draws, seed 20261030
- **matching**: date +-1 day, fuzzy team names, best-of when the fixture states it; never results
- Proportional de-vigging is the headline because it is the standard, assumption-light choice; the power method shades longshots more (favourite-longshot bias) and is shown as `market_power`.
- Game-level market probabilities are pre-series; the model's in-series games use ratings updated by earlier games of the series.
