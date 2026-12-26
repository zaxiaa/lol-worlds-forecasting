# Worlds tournament backtest: 2023-2025

Snapshot: `2026-10-29`. 20,000 simulations per fitted model, checkpoint and year; base seed 2026. Uniform probabilities are exact.

## Protocol

Each year independently re-tunes RegionElo and plain Elo (k_league=0), fits logistic calibration, and selects series extra_sd using cross-league games from the preceding two calendar years. All tuning inputs, league membership, calibration, noise selection and rating updates are strictly before the first Swiss series. Ratings start in 2019 and remain frozen at that cutoff for both checkpoints. No cached 2026 backtest parameters are used.

Pre-Swiss simulates the full event with the existing QF seeding assumption, no announced pairings, and no round-1 seed pools. Pre-knockout conditions on the complete Swiss and actual bracket, without updating ratings. Uniform gives every team stage probabilities 1/2, 1/4, 1/8, 1/16 before Swiss; after Swiss it gives each qualifier 1, 1/2, 1/4, 1/8 and each eliminated team zero. Both Elo variants use team_sd = league_sd = extra_sd / 2 (cross-league gap variance = extra_sd**2).

Log-loss uses natural logs and clips realized-outcome probabilities below 1e-6; correct certain outcomes score zero. Brier is mean squared error. RPS uses ordered categories Swiss exit, QF loss, SF loss, runner-up, champion and divides the sum of cumulative squared errors by four. For these nested events it equals the mean of the four stage Brier scores. Lower is better for all metrics. Per-year scores include all 16 teams; pooled scores include all 48 team-tournament observations. Pre-knockout reach-knockouts scores are zero because qualification is already known.

## Reconstruction and cutoff audit

All years pass the 16-team, 33-Swiss-series and seven-knockout-series checks. Every active team plays once per round against an equal record, with the expected Bo1/Bo3 score. Final records are two 3-0, three 3-1, three 3-2, two 0-3, three 1-3 and three 2-3. QF order is recovered by tracing QF winners into the actual SF pairings; only the resulting draw, never knockout results, reaches the simulator.

| Year | Exclusive Swiss cutoff (UTC) | Latest model game (UTC) | Training games | Validation years | Intl games / series |
|---|---|---|---:|---|---:|
| 2023 | 2023-10-19T05:00:00 | 2023-10-18T19:32:35 | 53308 | 2021, 2022 | 382 / 22 |
| 2024 | 2024-10-03T12:00:00 | 2024-10-02T19:10:52 | 63101 | 2022, 2023 | 344 / 60 |
| 2025 | 2025-10-15T05:00:00 | 2025-10-14T11:19:25 | 73707 | 2023, 2024 | 336 / 105 |

The JSON records every mapped team ID and region, identity evidence, every series by round, bracket order, all parameter candidates, cutoff audits and training-ID hashes, team probabilities and actual placements. Riot game IDs are joined with blue/red orientation using only pre-cutoff games. LNG uses older matches in 2023/2024; Weibo 2023 uses an unambiguous pre-cutoff exact ChainCC name. The repository's region aliases apply: PCS -> LCP, LTA N -> LCS, LTA S -> CBLOL.

| Year | Model | k | k_league | side | regress | Calibration a / b | extra_sd |
|---|---|---:|---:|---:|---:|---:|---:|
| 2023 | region_elo | 12 | 48 | 30 | 0.75 | -0.0309 / 1.0289 | 0 |
| 2023 | plain_elo | 24 | 0 | 30 | 0.25 | -0.0231 / 0.9294 | 200 |
| 2024 | region_elo | 12 | 48 | 30 | 0.75 | -0.0024 / 1.0277 | 150 |
| 2024 | plain_elo | 24 | 0 | 30 | 0.25 | -0.0063 / 0.6447 | 300 |
| 2025 | region_elo | 12 | 16 | 30 | 0.75 | -0.0550 / 0.9193 | 100 |
| 2025 | plain_elo | 12 | 0 | 30 | 0.75 | 0.0496 / 0.3755 | 300 |

## Pre-swiss scores

Each stage cell is **log-loss / Brier**.

| Year | Model | Reach knockouts | Reach semis | Reach final | Champion | RPS |
|---|---|---:|---:|---:|---:|---:|
| 2023 | region_elo | 0.4248 / 0.1107 | 0.3303 / 0.1129 | 0.4987 / 0.1506 | 0.5060 / 0.0853 | 0.1149 |
| 2023 | plain_elo | 0.5626 / 0.1907 | 0.5269 / 0.1776 | 0.4583 / 0.1316 | 0.2827 / 0.0662 | 0.1415 |
| 2023 | uniform | 0.6931 / 0.2500 | 0.5623 / 0.1875 | 0.3768 / 0.1094 | 0.2338 / 0.0586 | 0.1514 |
| 2024 | region_elo | 0.4632 / 0.1532 | 0.4088 / 0.1393 | 0.3230 / 0.1173 | 0.2457 / 0.0721 | 0.1205 |
| 2024 | plain_elo | 0.6909 / 0.2491 | 0.5656 / 0.1835 | 0.3926 / 0.1120 | 0.3061 / 0.0659 | 0.1526 |
| 2024 | uniform | 0.6931 / 0.2500 | 0.5623 / 0.1875 | 0.3768 / 0.1094 | 0.2338 / 0.0586 | 0.1514 |
| 2025 | region_elo | 0.3802 / 0.1181 | 0.3388 / 0.1114 | 0.3274 / 0.1122 | 0.1819 / 0.0602 | 0.1005 |
| 2025 | plain_elo | 0.6323 / 0.2198 | 0.5366 / 0.1765 | 0.4040 / 0.1150 | 0.2260 / 0.0581 | 0.1423 |
| 2025 | uniform | 0.6931 / 0.2500 | 0.5623 / 0.1875 | 0.3768 / 0.1094 | 0.2338 / 0.0586 | 0.1514 |
| Pooled | region_elo | 0.4228 / 0.1273 | 0.3593 / 0.1212 | 0.3831 / 0.1267 | 0.3112 / 0.0726 | 0.1120 |
| Pooled | plain_elo | 0.6286 / 0.2199 | 0.5431 / 0.1792 | 0.4183 / 0.1195 | 0.2716 / 0.0634 | 0.1455 |
| Pooled | uniform | 0.6931 / 0.2500 | 0.5623 / 0.1875 | 0.3768 / 0.1094 | 0.2338 / 0.0586 | 0.1514 |

## Pre-knockout scores

Each stage cell is **log-loss / Brier**.

| Year | Model | Reach knockouts | Reach semis | Reach final | Champion | RPS |
|---|---|---:|---:|---:|---:|---:|
| 2023 | region_elo | 0.0000 / 0.0000 | 0.3493 / 0.1120 | 0.5357 / 0.1329 | 0.5375 / 0.0842 | 0.0823 |
| 2023 | plain_elo | 0.0000 / 0.0000 | 0.3659 / 0.1344 | 0.3922 / 0.1333 | 0.2593 / 0.0688 | 0.0841 |
| 2023 | uniform | 0.0000 / 0.0000 | 0.3466 / 0.1250 | 0.2812 / 0.0938 | 0.1884 / 0.0547 | 0.0684 |
| 2024 | region_elo | 0.0000 / 0.0000 | 0.3052 / 0.1149 | 0.3669 / 0.1378 | 0.2576 / 0.0763 | 0.0823 |
| 2024 | plain_elo | 0.0000 / 0.0000 | 0.3419 / 0.1235 | 0.3165 / 0.1039 | 0.2639 / 0.0686 | 0.0740 |
| 2024 | uniform | 0.0000 / 0.0000 | 0.3466 / 0.1250 | 0.2812 / 0.0938 | 0.1884 / 0.0547 | 0.0684 |
| 2025 | region_elo | 0.0000 / 0.0000 | 0.1910 / 0.0505 | 0.2856 / 0.0968 | 0.1644 / 0.0553 | 0.0507 |
| 2025 | plain_elo | 0.0000 / 0.0000 | 0.3558 / 0.1294 | 0.3225 / 0.1070 | 0.1880 / 0.0551 | 0.0729 |
| 2025 | uniform | 0.0000 / 0.0000 | 0.3466 / 0.1250 | 0.2812 / 0.0938 | 0.1884 / 0.0547 | 0.0684 |
| Pooled | region_elo | 0.0000 / 0.0000 | 0.2819 / 0.0925 | 0.3961 / 0.1225 | 0.3198 / 0.0720 | 0.0717 |
| Pooled | plain_elo | 0.0000 / 0.0000 | 0.3545 / 0.1291 | 0.3437 / 0.1147 | 0.2371 / 0.0642 | 0.0770 |
| Pooled | uniform | 0.0000 / 0.0000 | 0.3466 / 0.1250 | 0.2812 / 0.0938 | 0.1884 / 0.0547 | 0.0684 |

## QF seeding assumption versus actual draws

QF1/QF2 feed SF1; QF3/QF4 feed SF2. Bracket halves may be mirrored without changing the checks.

| Year | 3-0 opposite halves | Both 3-0 vs 3-2 | Other 3-2 vs 3-1 | 3-1 vs 3-1 | Any same-region QF |
|---|---|---|---|---|---|
| 2023 | Yes | Yes | Yes | Yes | No |
| 2024 | Yes | Yes | Yes | Yes | Yes |
| 2025 | Yes | Yes | Yes | Yes | Yes |

| Year | QF1 | QF2 | QF3 | QF4 |
|---|---|---|---|---|
| 2023 | NRG (3-1) 0-3 Weibo Gaming (3-2) | Gen.G (3-0) 2-3 Bilibili Gaming (3-2) | JD Gaming (3-0) 3-1 KT Rolster (3-2) | LNG Esports (3-1) 0-3 T1 (3-1) |
| 2024 | LNG Esports (3-0) 1-3 Weibo Gaming (3-2) | Hanwha Life Esports (3-1) 1-3 Bilibili Gaming (3-2) | Top Esports (3-1) 0-3 T1 (3-1) | Gen.G (3-0) 3-2 FlyQuest (3-2) |
| 2025 | Gen.G (3-1) 3-1 Hanwha Life Esports (3-1) | KT Rolster (3-0) 3-0 CTBC Flying Oyster (3-2) | G2 Esports (3-1) 1-3 Top Esports (3-2) | Anyone's Legend (3-0) 2-3 T1 (3-2) |

Same-region QFs: 2024 LNG Esports-Weibo Gaming (LPL); 2025 Gen.G-Hanwha Life Esports (LCK). There were none in 2023. The observed 2023 KT Rolster-Dplus Kia rematch (rounds 2 and 5) is retained in the reconstruction. Pre-Swiss simulations retain the existing simulator's no-rematch policy and its fallback when a draw is impossible; they do not fully reproduce the 2023 format.

## Interpretation

RegionElo's pooled pre-Swiss RPS is 0.1120, versus 0.1455 for plain Elo and 0.1514 for uniform; it improves on plain Elo on this placement score, with gains concentrated in predicting qualifiers and semifinalists. Champion predictions are weaker: pre-Swiss champion log-loss is 0.3112, worse than uniform's 0.2338. With the actual QF draw, RegionElo's RPS of 0.0717 is only slightly better than uniform's 0.0684, and champion log-loss remains worse (0.3198 versus 0.1884). The later checkpoint benefits from knowing which teams survived, so its lower RPS is not evidence of better fitted ratings. There are only 3 tournaments, the teams' outcomes within each tournament are dependent, and the champion is T1 in all three: these results cannot establish broad calibration or a statistically reliable ranking of models. The seeding checks support the QF assumption in these observed draws, not a universal rule. Source revisions in the retrospective 2026-10-29 snapshot cannot be ruled out, so this is a strict event-time cutoff backtest, not proof of what an unrevised historical snapshot would have predicted. Monte Carlo also adds sampling error (at 20,000 draws, at most about 0.35 percentage points of standard error for one probability).

## Reproduce

```powershell
.venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot 2026-10-29 -n 20000 --seed 2026
.venv/Scripts/python -m pytest -q tests
```
