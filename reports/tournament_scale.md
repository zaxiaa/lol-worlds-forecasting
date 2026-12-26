# Tournament uncertainty calibration: Worlds 2023–2025

Offline snapshot `2026-10-29`. Grid: 1, 1.25, 1.5, 2, 2.5, 3.

## Method

One multiplier, `tournament_scale >= 1`, sets `team_sd = league_sd = tournament_scale * extra_sd / 2`. Scale 1 preserves the original simulator arithmetic and random-number sequence. The same simulator parameter is available to historical backtests and the RegionElo forecast; BT's posterior path is unchanged.

For each year, call the existing `fit_before_cutoff` once: re-tune ratings, fit calibration and select series noise using strictly pre-Swiss games. Reuse that frozen model for every scale and both checkpoints. Pre-knockout conditions on Swiss results and the actual bracket without rating updates. See `tournament_backtest.md` for reconstruction, cutoff and format details; the JSON includes the full fit audits.

Selection uses 10,000 simulations per year, scale and checkpoint. For held-out year Y, remove Y before selecting the scale with the lowest pooled RPS on the other two years, averaging pre-Swiss and pre-knockout equally. Ties favor the smaller scale. Freeze all selections, then score the held-out years, scale 1, and the all-year fit with 20,000 simulations. Uniform probabilities are exact. Identical runs are reused when the fitted noise is zero. Seeds are `2026 + year * 10 + checkpoint_index` and shared across scales (base seed 2026 matches the original report). Selection draws are a prefix of the reporting draws; held-out outcomes never enter their fold's selection.

RPS is normalized over the four boundaries of five ordered placements. Log-loss is the binary stage loss with natural logarithms and realized probabilities clipped below 1e-6. All scores include all 16 teams per year (48 pooled), including known eliminated teams before knockouts. Lower is better.

## Leave-one-year-out results

| Held-out year | Training years | Chosen scale | Pre-Swiss RPS | Pre-knockout RPS |
|---|---|---:|---:|---:|
| 2023 | 2024, 2025 | 2 | 0.114885 | 0.082297 |
| 2024 | 2023, 2025 | 1 | 0.120483 | 0.082272 |
| 2025 | 2023, 2024 | 2.5 | 0.104679 | 0.054637 |

| Checkpoint | Model | RPS | Champion log-loss | Reach-final log-loss |
|---|---|---:|---:|---:|
| pre-swiss | LOYO | 0.113349 | 0.313959 | 0.383304 |
| pre-swiss | Scale 1 | 0.111954 | 0.311214 | 0.383061 |
| pre-swiss | Uniform | 0.151367 | 0.233792 | 0.376770 |
| pre-knockout | LOYO | 0.073068 | 0.321683 | 0.396048 |
| pre-knockout | Scale 1 | 0.071740 | 0.319832 | 0.396058 |
| pre-knockout | Uniform | 0.068359 | 0.188385 | 0.281168 |

## Final fit and decision

| Scale | All-year selection mean RPS (10,000 draws) |
|---:|---:|
| 1 | 0.091826 |
| 1.25 | 0.090936 |
| 1.5 | 0.090290 |
| 2 | 0.089836 |
| 2.5 | 0.090119 |
| 3 | 0.090912 |

The all-year fit selects **2**. LOYO RPS does not improve over scale 1 at both checkpoints, so **the forecast default stays 1.0**.

The all-year fit is a deployment candidate subject to the LOYO gate; its in-sample performance is not the LOYO estimate. The JSON includes its 20,000-draw scores separately as `all_year_fit`. The Worlds 2026 title odds and existing forecast reports are unchanged because the default stays 1.0.

## Caveats

- Only three tournaments, with dependent team outcomes and T1 champion in all three. LOYO is retrospective cross-validation, not a chronological deployment backtest: earlier held-out years may select using later tournaments.
- The coarse, prespecified grid and one parameter cannot establish broad calibration. An optimum at a grid edge does not justify extrapolating past that edge.
- In 2023 the series fit chose `extra_sd = 0`; every multiplier gives exactly the same forecast. This parameter cannot create uncertainty from zero or change the team/league variance ratio.
- Monte Carlo error affects selection and evaluation; shared seeds do not remove it. At 20,000 draws, one probability has at most about 0.35 percentage points standard error. No significance claim is made.
- Existing Swiss draw approximations, no-rematch policy/fallback, frozen ratings, and retrospective source revisions remain. Stage log-loss can remain worse than uniform even if placement RPS improves.

One fit per year; total calibration runtime 4.41 minutes. A quick pre-run timing measured about 1.2s per rating pass and 0.07s/0.01s for 300 pre-Swiss/pre-knockout simulations, projecting a few minutes of compute, within the 30-minute budget.

## Reproduce

```powershell
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```
