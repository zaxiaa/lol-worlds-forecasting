# Worlds 2026: what predicts professional League of Legends?

A data-science project that combines three models:
- a match predictor with a tournament simulator;
- a live Fearless draft assistant;
- an in-game win-probability model.

Every number below comes from data the models never saw: walk-forward, time-split, or leave-one-tournament-out. Results that came out null are reported alongside the ones that worked.

*Snapshot: 2026-10-29, partway through the Worlds 2026 Swiss stage.*

---

## Headline findings

1. **Team strength is most of the story, and region matters.** A rating model that learns each league's strength from international games predicts cross-region games much better than plain Elo: log-loss 0.627 vs 0.666, accuracy 64%.
2. **Drafts are predictable but rarely decisive.** The model's top 5 suggestions contain the actual next pick or ban 56% of the time (the popularity baseline manages 33%). But once ratings are known, the draft barely changes who wins, or even who leads at 15 minutes. Composition "scaling" and Fearless champion-pool depth show no measurable effect either.
3. **In-game, the question shifts from "who is better" to "who is richer."** Pre-game strength is the biggest factor for the first ~10 minutes. From then on gold dominates, peaking around minutes 25–30. A time-varying logistic model (held-out log-loss 0.486) beats gold-only (0.518) and snapshot baselines across the game.
4. **Solo queue helps pro prediction only marginally.** 2,587 Korean Challenger games are worth about 0.002 log-loss on top of 4,788 pro games, and they added nothing at 1,574. More pro data itself helped only a little (+0.0025, CI includes 0): the in-game model is close to its ceiling.
5. **The tournament simulator holds up across 20 international events (2017–2026).** Re-fitted before each Worlds, MSI, First Stand and EWC, it clearly beats both baselines before each event (RPS 0.093 vs 0.121 for plain Elo and 0.128 for uniform). Once the group stage has been played, it only ties plain Elo (0.057 vs 0.058).
6. **The conclusions survive five times more test data.** Rolling-origin evaluation re-tunes everything before each year from 2020 to 2026, giving 1,240 cross-league games and 252 series. Region Elo's lead holds (0.597 vs 0.676). No extra rating idea passes the adoption rule.
7. **The model is roughly level with Polymarket.** On covered held-out games and series, neither the model nor the market is significantly better, and blending them helps a little on games.

---

## Data

| Source | What | Size | License / terms |
|---|---|---|---|
| ChainCC open data | Pro game results, drafts, 10/15-min stats | ~84k games, 2019–2026 | CC BY 4.0 |
| GPTilt (Leaguepedia) | Series structure, schedules, historical brackets | ~138k games | CC BY-SA 3.0 |
| lolesports livestats feed | Per-minute pro game state | 1,574 games (2026 LCK/LPL/LEC/MSI/Worlds) | Unofficial API |
| Riot Match-V5 | Per-minute solo-queue timelines | 2,587 KR Challenger games (patch 16.21) | Riot API terms |

Raw snapshots are immutable and dated. A re-fetch that returns identical data is discarded, so every report can be reproduced from the snapshot it names.

## 1. Match prediction and the tournament simulator

**Model.** Region-aware Elo:
- each team's strength is a team offset plus its league's rating;
- only international events (Worlds, MSI, First Stand, EWC) move league ratings;
- the parameters, the calibration and a series-level uncertainty term are each fitted on 2022–24 and tested on 2025–26.

| Held-out 2025–26 | Region Elo | Plain Elo | Coin flip |
|---|---|---|---|
| Cross-league games, log-loss (n=417) | **0.627** | 0.666 | 0.693 |
| International Bo3/Bo5 series, log-loss (n=116) | **0.600** | — | 0.693 |

Learned league strength, in rating points: LCK 420 > LPL 265 > LEC 156 > LCS 145 > LCP −24 > CBLOL −35.

**Simulator.** It plays out the Worlds Swiss stage (Bo1 or Bo3 by record, no rematches) and the Bo5 knockouts by Monte Carlo, with strength uncertainty shared within each league. For the historical backtest, it was re-fitted from scratch before each of Worlds 2023, 2024 and 2025:

| Ranked probability score (lower is better) | Before Swiss | Before knockouts |
|---|---|---|
| Region Elo | **0.112** | 0.072 |
| Plain Elo | 0.146 | 0.077 |
| Every team equal | 0.151 | **0.068** |

The assumed quarterfinal seeding rules held in all three years. On Worlds alone, the model looks slightly overconfident before the knockouts. Extending the backtest to 9 events (Worlds 2023–25, MSI 2023–26, First Stand 2026, EWC 2024) shows that was small-sample noise:

| RPS, all 9 events | Region Elo | Plain Elo | Every team equal |
|---|---|---|---|
| Before event | **0.107** | 0.137 | 0.143 |
| Before knockouts | **0.078** | 0.081 | 0.084 |

Three events were excluded because their tiebreak rules or team identities couldn't be reconstructed from data available before each event. A tournament-level uncertainty multiplier, selected leave-one-event-out, still makes held-out RPS worse, so it stays off.

**More test data** (`lolworlds backtest-rolling`, `reports/rolling_eval.md`). Everything (parameters, calibration and the uncertainty term) is re-tuned on data before January 1 of each test year, for every year from 2020 to 2026:

| Pooled 2020–26 | Region Elo | Plain Elo |
|---|---|---|
| Cross-league games, log-loss (n=1,240) | **0.597** | 0.676 |
| International series, log-loss (n=252) | **0.565** | 0.699 |
| All games, log-loss (n=75,774) | 0.651 | **0.646** |

Region Elo's job is cross-region strength, and there it wins clearly. Within a league, plain Elo is slightly sharper, by 0.004.

Re-testing the opt-in rating variants on the pooled data:

| Variant | Cross-league gain | Series gain | All-game gain |
|---|---|---|---|
| Player-based ratings | **+0.0014** [+0.0001, +0.0028] | +0.0041 [−0.0002, +0.0084] | −0.0004 [−0.0007, 0.0000] |
| Margin of victory | +0.0015 [−0.0022, +0.0053] | −0.0025 [−0.0143, +0.0094] | **−0.0022** [−0.0024, −0.0020] |
| Roster-change shrink | −0.0011 [−0.0041, +0.0018] | −0.0007 [−0.0101, +0.0093] | **−0.0033** [−0.0037, −0.0030] |

Player ratings are the one earlier null that the extra data turns into a real, though tiny, gain on games. They still miss the series gate, so the default is unchanged.

Extending the tournament backtest to Worlds and MSI 2017–2022 gives 20 events with 297 teams:

| RPS, all 20 events | Region Elo | Plain Elo | Every team equal |
|---|---|---|---|
| Before event | **0.093** | 0.121 | 0.128 |
| Before knockouts | **0.057** | 0.058 | 0.060 |

All 20 leave-one-event-out folds choose no uncertainty scaling (`tournament_scale = 1.0`).

**Against the betting markets** (`lolworlds market-fetch` / `market-bench`, `reports/odds_benchmark_polymarket.md`). The model was compared with Polymarket's last traded price before each series' first game. Markets keep trading in-play, so the cutoff uses our own game timestamps; the median quote was 7 minutes old. Polymarket LoL markets start in September 2025, so this covers Worlds 2025 onward:

| Held-out, Polymarket-covered | Model | Polymarket | 50/50 blend |
|---|---|---|---|
| International series, log-loss (n=80) | 0.638 | **0.612** | 0.615 |
| Cross-league games, log-loss (n=284) | 0.597 | 0.602 | **0.594** |

Neither difference is significant: model − market is +0.026 [−0.038, +0.087] on series and −0.005 [−0.033, +0.020] on games. A rating model built only from results is therefore roughly level with a market that has about $87k median volume per match. The market is slightly ahead on series, perhaps from roster, patch and form news that results alone don't carry. Both are overconfident on favourites in this window: calibration slope ≈ 0.6 on series. Kalshi only lists LoL from August 2026 and covers just 13 test series, too few to conclude anything.

**Strong-favourite calibration** (`reports/calibration.md`, snapshot 2026-10-31). Four calibration candidates were frozen before scoring 2020–2026 rolling folds (253 series, 1,243 cross-league games). None passed the adoption gates. Recency weighting improved game log-loss by 0.00193 [0.00044, 0.00344], but its series gain of 0.00127 [−0.00069, 0.00349] was inconclusive, despite positive leave-one-year-out gains. A separate series slope and larger series noise worsened pooled series loss; league-gap shrinkage selected no shrinkage in every fold. The pooled baseline series calibration slope was 0.745 [0.563, 0.984], so residual overconfidence remains a concern.

On the original 80 Polymarket-covered series, the model's slope of 0.594 has a 95% series-bootstrap interval of [0.311, 1.035]; Polymarket's is 0.626 [0.344, 1.047]. These use the predeclared 2,000 diagnostic bootstrap draws. That particular window remains compatible with sampling noise. These intervals condition on fitted models and omit dependence across series in the same event. Production defaults and existing forecasts are byte-identical; calibration-driven title-odds changes are zero for every team.

**Frozen pre-knockout forecast** (snapshot 2026-11-01). The Swiss stage is complete and the real quarterfinal bracket is used. It ran 50,000 simulations and was committed before the first quarterfinal (Nov 3, 22:00 UTC):

| Quarterfinal (Bo5) | Favourite to reach the semis |
|---|---|
| QF1 Top Esports vs Invictus Gaming | Top Esports 52.8% |
| QF2 Gen.G vs LYON | Gen.G 90.3% |
| QF3 Dplus Kia vs Bilibili Gaming | Bilibili Gaming 53.8% |
| QF4 T1 vs Karmine Corp | T1 76.4% |

QF1 and QF2 feed semifinal 1; QF3 and QF4 feed semifinal 2.

| Team | Swiss | Final | Title |
|---|---|---|---|
| Gen.G | 3–0 | 70.9% | **42.7%** |
| Bilibili Gaming | 3–2 | 34.6% | 19.5% |
| T1 | 3–1 | 33.7% | 14.6% |
| Dplus Kia | 3–0 | 25.3% | 10.9% |
| Top Esports | 3–1 | 13.2% | 4.7% |
| Invictus Gaming | 3–1 | 11.7% | 4.0% |
| Karmine Corp | 3–2 | 6.4% | 2.3% |
| LYON | 3–2 | 4.2% | 1.3% |

Gen.G's path is the easiest: LYON, then the TES/IG winner. Bilibili's 2–0 over Hanwha Life in the last Swiss round raised its rating past Dplus Kia's, despite the 3–0 versus 3–2 records.

The earlier mid-Swiss forecast (after 26 series, simulated draw) had Gen.G at 35.7%; it is commit `5439516`. Pre-registered series predictions against the markets are scored in `reports/prereg_worlds2026.md`.

**Tried and rejected,** each with its own report in `reports/`:
- a Bayesian dynamic Bradley–Terry model;
- roster-change adjustment;
- a wider rating parameter grid, which only overfit the validation set;
- a tournament-level uncertainty multiplier, selected leave-one-year-out and then leave-one-event-out;
- margin-of-victory rating updates and player-based ratings. On five times the data, player ratings help cross-league games slightly but not series, and margin of victory hurts all games; see *More test data*.

## 2. The Fearless draft assistant

**Live tool** (`lolworlds draft-app`). During champion select it shows:
- a probability for each team's next pick or ban;
- each team's win probability, averaged over simulated draft completions;
- recommended actions;
- series odds for the Bo3/Bo5.

**Pick prediction.** LightGBM over every legal champion, with Fearless locks applied. Its walk-forward features are:
- recent meta;
- team and player tendencies;
- role fit (expected over every possible role assignment, for flex picks);
- synergy;
- matchup and counter records.

| Held-out, Aug–Oct 2026 | Top-1 | Top-5 | Top-10 | Log-loss |
|---|---|---|---|---|
| Model | 21% | **56%** | 74% | **2.91** |
| Popularity baseline | 10% | 33% | 51% | 3.85 |
| Model, Worlds 2026 only | 22% | 55% | 72% | 2.96 |

**What the draft is worth.** Every result here is a null:

| Question | Held-out result (95% CI) |
|---|---|
| Win probability: draft + ratings vs ratings only | +0.002 log-loss, CI includes 0 |
| Gold lead at 10/15 min: draft vs ratings | R² 0.043/0.079 vs 0.044/0.080 |
| Two-stage win prediction via predicted 15-min gold | +0.0024 [−0.0033, +0.0081] |
| "Scaling" composition × game minute | +0.0042 [−0.0037, +0.0128] |
| Fearless pool depth in games 3–5 | −0.0009 [−0.0073, +0.0029] |

The reading: pro teams draft to near-equilibrium. You can predict what they will pick, but not who the picks favour.

**Strategic draft features** (`reports/draft_strategy.md`), each added to the baseline and ablated on validation:
- bot/support and jungle/mid duo synergy;
- counter-pick timing (the lane counter at a role's last pick);
- blind-pick safety;
- ban intent (protective bans, the opponent's first-pick priority);
- flex picks that hide roles early.

Validation selected duos, timing and flex. On test, they improve next-action log-loss significantly (+0.029 [0.023, 0.034]; top-1 from 20.8% to 21.8%), with the gain all in picks. Ban top-5 got 0.8 points *worse* on test (CI excludes 0), after improving on validation. That fails the no-harm rule set before testing, so the features stay opt-in. Draft → win again showed no gain.

## 3. In-game win probability

**Model.** A time-varying logistic regression. Gold, kills, CS, levels, towers, dragons, barons, inhibitors and the pre-game rating prior each get an effect that changes smoothly with game minute. The served model is trained on pro frames from 2025 to May 2026 (4,788 games collected; 88.7% matched to results) plus solo queue. The test set is 599 games from August 2026 onward, including Worlds.

| Held-out log-loss | All | 0–5 | 10–15 | 20–25 | 30–35 |
|---|---|---|---|---|---|
| **Time-varying logistic** | **0.486** | **0.622** | **0.536** | **0.401** | **0.322** |
| Gold difference only | 0.518 | 0.660 | 0.563 | 0.431 | 0.353 |
| 10/15-min snapshot model | 0.518 | 0.628 | 0.553 | 0.451 | 0.383 |
| Pre-game rating only | 0.643 | 0.635 | 0.635 | 0.640 | 0.675 |

An earlier LightGBM version (0.551) lost to the gold-only baseline: about 200 training games were too few for trees. Review caught this, and the logistic model replaced it.

**What matters when** (mean absolute contribution, in logits):

| Phase | Biggest factor | Notes |
|---|---|---|
| Minutes 0–10 | Pre-game strength (0.42–0.45) | Gold starts to register in minutes 5–10 (0.26) |
| Minutes 10–40 | Gold, peaking at 1.41 in minutes 25–30 | Dragons matter through the mid-game (0.32–0.51) |
| Minutes 20–40 | Gold, then levels (0.48–0.78) | |
| After minute 30 | Gold | Barons (about 0.2), and later soul and inhibitors-down, register but never overtake gold, which already reflects them |

**Late-game state and data volume.**
- Derived soul, elder buff, baron buff and inhibitors-down features add +0.0008 [+0.0002, +0.0015].
- Tripling the pro data from 1,574 to 4,788 games adds +0.0025 on the same 599 test games (CI [−0.001, +0.006]).

**Solo queue.** At 1,574 pro games, pro-only training won on both validation and test. At 4,788, pro + solo queue wins both (validation 0.4767 vs 0.4798, test 0.4859 vs 0.4881). It's a small gain, chosen on validation.

## 4. Regional play styles

This comes from per-minute frames for 1,426 matched 2026 games, with game-level bootstrap CIs and permutation tests. I then applied a Benjamini–Hochberg correction across all 596 reported tests (5% false-discovery rate). Only the differences that survive it are listed:

| Finding | Numbers |
|---|---|
| **Early leads are less safe in the LEC** | 2k+ comebacks from 15 min happened in 8.1% [5.2, 11.0] of all LEC games vs 3.4% [1.9, 5.1] in the LPL. Read conditionally, a team 2k+ behind at 15 won 18% of the time in the LEC vs 9% in the LPL. |
| **LCK takes first dragon later** | 8.2 min in the LCK vs 7.7 in the LEC |
| **LCK and LPL fight more than the LEC** | 0.92 and 0.89 kills/min vs 0.81 (clean-start games) |
| **MSI was the bloodiest, fastest event** | 1.12 kills/min, first tower at 14.3 min (vs about 16.0 in LCK/LPL) |
| **LCK gold swings are the most volatile** | Per-minute gold-diff s.d. 942 vs 898 in the LEC |

What is **not** different across leagues:
- game length (31–32 min);
- win rate after first baron (about 84%);
- win rate after dragon soul (89–92%);
- how often the eventual winner was below 25% win probability at some point (20–25%).

Two raw p < 0.01 claims did not survive the correction: LCK's first dragon being later than the LPL's, and the LPL swinging more than MSI. Details are in `reports/region_styles.md`.

## Method and engineering

- **Leakage controls:**
  - every feature store is walk-forward, updated only after a game finishes;
  - splits are by game and time, with assertions that no game appears in two splits;
  - series are reconstructed with game-number breaks;
  - the solo-queue data is newer than most pro test games, which is disclosed wherever it matters.
- **Audit & fixes:** an independent code/data audit caught 12 issues that were verified against data before fixing, including tier-2 cups moving league ratings, 460 wrongly merged series, 12% of games silently dropped, and doubled simulator variance.
- **Reproducibility and tests:**
  - `lolworlds refresh` runs fetch → backtest → forecast → draft → in-game with timing estimates;
  - `lolworlds compare` diffs every key metric against any commit;
  - 105 tests run in CI.

## Limitations

- **Small international samples:** 417 test games, 116 series, and only three historical Worlds. The confidence intervals are wide for a reason.
- **Unofficial pro data:** the per-minute pro data comes from an unofficial feed, and about 9% of fetched games couldn't be matched to their results.
- **Narrow solo-queue sample:** one region, one patch, one week.
- **Missing structure:** the models don't represent patch-specific champion strength beyond recent-meta features, coaching staff, or in-series adaptation.

## Reproduce

```bash
uv sync
uv run lolworlds refresh            # fetch + backtest + forecast + draft + in-game
uv run lolworlds backtest-tournament
uv run lolworlds dashboard          # charts for everything above
uv run lolworlds draft-app          # live draft + series assistant
uv run lolworlds live --league worlds   # live in-game win probability during a broadcast
uv run lolworlds live --replay <esports_game_id> --speed 60   # replay a saved game
```
