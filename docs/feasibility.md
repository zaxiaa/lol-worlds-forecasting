# Worlds 2026 ML project: feasibility study

Written 2026-10-29, partway through the Worlds 2026 Swiss stage (Swiss runs to Oct 31, then an 8-team single-elimination bracket).
All numbers below come from `explore/baselines.py` run on real data. None of them are estimates.

## TL;DR

- **Combining all three ideas works**, and they belong together. They form one stack: **ratings → draft adjustment → in-game update**, tied together by a series/tournament simulator. Each layer's output is the prior for the next.
- **Data is the main constraint, and the constraint differs by component:**
  - Pre-game data is excellent.
  - Draft data is good: draft-order picks and bans, plus clean Fearless-era series.
  - In-game data is the weak spot. Public pro data has only **10- and 15-minute snapshots**, not minute-by-minute frames.
- **The baselines say where the effort should go:**
  - Ratings carry most of the pre-game signal.
  - Champion identity alone is close to noise.
  - The 15-minute state is strongly predictive.
- **Recommended stack:**
  - Python with pandas or polars.
  - DuckDB over Parquet snapshots.
  - Models: Bayesian or state-space ratings, gradient boosting, and PyTorch only for draft search.
  - Quarto or Streamlit for visualization.
  - Alternatives are weighed in the "Stack" section below.
- **Time-sensitive opportunity:** freeze a forecast **before the Worlds 2026 quarterfinals** and score it afterwards. That is the cleanest out-of-sample test the project will ever get.

## 1. Data sources (verified hands-on)

| Source | What it actually has | Coverage / freshness | License | Verdict |
|---|---|---|---|---|
| **ChainCC** (`chaincc.lol/data/chaincc-{teams,players}-YYYY.csv.gz`) | One row per team-game and one per player-game. Bans 1–5 and picks 1–5 are in **per-side draft order**: pick5 is mostly top laners as counterpicks, pick2 is mostly junglers. Includes `first_pick`, end-of-game objectives, and gold/XP/CS/kills at **10 and 15 minutes**. Uses Oracle's Elixir–style IDs (`oe:team:…`). | 2014–2026, about 84k games since 2019. **Includes Worlds games through yesterday (2026-10-28).** | CC BY 4.0 | **Primary game-stats source** |
| **GPTilt** (HF `gptilt/lol-esports-matches`) | `games`: picks in **role order**, not draft order, plus bans, `riot_game_id`, and patch. `matches`: **series structure** (best-of, score, round), **including scheduled future Worlds matches**. `tournaments`. Leaguepedia-derived. | 2011–2026, about 138k games. Lags a few days: latest game 2026-10-25. | CC BY-SA 3.0 | **Series and schedule source**. Joins to ChainCC on `riot_game_id` for 92% of 2026 games. |
| **Oracle's Elixir** (the link you gave, `lol.timsevenhuysen.com/matchdata`) | That page only links to **2016–2020** files. ChainCC's schema and IDs match OE's, so OE adds little on top. | Archive only | Free, with attribution | Optional, for pre-2019 history |
| **Riot lolesports feeds** (`feed.lolesports.com/livestats/v1/window/{id}`) | Per-frame team gold, kills, towers, dragons, and per-player stats: exactly what in-game win probability (WP) needs. | Unofficial and undocumented. Unclear whether old games are still served. | Riot ToS gray area | **Your decision** (see §4). I didn't probe it: the sandbox blocked the call because it uses the site's embedded API key. |
| **Riot Match-V5 timelines** (official API, your own dev key) | Minute-by-minute frames and full event log, for **solo queue only**. | Unlimited volume | Riot API terms | Best legitimate source of frame data, but it's a different domain from pro play |
| GRID / Bayes Esports / PandaScore | Official pro telemetry | Commercial or application-only | Paid | Out of scope unless you get access |

Data gotchas found while probing:
- `bo_format`, `match_in_series` and `game_in_match` are **empty** in ChainCC 2026. Series have to come from GPTilt, or be rebuilt from team pair, date and `game_number`.
- The two sources order picks differently: draft order in ChainCC, role order in GPTilt. Always take draft order from ChainCC. The interleaved order (B1, R1, R2, B2, B3, R3, then R4, B4, B5, R5) follows from `first_pick` plus the standard draft sequence.
- Team names contain UTF-8 (for example `LØS`), and some Windows terminals display them garbled. Join on `team_id`, not names.
- ChainCC is updated daily and may revise rows. Save **dated raw snapshots** so every backtest can be reproduced.

## 2. Baseline results (walk-forward, no test-period data used for fitting or tuning)

```
[1] Pre-game Elo (K, blue-side bonus tuned on 2023-24; tested 2025-26)
  constant blue-side rate          logloss 0.691  acc 0.534
  Elo, all 2025-26 games           logloss 0.638  acc 0.635  auc 0.684   (n=19,876)
  Elo, international 2025-26       logloss 0.653  acc 0.609  auc 0.642   (n=660)

[2] In-game snapshots (train <=2024, test 2025-26)
  @10 gold only                    logloss 0.585  auc 0.750
  @10 gold+xp+cs+kills             logloss 0.575  auc 0.761
  @15 gold only                    logloss 0.524  auc 0.811
  @15 gold+xp+cs+kills             logloss 0.517  auc 0.817
  @15 state + pre-game Elo         logloss 0.502  auc 0.830

[3] Draft-only (one-hot champions per side; train 2024-25, test 2026)
  champions only                   logloss 0.696  auc 0.540
  Elo only                         logloss 0.635  auc 0.691
  champions + Elo                  logloss 0.637  auc 0.687   <- draft adds nothing naively

[4] Share of multi-game series that repeat a champion
  2024: 82.5%   2025: 4.7%   2026: 0.2%   <- Fearless era starts in 2025
```

What these numbers mean:
- **International games are the hardest case**, and they are what Worlds consists of. Plain Elo is weakest there because leagues are almost separate rating pools, connected only by a few hundred international games a year. Modeling region strength explicitly is the biggest likely gain.
- **Blue side wins 53%** of games. Sides in later games of a series aren't random, though: the loser of the previous game picks side, so side is confounded with team strength.
- **The 15-minute state beats ratings by a wide margin**, and adding the pre-game prior still helps. That supports a Bayesian-style "prior + game state" WP model.
- **A naive draft model is noise.** A useful draft model needs player–champion proficiency, synergy/counter interactions and patch context, all estimated with shrinkage. The evaluation should be honest that draft effects are small. A secondary task with far more signal is **predicting what pros will pick** (top-k accuracy).
- **The Fearless regime is real in the data.** Draft models get only about two seasons (about 8k series) of in-distribution data. Older data is usable for champion-strength priors, but not for series-level draft behavior.

## 3. How the three ideas fit together

```
              ┌──────────────── series / tournament simulator ────────────────┐
 ratings ───► p(game | teams, side) ──► draft adjustment ──► p(game | draft) ──► in-game WP(t)
 (team+player,     (component 1)          (component 2)                          (component 3)
  region offsets)        ▲                       ▲
                         └── Fearless state: champions remaining per team, game index in series
```

- **Component 1 (predictor + simulator)** is the backbone and is fully feasible now.
  - Monte Carlo the remaining Worlds bracket.
  - Sample team strengths from their **posterior** in every simulation, rather than plugging in fixed point estimates. Fixed probabilities produce overconfident championship odds.
- **Component 2 (Fearless draft assistant)** plugs in as a per-game adjustment.
  - Fearless makes the series simulator stateful: as champions are used up, each team's remaining champion-pool depth changes its later-game win probability.
  - That gives a testable question: *does pool depth predict game-4/5 performance beyond what ratings predict?*
  - Draft recommendation is a 20-step alternating game: use expectimax or Monte Carlo tree search (MCTS) over a learned draft-value model, with Fearless masking.
  - Series-level planning ("save champion X for game 3") sits on top of that.
- **Component 3 (in-game WP)** updates the game-level prior. Shipping it fully requires a frame-data decision (§4).

## 4. The in-game data problem, and the options

| Option | Effort | Fidelity for pro play | Risk |
|---|---|---|---|
| A. Snapshot models at 10/15 min from ChainCC, plus end-of-game outcome | Low | Real pro data, but only two time points | None. Already working: AUC 0.82 |
| B. Train a time-conditioned WP model on **solo-queue Match-V5 timelines** (high elo), then **recalibrate it on pro play** using the 10/15-min pro snapshots as anchors | Medium | Full curves. Pro play differs (more objective-focused, slower). Measuring that gap is a nice result in its own right. | Low. Needs only a free Riot dev key |
| C. Collect frames from the lolesports livestats feed | Medium | True pro frames | Unofficial API, ToS gray area. Historical coverage unknown. |
| D. Commercial feed (GRID, Bayes) | Varies | Best | Cost / access |

**Recommendation:** do A now and B as the main in-game work. Treat C as something you decide on explicitly, not a default. For B, compare against WP from naive solo-queue training using **calibration curves by game minute**, and **Brier score at 10 and 15 minutes on pro games**.

Leakage rule for in-game work: ChainCC rows include end-of-game totals (dragons, barons, towers, game length, total gold, DPM). These are the outcome in disguise. The only legitimate in-game features are the `*at10` and `*at15` columns, or frame-level data.

## 5. Leakage and evaluation protocol

**Leakage traps specific to this data:**
1. **End-of-game stats** used as features (see above).
2. **Rolling aggregates** that include the current game. Player and team form must be computed only from games strictly before the current one.
3. **Within-series leakage.** For pre-series predictions, game 1's result can't inform games 2–5. In-series models may use earlier games, but must say so.
4. **Patch-level champion stats** computed over the whole patch, including games after the prediction date.
5. **Rosters.** Season-level player averages leak future roster moves. Resolve the roster for each game, and rate players as well as teams.
6. **Tuning on the test period.** Use nested time splits: tune on season N−1 and test on season N. Freeze everything before Worlds 2026 knockouts begin.
7. **Source revisions.** Datasets get backfilled. Backtest against the snapshot that was available at the time.
8. **Regime shifts:** Fearless in 2025, the patch 16.x meta, format changes. Report results within each regime.

**Metrics:**
- Primary: **log-loss and Brier**, with reliability diagrams. Accuracy is secondary.
- Tournaments: log-loss of the advance and win probability for each stage, and the **ranked probability score** for final placement.
- Backtest the full simulator on **Worlds 2022–2025** from pre-tournament snapshots, then forecast 2026 live.
- Benchmarks: always compare against a constant baseline and Elo. Bookmaker odds are a strong external benchmark if historical odds can be found.

## 6. Stack: alternatives considered

| Decision | Options | Recommendation and reason |
|---|---|---|
| Language | Python / R / Julia | **Python**: it covers stats (PyMC/NumPyro), boosting (LightGBM), search and neural nets (PyTorch), and apps. R is excellent for stats, but weaker for draft search and the app layer. |
| Storage | CSV files / SQLite / Postgres / **DuckDB + Parquet** | **DuckDB**: single-user analytics on fewer than 2M rows, SQL joins across sources, zero ops. Postgres only makes sense once there's a multi-user web app. |
| Ratings | Elo / Glicko-2 / TrueSkill / **dynamic Bradley–Terry with region and player effects (state-space, Bayesian)** / gradient boosting on features | Start with Elo (done) as the baseline. The main model should be a Bayesian dynamic Bradley–Terry model, which gives posterior uncertainty for the simulator and region pooling for internationals. Gradient boosting on rating + form + side features is a stacking challenger. |
| Draft value | Logistic regression on one-hot champions (fails, §2) / factorization machine (pairwise synergy and counters) / embedding network (champions × players × patch) | **Factorization machine**, then an embedding network. Pairwise interactions match the domain, and the parameter count suits about 20k games. |
| Draft search | Greedy / expectimax / MCTS | **MCTS with a learned value model and a learned opponent pick-prediction policy** (AlphaZero-style, but small). |
| In-game WP | Logistic regression per minute / boosting with minute as a feature / sequence model | **LightGBM with minute plus state features, followed by calibration**. Sequence models aren't justified until frame data exists. |
| Visualization / UI | Notebooks / Quarto report / Streamlit / FastAPI + React | **Quarto for analyses, Streamlit for the interactive draft tool and simulator.** Move to a custom web app only if this becomes public-facing. |
| Environment | pip+venv / uv / conda | **uv** project (`pyproject.toml`). Smart App Control is in enforce mode on this machine. It blocks native wheels too new to have reputation: **scikit-learn 1.8 and pandas 3.1 are blocked; scikit-learn 1.7.2, pandas 3.0.3, LightGBM 4.7 and SciPy 1.18 load**. Versions are pinned to match. Check `Microsoft-Windows-CodeIntegrity/Operational` event 3077 when an import fails strangely. |

## 7. Proposed phases

1. **Data layer (days).**
   - Dated raw snapshots and DuckDB tables: `games`, `team_games`, `player_games`, `series`, `schedule`, `drafts` (interleaved order).
   - Identity resolution for teams and players across ChainCC and GPTilt.
2. **Ratings, predictor and simulator.**
   - Dynamic Bradley–Terry with region effects. Game probability → Bo1/Bo3/Bo5 series probability.
   - Swiss and knockout simulator.
   - Backtest on Worlds 2022–25. **Publish a frozen forecast before the 2026 quarterfinals.**
3. **In-game WP.**
   - Option A curves now.
   - Option B: collect solo-queue timelines, train, recalibrate to pro. Feature-importance analysis by minute.
4. **Fearless draft.**
   - Pick-prediction model, then the draft-value model (factorization machine), then MCTS recommender.
   - Champion-pool depth as a series-simulator state, with a test of whether it predicts late-series games.
5. **Integration.** One series view: pre-series odds → per-game draft-adjusted odds → WP at 10/15 min.

## 8. Decisions (made 2026-10-29)

1. **Frame data: use both.**
   - Solo-queue Match-V5 timelines (`lolworlds soloq-frames`) supply the volume.
   - Pro frames from the lolesports livestats feed (`lolworlds pro-frames`) are the target domain.
   - Planned model: train on both with a `domain` feature, or pretrain on solo queue and fine-tune on pro. Evaluate only on held-out pro games, by minute.
   - Both fetchers are written but **not yet run**. The pro one needs the permission rule described in the README. The solo-queue one needs `RIOT_API_KEY`.
2. **Worlds 2026 forecast: done for phase 1.**
   - Implemented: region-aware Elo, series-level uncertainty fitted on international series, and a Swiss + knockout Monte Carlo. See `reports/`.
   - Re-run it after each Swiss day and after the QF draw (`config/worlds2026.yaml`).
3. **Draft: one live tool, not two.**
   - Pick prediction, draft valuation and pick recommendation share the same models. The only real difference was offline vs. live, so they merge into one live draft assistant.
   - During champion select it shows:
     - (a) a probability distribution over each team's next ban or pick, given team and player tendencies, the Fearless-removed pool and the series state;
     - (b) the current draft's win probability, averaged over likely completions of the draft;
     - (c) recommended actions from a search over those completions.
   - Input: the livestats feed appears to start only at game load, which is after champion select. **v1 therefore takes manual click entry** (20 actions per game). Live ingestion is a later upgrade if a champion-select source turns up.

### Draft assistant v1 (built 2026-10-29)

**Implementation:**
- `src/lolworlds/draft/`. The draft order is driven by the first-pick team: since 2026, first pick is decoupled from side, and blue picks first in only 69% of games.
- Champion roles are *inferred*, using the most likely assignment, rather than read from what was played. In a live draft a flex pick's role isn't known yet.
- Fearless locks are rebuilt from series.

**Results:**
- Pick prediction (LightGBM over every legal champion): top-5 accuracy 55% vs 24% for popularity; log-loss 2.96 vs 4.09.
- Most important features: recent global pick and ban rates, synergy with own picks, Fearless-used, step, and role fit.
- Draft value: no measurable gain over ratings yet (+0.002 log-loss, CI includes 0).

**Next improvements:**
- Lane-matchup and counter features.
- Better player-pool features. They rank low right now, which is suspicious for pros known for signature champions.
- A test of whether Fearless pool depth predicts results in games 4 and 5.

### Draft v1.1 and in-game v0 (2026-10-29)

**Draft v1.1:**
- Added player pool share, lane-matchup and whole-team counter win rates, shrunk with 10 pseudo-games at 50%.
- Diagnosis: the champion played is in the player's own top-5 pool 47% of the time (top 10: 75%), so pools *are* informative.
- Results: pick log-loss improved slightly (2.963 to 2.940, top-5 54.7% to 55.1%). Draft value didn't move (0.6426 to 0.6423), and the matchup coefficients are about 0.
- Reading: pro drafts are close to balanced. Most of the time neither side drafts a measurably better team, so drafts are predictable but rarely decisive.

**In-game v0 (`src/lolworlds/ingame.py`):**
- One row format for pro snapshots, pro frames and solo-queue frames.
- LightGBM with monotone constraints on the state features, a domain flag, and the pre-game rating gap as a prior.
- Splits are by time on pro games, with a game-level no-overlap assertion. Solo queue is used for training only.
- Results on 2026 games, using snapshots only: log-loss 0.544 at 10 min and 0.493 at 15 min; the earlier 15-min baseline was 0.502.
- Objective features stay unused until frames arrive.
- Both fetchers are covered by tests that use mocked API responses.

### Rating grid-edge check (2026-10-29)

The tuned `k=12` and `regress=0.75` sat on the edge of the search range, so I widened it (k 6-16, k_league 24-40, regress 0.6-0.95). Validation kept preferring the edges, towards almost-frozen team offsets that reset every season. Held-out results:

| k / k_league / regress | Intl games | Intl series | All games |
|---|---|---|---|
| **12 / 32 / 0.75 (kept)** | 0.6269 | 0.6000 | **0.6494** |
| 8 / 24 / 0.85 | 0.6259 | 0.6035 | 0.6569 |
| 6 / 24 / 0.95 | 0.6261 | 0.6039 | 0.6629 |
| 4 / 16 / 1.00 | 0.6275 | 0.5948 | 0.6691 |

- International differences are within noise.
- Domestic prediction degrades sharply.

So the edge values overfit 529 validation games, and the current params stay.

## 9. Open decisions

- **Betting odds as an external benchmark (decided 2026-10-30: write down, don't do yet).**
  - Why: bookmaker closing odds are the strongest public predictor of match outcomes. Comparing log-loss against them would be the most honest measure of how good the models really are, and they could later be a feature (with care: odds embed information up to match start).
  - Before starting:
    - pick a source whose terms allow this use;
    - match odds to ChainCC games by date, teams and best-of;
    - de-vig the odds (remove the bookmaker margin) to get probabilities;
    - compare on the same held-out 2025-26 international games and series.
  - Not started: waiting on the user's go-ahead and the choice of data source.


- **Knockout seeding rule.** The simulator assumes the two 3-0 teams sit in opposite halves and face 3-2 teams. I couldn't confirm Riot's exact 2026 rule. Replace this with the real draw once it's announced.
- **Commit the forecast now.** Commit it before the knockouts, so the git timestamp proves it was made before the results.

## Reproduce

```bash
# data goes in a separate dir (it's gitignored here)
mkdir -p data/chaincc data/gptilt
for y in 2019 2020 2021 2022 2023 2024 2025 2026; do
  curl -sL https://chaincc.lol/data/chaincc-teams-$y.csv.gz -o data/chaincc/teams-$y.csv.gz; done
curl -sL https://huggingface.co/api/datasets/gptilt/lol-esports-matches/parquet/games/train/0.parquet -o data/gptilt/games.parquet
uv run --no-project --with pandas --with pyarrow python -I explore/baselines.py data/chaincc data/gptilt
```

Attribution: ChainCC data is CC BY 4.0. GPTilt data is CC BY-SA 3.0, derived from Leaguepedia.
