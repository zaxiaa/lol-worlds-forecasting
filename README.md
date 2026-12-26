# league-worlds-playground

Worlds match predictor and tournament simulator, Fearless draft assistant, and in-game win probability for pro League of Legends.
**Findings: [`docs/REPORT.md`](docs/REPORT.md).** For data sources, baselines, leakage rules and the plan, see [`docs/feasibility.md`](docs/feasibility.md).

## Results at a glance

All numbers are held out: time-split, never seen in training. Details are in [`docs/REPORT.md`](docs/REPORT.md).

| Model | What it does | Held-out result | Baseline |
|---|---|---|---|
| Match predictor (region-aware Elo) | Pre-game win probability | log-loss **0.625** on 2025-26 cross-region games | plain Elo 0.665, coin flip 0.693 |
| Tournament simulator | Swiss + knockout odds | RPS **0.078** before knockouts, over 9 international events | uniform 0.084 |
| Draft assistant | Next pick/ban prediction | actual pick in top 5 **56%** of the time | popularity 33% |
| In-game win probability | Win probability every minute | log-loss **0.486** on 599 pro games | gold lead only 0.518 |

Five ideas were tested honestly and came out null; they are documented in the report:
- the draft's value beyond ratings;
- Fearless champion-pool depth;
- Bayesian, margin-of-victory and player-based ratings;
- roster changes;
- a tournament-level uncertainty knob.

Apps:
- `lolworlds app`: the unified app. Pages:
  - **Today:** what's live, the next series with model vs market odds, title odds;
  - **Forecast:** computed on demand, with the knockout bracket and what-if winners;
  - **Model quality, Backtests and Regions;**
  - **Draft assistant:** one click per pick, live/next match preselected, Fearless locks filled automatically;
  - **Live game:** live win probability, or a replay of a recent game;
  - **Markets:** model vs Polymarket/Kalshi, and how each moved before a series;
- `lolworlds predict "T1" "Gen.G" --bo 5 [--score 1-0]`: series and game odds in the terminal;
- `lolworlds dashboard`: open directly to the model report;
- `lolworlds draft-app`: open directly to the live Fearless draft assistant;
- `lolworlds live`: open directly to the live game tracker.

## Commands

```bash
uv sync
uv run lolworlds app                   # unified Streamlit app (opens on Today); --page forecast|draft-assistant|live-game|markets
uv run lolworlds predict "T1" "KC" --bo 5   # quick series odds from current ratings (fuzzy team names)
uv run lolworlds prereg-log            # pre-register model vs market odds for upcoming Worlds series
uv run lolworlds live-record --hours 4 # record the live feed for replay tests (data/feed_recordings/)
uv run lolworlds fetch                 # dated snapshot of ChainCC + GPTilt into data/raw/<today>/
uv run lolworlds backtest              # tune region-aware Elo (2022-24), test on 2025-26 -> reports/backtest_*.json
uv run lolworlds forecast -n 20000     # Worlds 2026 Swiss + knockout Monte Carlo -> reports/worlds2026_forecast_*.md
uv run lolworlds backtest-bt          # tune Bayesian probit BT on 2022-24; compare on 2025-26
uv run lolworlds forecast --model bt  # opt-in joint posterior forecast -> reports/worlds2026_forecast_bt_*.md
uv run lolworlds draft-train           # pick-prediction + draft-value models -> data/models/, reports/draft_models_*.json
uv run lolworlds ingame-train         # per-minute pro vs pro + solo queue; default chosen on validation
uv run lolworlds dashboard            # model report pages directly (Streamlit)
uv run lolworlds draft-app             # live Fearless draft assistant directly (Streamlit, http://localhost:8501)
uv run lolworlds live --league worlds  # live game tracker directly
uv run lolworlds soloq-frames --platform kr     # needs RIOT_API_KEY (developer.riotgames.com)
uv run lolworlds pro-frames --leagues worlds lck lpl --since 2025-01-01   # unofficial lolesports feed
```

**First run in a fresh clone:**
1. `uv sync`
2. `uv run lolworlds fetch`
3. `uv run lolworlds refresh`

That takes about 5 minutes and rebuilds the ratings, the forecast and the draft models from the public data. Retraining the in-game model needs per-minute frames, which take hours to collect: `uv run lolworlds pro-frames --since 2025-01-01`. Until then, `ingame-train` is skipped and the committed in-game model is used.

**Served vs evaluated models.** Reported accuracy always comes from the time-split protocol. The apps serve "deploy" models refit on all data with the same frozen settings; a recency check justified this without touching the test set (`reports/deploy_refit.md`). Regenerate them after new data with `uv run lolworlds draft-train --deploy` and `uv run lolworlds ingame-train --deploy`.

Before each forecast, update `config/worlds2026.yaml`:
- `pending_pairings`: announced but unplayed Swiss matchups.
- `knockout_draw`: the quarterfinal bracket, once it's drawn.

Results are read from the data automatically.

The Bayesian rating challenger, its uncertainty approximation, and the measured
head-to-head are documented in [`reports/ratings_bt.md`](reports/ratings_bt.md).
The default forecast continues to use RegionElo. BT tuning and forecasting can
also run offline with `.venv/Scripts/python -m lolworlds.cli`.

RegionElo's tournament noise multiplier is configured by `tournament_scale` in
`config/worlds2026.yaml`, or overridden with `forecast --tournament-scale 2`.
The default remains 1.0 after leave-one-year-out calibration on Worlds 2023-2025;
see [`reports/tournament_scale.md`](reports/tournament_scale.md). Reproduce offline
with `.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29`.

The expanded international backtest uses `--events worlds,msi,first_stand,ewc`;
omitting it preserves the original Worlds-only command and report files.
Reconstruction failures raise by default. To produce the audited larger pool
while listing unresolved formats or pre-cutoff identities as exclusions:

```powershell
.venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot 2026-10-29 --events worlds,msi,first_stand,ewc --skip-unreconstructable
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-29 --events worlds,msi,first_stand,ewc --skip-unreconstructable
```

See [`reports/tournament_events.md`](reports/tournament_events.md) for format
reconstruction, per-event and pooled stage scores, and strict cutoff audits;
[`reports/tournament_scale_events.md`](reports/tournament_scale_events.md) reports
leave-one-event-out selection and the two-checkpoint adoption gate.
The expanded fit selects 1.5 in sample, but held-out RPS worsens at both
checkpoints, so the forecast default remains 1.0.
Content-addressed fits in `.tournament_cache/` are reused by both commands and
all uncertainty multipliers; source or pre-cutoff input changes invalidate them.

The rolling-origin evaluation holds out each year in 2020-2026 and fits only
on earlier games, with calibration and validation from the preceding two years.
Its small feature sweeps and per-year fit caches keep the offline run bounded:

```powershell
.venv/Scripts/python -m lolworlds.cli backtest-rolling --snapshot 2026-10-30T0939
.venv/Scripts/python -m lolworlds.cli backtest-tournament --snapshot 2026-10-30T0939 --events worlds,msi,first_stand,ewc --since 2017 --skip-unreconstructable
.venv/Scripts/python -m lolworlds.tournament_scale --snapshot 2026-10-30T0939 --events worlds,msi,first_stand,ewc --since 2017 --skip-unreconstructable
```

See [`reports/rolling_eval.md`](reports/rolling_eval.md) for all five models,
per-year scores, paired bootstrap intervals and adoption decisions, and
[`reports/tournament_events_all.md`](reports/tournament_events_all.md) for the
20-event pool, play-ins, explicit exclusions and enlarged uncertainty selection.
The older formats use round robins and Bo1 tiebreakers; game-time tiebreak seeds
and play-in-to-main draws are approximations documented in the report.
Omitting `--since` preserves the existing tournament pools and filenames.

## Live draft assistant

**Setup (sidebar):**
- Pick the two teams, then set first pick, side and game number.
- Champions picked earlier in the series are locked by Fearless. For Worlds 2026 series they're filled in automatically from the data.
- Lineups are pre-filled from each team's latest game and can be edited.

**During champion select:**
- Lock in each ban or pick as it happens.
- After every action the app shows:
  - each team's win probability: ratings, plus the draft averaged over simulated completions;
  - the predicted next action;
  - recommended actions for the team on the clock, ranked by expected win probability.

**Model quality**, on games from Aug 2026 onward that the models never trained on:

| Task | Model | Baseline |
|---|---|---|
| Next pick/ban in top 5 | 55% | 24% (popularity) |
| Next pick/ban in top 10 | 73% | 40% (popularity) |
| Worlds 2026 games, top 5 | 54% | 25% (popularity) |
| Win prob log-loss, draft + ratings | 0.643 | 0.645 (ratings only) |

The draft adds little to win probability: the 95% interval on the gain is [-0.006, +0.011]. So the predicted draft is a much stronger signal than the draft's effect on who wins.

The app also has an **in-game check-in**: enter any minute plus gold, kill, CS, tower, dragon and baron differences (blue minus red). The walk-forward pre-game rating logit is the prior, and the saved validation calibration is applied at prediction time.

`lolworlds ingame-train [--snapshot YYYY-MM-DD] [--variant pro|both]` reads the existing local frames without fetching data. It fits both per-minute variants, validates on June–July 2026 pro games, and tests on pro games from August 2026. Training pro games precede June 2026; every split uses canonical game IDs, with an assertion against overlap. Without `--variant`, the lowest pro validation log-loss selects the serving model. The flag overrides serving selection while still evaluating both variants.

The default is an L2 time-varying logistic model: piecewise-linear coefficients at minutes 0, 5, 10, 15, 20, 25, 30, 40 and 60, interacting with all eight state differences and the walk-forward prior. C is chosen from 0.001 through 1 on validation only; gold coefficients are constrained nonnegative at every knot. Both frame sources provide every state field: unexpected state nulls raise an error. Only solo queue's unavailable rating prior is set to a neutral zero. The check-in asks for levels and inhibitors as well as the other state fields.

The command writes `reports/ingame_<snapshot>.json` (both models and all baselines for both variants by five-minute bucket, reliability, split IDs, coefficient curves and exact mean absolute coefficient-times-value contributions), `reports/ingame_curves_<snapshot>.json` (held-out tv-logit trajectories), and `reports/models/ingame_wp.json` (serving coefficients and variant metadata). It also saves each tv-logit variant and a reproduced snapshot-only v0 under `reports/models/`; it never writes to `data/`. LightGBM is a frames-only comparison with validation early stopping and raw probabilities. V0 trains before July 2025 and validates in the second half of 2025; all-bucket v0 results extrapolate its 10/15-minute training states, with supported exact-minute comparisons reported separately. Historical snapshots fit only that separate baseline.

Pro outcomes join by date (±1 day), game number and normalized team names. Draft champion identities verify actual frame sides because schedule side labels can be wrong. Identities and sides are fixed before outcome lookup. Solo-queue games postdate most pro test games: they cannot reveal pro outcomes, but carry current meta, so the combined variant is an upper bound on the benefit of solo queue. Test metrics weight frames equally; frames within a game are correlated, and late buckets have fewer surviving games. The dashboard's Model quality tab shows selectable held-out trajectories and importance by minute.

Retrain after each new data snapshot (`fetch`, then `backtest`, then `draft-train`).

## Live game tracker

Launch during a broadcast (opens Streamlit at http://localhost:8501):

```powershell
.venv/Scripts/python -m lolworlds.cli live
.venv/Scripts/python -m lolworlds.cli live --league worlds
```

The installed command is also `lolworlds live [--league worlds]`. With multiple
live matches, choose one on the page. The tracker discovers the current
`inProgress` game, polls every 10 seconds, and follows the series across pauses,
game endings, side swaps and the gap between games. Network failures retain the
last estimate with a visible error and retry after 10, 20, 40, then 60 seconds.
It shows blue's in-game win probability and its change, team totals, series
odds, and a labelled probability chart with a table view in light/dark themes.

Replay a local game with **no network calls**:

```powershell
.venv/Scripts/python -m lolworlds.cli live --replay 115660540726095014 --speed 60
```

`--speed 60` plays one saved game-minute per real second; `--speed 1` uses real
time. Pause, restart, or change speed in the sidebar. Replay reads
`data/frames/pro/<esports_game_id>.parquet` and `index.csv` without writing data.
It uses the same frame features, served model, and current saved rating prior
as live mode. These are current priors, not the historical walk-forward priors
used in model evaluation. The saved index supplies team/side names; older
schedule side labels can be unreliable. Series scores and format are not
stored in frame files: set the pre-game score and best-of in the sidebar (the
defaults are 0–0, Bo5). Replay completion marks the end of saved frames; the
collector excludes the final outcome frame, so EOF does not establish a winner.

Limits: this is an **unofficial, unsupported API** that can change without
notice. Requests default to 60 seconds behind wall clock (`--feed-delay 60`),
and the feed and broadcast have separate, variable delays. The page reports
the feed timestamp's age and warns about stalls; it cannot measure your
broadcast's delay. It reconstructs a sample clock from the scheduled start,
using the collector's one-minute unpaused samples, with intermediate frames
interpolated from the last sample. This can differ from the broadcast clock.
Loading an ongoing game's history takes several refreshes and is marked as
catch-up. Paused and finished states are marked even during catch-up; finished
frames never enter the model. After a finished frame, series odds wait for the
official score update rather than counting the game twice. Future games use
side-averaged ratings and the independence assumption in `p_series_state`.
Unmatched or ambiguous team names produce a visible warning and a neutral
`prior_logit = 0`. Model and rating files must already exist; the tracker does
not train or fetch them.

All tracker verification is offline (mocked discovery/details/windows and
saved-game replay):

```powershell
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```

## Prediction-market benchmark (Polymarket, Kalshi)

Public APIs, so no key is needed:

```
uv run lolworlds market-fetch --source all --since 2025-01-01   # caches raw prices under data/odds/<source>/ (gitignored)
uv run lolworlds market-bench --source all                      # writes reports/odds_benchmark_<source>.md/.json
```

The pre-match price is the last quote at least 5 minutes before the series' first game, using ChainCC timestamps; the markets trade in-play. Only aggregate statistics are written to `reports/`.

## Bookmaker odds benchmark (OddsPapi, optional)

Compares pre-game model forecasts against closing bookmaker odds on held-out 2025–26 international series and cross-league games.

### 1. Getting an API key
- Obtain a free API key at [OddsPapi](https://oddspapi.io).
- Save the key into `.odds_api_key` in the repo root (gitignored, one line), or export the `ODDSPAPI_KEY` environment variable.

### 2. Fetching and benchmarking
```powershell
# 1. Fetch fixture listings and historical odds (caches raw JSON under data/odds/raw/)
.venv/Scripts/python -m lolworlds.cli odds-fetch --since 2025-01-01

# 2. Run offline benchmark (generates reports/odds_benchmark.md and .json)
.venv/Scripts/python -m lolworlds.cli odds-bench
```

Options:
- `odds-fetch`: `--books pinnacle,bet365` (up to 3 books; Pinnacle is primary), `--since YYYY-MM-DD`, `--until YYYY-MM-DD`, `--sport-id <id>`, `--tournament-ids <ids>`, `--min-interval <sec>` (polite rate limiting; default 1.5s), `--max-requests <n>`, `--list-only` (build index without requesting odds).
- `odds-bench`: `--snapshot <name>` (defaults to latest snapshot), `--book pinnacle`, `--bootstrap 2000`, `--seed 20261030`.

### 3. Redistribution rule (OddsPapi Terms)
- **Raw bookmaker odds must never be redistributed or committed.**
- All raw JSON responses and fixture index tables are cached strictly in `data/odds/` (gitignored).
- All generated reports (`reports/odds_benchmark.md`, `reports/odds_benchmark.json`) and committed code contain derived statistics only (paired bootstrap CIs, aggregate log-loss, Brier score, calibration slopes, reliability diagrams) — never raw prices or per-match odds tables.


## Routine operations

```bash
uv run lolworlds refresh                      # fetch -> backtest -> forecast -> draft (+deploy) -> in-game (+deploy), ~15 min
uv run lolworlds refresh --with backtest-tournament   # add slow optional steps by name
uv run lolworlds compare [--ref <commit>]     # key metrics + title odds now vs a git ref
```

- **Timings:** `refresh` prints an estimate for each step from the last run (`data/refresh_timings.json`). The Bayesian `backtest-bt` re-tune takes hours, so it never runs unless named.
- **Snapshots:** `fetch` never overwrites a snapshot. A second fetch on the same day becomes `YYYY-MM-DDTHHMM`.


## Data attribution

- ChainCC open data: CC BY 4.0.
- GPTilt / Leaguepedia: CC BY-SA 3.0.

## License

Code is released under the [MIT License](LICENSE).
