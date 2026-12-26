# Live draft assistant rebuild

Measured on 2026-10-31, Windows, Python 3.12, Streamlit 1.66.1, using the repository's deployed draft models. No model, training, evaluation, or engine code changed.

## Interaction and computation

Champion chips and the searchable champion selector lock immediately in callbacks. Undo, redo, skip ban and reset also use callbacks, with one normal rerun. The engine is a cached resource. Draft legality and next-action predictions remain on the fast path.

One background worker per cached engine computes forecasts. A polling Streamlit fragment reads completed futures without waiting for them. Superseded queued jobs are cancelled; already running computations can finish and populate the cache. Results are keyed by model instance, both teams, side, lineups, game number, Fearless settings/locks, the complete actions tuple, and rollout budget. Win probability and recommendations each use `st.cache_data`. The fragment checks the current draft before displaying a result. Until that state's estimate finishes, the headline explicitly says it is showing the ratings baseline.

With the default maximum of 48, early bans use 12 completions, middle steps 24, and late steps 48. Recommendations use at least eight completions per candidate. The headline reports Monte Carlo standard error. Recommendation changes are percentage points relative to the acting team's current estimate; their displayed error bound is candidate SE + current SE. These errors describe simulation noise, not model uncertainty.

## Layout and setup

The match selector comes first: current live Worlds match, upcoming matches, recent completed series, then Custom. Published event details and authoritative window metadata supply side defaults. Blue defaults to first pick unless an explicit first-pick field is available. Teams, sides, game, series length and score remain editable in Match setup. Refresh matches is explicit, keeping feed calls off champion interactions.

Game and series probability headlines sit above a blue-left/red-right board. Each side has five ban tiles and five pick tiles, numbered by the professional draft sequence and labelled with its team. The current tile has a side-coloured outline. Champion names remain visible over optional CDN backgrounds, so failed/offline icons leave readable text tiles. Ten probability buttons, search and draft controls follow the board. The small history chart uses the shared theme tokens, one probability axis and a team legend. On narrow screens the sides stack, blue first.

Advanced contains Fearless settings, editable locks, rollout budget and lineups. ChainCC supplies earlier picks first; missing games fall back to event-details game IDs and livestats participant champion IDs. The source and incomplete coverage are displayed. ChainCC rows for a selected feed series are date matched, avoiding stale locks from a previous encounter. In-game check-in links to Live; manual inputs are nested and calculate only when requested.

The weak draft effect is stated beside the estimates, with downloadable evidence from `reports/draft_strategy.md` and `reports/draft_early.md`: the held-out draft + ratings comparator has log-loss 0.635382 versus ratings-only 0.637151, and the tested strategic value extension failed its adoption gate.

## Latency

Offline AppTest measurements, real engine and real background rollouts. Feed calls are stubbed and Data Dragon uses the checked-in fixture. These are server click-to-emission timings, including AppTest event dispatch for the board measurement; they do not include browser paint or network transport. Cold startup is excluded.

| Measurement | Before median (range) | After median (range) |
| --- | ---: | ---: |
| Click to updated board | 4,033.6 ms (3,991.3–4,160.9) | 74.8 ms (71.0–84.9) |
| Callback to board plus next-action controls | Not separately captured | 92.7 ms (86.0–225.2) |
| Whole click rerun | 8,763.7 ms (8,694.2–9,351.7) | 120.2 ms (112.2–250.2) |
| Extra champion selection wait before Lock in | 6,822.2 ms (6,673.9–6,851.2) | Removed: selection locks directly |

Before: three consecutive ban steps using the original page. Its updated board appears only on the second explicit rerun, after another win-probability call. After: all 20 steps, alternating chip clicks and search selections, with forecasts running concurrently. Every measured updated board and next-action control emission stayed below 300 ms. Undo/redo to completed cached states also avoids another engine win-probability call.

Reproduce the after measurement, without network access or package installation:

```powershell
.venv/Scripts/python scripts/benchmark_draft_ui.py
```

## Offline verification

The suite covers all 20 steps through chips, search and a mixed flow; undo/redo including the completed draft; skipping bans; setup invalidation; cache reuse after revisiting a state and after dropping the future registry; changed lineups, locks, side and rollout budgets; slow blocked forecasts with responsive input; obsolete job cancellation; feed-derived editable locks; ChainCC-first fallback; stale-series rejection; side metadata; offline tiles in both themes; lazy manual check-in; unified navigation and legacy launchers.

The identity fixture contains all 173 engine champions, retaining only `id`, numeric `key`, and `name` from Riot's [16.21.1 catalog](https://ddragon.leagueoflegends.com/cdn/16.21.1/data/en_US/champion.json), fetched once after checking [versions.json](https://ddragon.leagueoflegends.com/api/versions.json). Runtime catalog copies live under the already gitignored `data/ddragon/`. Tests use the committed fixture and stub all network calls.

Cached wrappers are compared with direct real-engine calls at empty, partial and complete drafts, and recommendations are compared exactly. Engine outputs are numerically identical for the same draft and rollout count.

Validation command:

```powershell
.venv/Scripts/python -m pytest -q tests -p no:cacheprovider
```

Result: **371 passed, 1 skipped in 98.58 seconds**. `git diff --check` also passes.

No screenshots were taken; the layout is described above. No commit was created.
