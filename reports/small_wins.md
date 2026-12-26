# Small wins audit

Audited against `f6d5ed2b65b6193e9dedd4cc4b416e7f4675aa09`, using snapshot `2026-10-29` and the existing local frames. All work was offline, used `.venv/Scripts/python`, and finished within the 45-minute budget. `draft-train` ran twice. No packages were installed, raw data changed, or commits made.

## Changes made

| Files | Change | Measured benefit | Equality verification |
|---|---|---|---|
| `src/lolworlds/ratings.py` | Convert the three string columns to NumPy object arrays before the Elo loop. | Isolated full Elo pass: **1.43 → 0.80 s**; avoids repeated Arrow scalar boxing. | All **83,897** probabilities and every final rating-state field exactly equal to the preserved original implementation. |
| `src/lolworlds/draft/sequence.py` | Build role/lineup dictionaries once; replace `groupby.apply`, per-game `.loc`/`dropna`, and `iterrows` with tuple iteration. Preserve duplicate-champion overwrite order, missing-key handling, chronological sorting and fresh lineup dictionaries. | Isolated construction: **47.61 → 8.87 s**; profiled construction: **98.12 → 12.54 s**. | All **28,838** complete `GameDraft` objects equal, including actions, lineups, roles and Fearless series state. |
| `src/lolworlds/draft/{predict,value,train}.py` | Collect value rows from the pick model's pre-update store through an optional callback. Keep standalone value training available. | Feature-store updates **57,676 → 28,838**; cumulative update time **48.76 → 22.07 s**. | Original and extracted standalone value datasets exactly equal for **5,722** rows. New regression tests compare shared/separate pick matrices, labels, groups, metadata, value rows and final counters, including skipped bans, missing priors, incomplete drafts, duplicate IDs and equal timestamps; also check leakage boundaries. Saved models and reports match exactly. |
| `src/lolworlds/draft/train.py` | Reuse the same Elo map and final model for value rows and live context. | `elo_by_game` calls **2 → 1**; cumulative **12.03 → 6.74 s**, including the array-conversion improvement above. | Draft context, value pickle, pick weights and store pickle all byte-identical. |
| `src/lolworlds/ingame.py` | Index metadata once by normalized day and game number, retaining candidate order and existing ambiguity/adjacent-day rules. | Isolated matching: **7.69 → 3.84 s**; profiled matching: **16.77 → 7.47 s**. | All **2,643** identities from **2,899** index entries exactly equal to the original matcher; existing ambiguity/orientation tests pass. In-game reports, trajectories and saved models match on fresh reruns. |
| `src/lolworlds/{cli,ingame,region_styles,tournament_scale}.py`; six generated JSON reports listed below | Use compact JSON separators with the same strict finite-number handling and UTF-8 encoding. Compact both tournament writer variants. | **4,285,089 → 2,611,592 bytes**, saving **1,673,497 bytes (39.1%)** and **157,273 lines**. | All six reports have exact parsed-JSON equality to their original contents, with recursive type checks and identical `float.hex()` values. Readers use JSON parsing; dashboard AppTests also exercise compact JSON. |
| `src/lolworlds/{cli,ops}.py`, `src/lolworlds/draft/{app,predict,train}.py` | Remove three unused imports, unused `MODEL`, and unused `va_hit`. | Five dead items removed; the unused **7,620,380-element** boolean mask is no longer allocated. | Repository reference/AST audit, full tests, byte-identical training artifacts and report checks. |
| `src/lolworlds/livestats.py`, `tests/test_frames.py` | Share a required-metadata response check for league, schedule and event endpoints. | **Three** unchecked `None` indexing paths now raise an endpoint-specific `RuntimeError`. No speed claim. | Mocked tests cover all three unavailable responses and unchanged successful response identity/content; no network calls. |
| `explore/baselines.py` | Mark the prototype as superseded by production modules; retain it for `docs/feasibility.md` reproduction. | Clarifies maintenance status; no runtime change. | Docstring-only change. |

The six compacted reports are `ingame_curves_2026-10-29.json`, `region_styles.json`, `tournament_events.json`, `tournament_scale_events.json`, `tournament_backtest.json`, and `tournament_scale.json`.

Production/exploration code: **45 lines removed, 88 added (net +43)**. Tests add 103 lines, including the new 84-line shared-replay regression module. Generated JSON line removal is counted separately above.

## End-to-end timings

Each entry is one before/after wall-clock measurement with identical `cProfile` instrumentation, command defaults, data and environment. These are measured runs, not statistical benchmarks; filesystem caching and machine load can affect timings. Isolated comparisons above reuse the same loaded inputs and are unprofiled.

| Command | Before | After | Time reduction |
|---|---:|---:|---:|
| `backtest` | 76.18 s | 49.29 s | 35.3% |
| `forecast` | 18.87 s | 16.13 s | 14.5% |
| `draft-train` | 396.54 s | 258.84 s | 34.7% |
| `ingame-train` | 110.12 s | 99.28 s | 9.8% |
| Total | 601.71 s | 423.55 s | 29.6% |

The measurement harness ran each command as:

```powershell
.venv/Scripts/python -m cProfile -o .tmp-cache/small_wins/<before-or-after>-<command>.prof -m lolworlds.cli <command>
```

## Equality and validation

- Archived all 29 top-level `reports/*.json`, `*.csv` and `*.md` files before source edits and again after the four reruns. **23 are byte-identical; six differ only in JSON formatting and pass exact parsed equality**, including numeric types and float bit patterns. CSV and Markdown outputs are byte-identical.
- **All 10 saved model artifacts are byte-identical across fresh reruns**, including LightGBM weights, draft feature-store/value pickles, draft context, and in-game serving coefficients. Nine are regenerated by the commands; the legacy `data/models/ingame_wp.lgb` also remains unchanged.
- `lolworlds compare --ref HEAD` output is identical between fresh before/after runs. The delivered reports also show no metric changes against `HEAD`.
- `.venv/Scripts/python -m pytest -q tests -p no:cacheprovider`: **214 passed in 27.31 s**, including six new regression cases. `git diff --check` passes.

The existing checked-in in-game reports/models predate the local frame collection: the unchanged baseline already used **78,325** pro frames versus **45,537** in the checked-in report. Fresh runs were compared against the freshly generated baseline. After proving equality, the original tracked report/model contents were restored, then only JSON whitespace was compacted. Thus the delivered diff preserves every existing report/model number as well. Windows newline-only regeneration churn was also removed.

Local profile and equality artifacts were retained under an ignored local scratch directory during benchmarking (before/after report copies, SHA-256 manifests, timings, and `compare` logs).

## Proposed, not done

| Item | Risk | Reason deferred |
|---|---|---|
| Cache `FeatureStore.matchup_logit` between updates | Medium | Still **99.08 s** in the final draft profile. Requires correct invalidation for direct counter mutations and equal-time updates, plus protection against mutation of returned arrays. |
| Consolidate bootstrap/CI helpers across `pool_depth.py`, `early.py`, `region_styles.py`, `backtest_mov.py` | Medium | They use series-cluster refits, fixed-fit cluster losses, game resampling and paired IID resampling respectively. RNG consumption, weighting, missing-value rules and fitting failures differ; a common abstraction needs separate equivalence work. |
| Validate all forecast YAML fields and pairing/date relationships | Medium | `tournament_scale` already validates finiteness/range. A full schema would establish new acceptance/error behavior for existing configurations and optional fields; deserves a dedicated compatibility change. |
| Globally memoize `elo_by_game` | Medium | Parameters come from a rewritable report and the returned model is mutable. Request-local reuse is implemented; persistent caching needs explicit invalidation and ownership rules. |
| Remove unused public `ingame.fit_calibration` or serving calibration arguments | Medium | No current production caller found, but the callable/argument may serve external users. Removing that API needs a compatibility decision. |
| Change `tournament_scale.py`'s fixed snapshot default | Medium | Replacing a reproducible fixed input with the newest snapshot would change future no-argument outputs. |
| Rewrite model arithmetic, vectorize simulation, or parallelize fitting | High | Could change floating-point operation order, RNG order or fitted results. Outside this audit's output-preservation scope. |

Other audit findings: `dashboard.py` and `live_app.py` already import `chart_theme.py`; live team matching already reuses the in-game normalizer. No bare `except:` or confirmed unused CLI option was found. Runtime data/app paths already use source-anchored roots; prototype input paths are explicit caller-supplied paths. The broad per-match fetch exception intentionally isolates failed matches and was retained. Existing `data.games()` memoization, `cli._snap`, and `.gitattributes` were left intact. No `fetch`, `pro-frames`, `soloq-frames`, or `live` command was run.
