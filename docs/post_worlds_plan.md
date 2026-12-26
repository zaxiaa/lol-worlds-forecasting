# Post-Worlds 2026 checks (written 2026-10-31, before the knockouts)

These are fixed before the results exist, so they can't be tuned to them. Run
them after the final (Nov 15), on the first snapshot that contains it.

## 1. Pre-registered predictions
- **Command:** `uv run lolworlds prereg-score`.
- **Data:** the latest row logged before each series in `predictions/worlds2026.csv`.
- **Report:** log-loss for the model, Polymarket and Kalshi.
- **Reading:** with about 20 to 30 series, the results are a sanity check, not a significance test. Report them whatever they show.

## 2. Player-based ratings on series (rolling-origin, 2026 fold extended)
- **Command:** `uv run lolworlds backtest-rolling` on the new snapshot.
- **Rule:** the same adoption rule as before. Pooled cross-league game gain AND pooled international series gain must each have a 95% CI excluding 0, and all-game log-loss must not be significantly worse.
- **Prediction:** on 2020–26 data, the game gain was +0.0014 [+0.0001, +0.0028] and the series gain +0.0041 [−0.0002, +0.0084]. Adoption needs the series CI to clear 0 once the Worlds series are added.

## 3. Strategic draft features, picks-only routing
**Hypothesis:** duos, counter timing and flex help pick prediction, but not ban prediction.

**Test:**
- **Data:** new games only, 2026-11-01 to the end of Worlds; `draft/strategy.py` ablation harness; models frozen as of today.
- **Comparison:** the baseline model vs the same model with the selected features applied to pick steps only.
- **Rule:** adopt only if next-action log-loss on picks improves with a game-bootstrap CI excluding 0, and ban metrics are untouched by construction.
- **Caveat:** the sample is small (Worlds knockouts only, about 1,000 pick steps), so a null is the likely outcome. If it is, re-run in January on LCK/LPL Cup games.

## 4. Calibration of favourites
Any calibration change adopted before Worlds (`reports/calibration.md`) is checked on the Worlds series:
- **What:** the reliability of favourites with p > 0.75;
- **Scope:** reported for the model and both markets.
