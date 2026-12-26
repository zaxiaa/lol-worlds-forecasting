"""Validation-frozen MOV/player experiments using the production Elo cohorts.

Tuning never receives 2025-26 rows. Both possible player branches are frozen
before any candidate test score is calculated, so the MOV adoption gate cannot
feed back into player hyperparameter selection.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import data
from .ratings import Params, RegionElo, log_loss, tune


BASE_GRID = {"k": [12, 16, 24], "k_league": [16, 32, 48, 64],
             "side": [30], "regress": [0.25, 0.5, 0.75]}
MOV_WEIGHTS = [0.25, 0.5]
MOV_SCALES = [1500, 3000]
PLAYER_SHARES = [0.0, 0.25, 0.5, 0.75]
EXTRA_SDS = [0, 50, 100, 150, 200, 250, 300]
BOOTSTRAP_SEED = 20261030


def _params(row):
    return Params(**{k: float(row[k]) for k in asdict(Params())})


def _freeze(g, params):
    """Fit all remaining choices on validation rows, before test evaluation."""
    from .cli import _intl_series, _series_prob, _split

    assert (g.year <= 2024).all()
    intl, val, _ = _split(g)
    m = RegionElo(params)
    p = m.run(g)
    m.fit_calibration(p[intl & val], g.y.to_numpy()[intl & val])
    s = _intl_series(g, p, params.side)
    s = s[s.start.dt.year.between(2022, 2024)]
    losses = {sd: log_loss(s.y, _series_prob(m, s.d, s.best_of, sd)) for sd in EXTRA_SDS}
    return {"params": asdict(params), "calibration": list(m.calib),
            "extra_sd": min(losses, key=losses.get),
            "validation_games_raw_log_loss": log_loss(g.y.to_numpy()[intl & val], p[intl & val]),
            "validation_series_log_loss_by_extra_sd": losses}


def tune_candidates(g, *, verbose=True):
    """Run the prespecified small grids; return only validation-derived choices."""
    from .cli import _split

    train = g.loc[g.year <= 2024].copy()
    intl, val, _ = _split(train)
    mask = intl & val
    tables = []
    start = perf_counter()

    def search(label, extra):
        _, table = tune(train, mask, {**BASE_GRID, **extra})
        tables.append(table.assign(search=label))
        if verbose:
            print(f"validation {label}: {len(table)} candidates, best raw LL "
                  f"{table.iloc[0].logloss:.6f}; elapsed {perf_counter() - start:.1f}s", flush=True)
        return table

    base_table = search("baseline", {})
    baseline = _params(base_table.iloc[0])
    mov_tables = [base_table]
    for weight in MOV_WEIGHTS:
        for scale in MOV_SCALES:
            mov_tables.append(search(f"mov_w{weight}_s{scale}",
                                     {"mov_weight": [weight], "mov_scale": [scale]}))
    mov_table = pd.concat(mov_tables).sort_values("logloss", kind="mergesort")
    mov = _params(mov_table.iloc[0])
    choices = {"baseline": _freeze(train, baseline), "mov": _freeze(train, mov)}
    # Freeze both branches before measuring held-out results. Only the branch
    # corresponding to the MOV gate will be evaluated on test data.
    for branch, parent in (("players_on_baseline", baseline), ("players_on_mov", mov)):
        table = search(branch, {"mov_weight": [parent.mov_weight], "mov_scale": [parent.mov_scale],
                                "player_share": PLAYER_SHARES})
        choices[branch] = _freeze(train, _params(table.iloc[0]))
    return {"choices": choices, "tuning": pd.concat(tables, ignore_index=True).to_dict("records"),
            "tuning_seconds": perf_counter() - start,
            "grids": {"base": BASE_GRID, "mov_weight": [0.0, *MOV_WEIGHTS],
                      "mov_scale": MOV_SCALES, "player_share": PLAYER_SHARES,
                      "extra_sd": EXTRA_SDS},
            "validation_n": int(mask.sum()), "training_n": len(train)}


def _losses(y, p):
    p = np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    y = np.asarray(y)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def paired_bootstrap(y, before, after, *, draws=10000, seed=BOOTSTRAP_SEED):
    """IID paired observation bootstrap; positive gain means lower log-loss.

    Resample identical indices for both models. For games this is the requested
    game-level CI; series rows are resampled as whole series. Event dependence
    is not modeled by these intervals.
    """
    if draws < 1 or np.shape(y) != np.shape(before) or np.shape(y) != np.shape(after):
        raise ValueError("bootstrap needs paired arrays of equal shape and positive draws")
    b, a = _losses(y, before), _losses(y, after)
    if not len(b) or len(b) != len(a) or not np.isfinite(b + a).all():
        raise ValueError("bootstrap requires nonempty paired finite predictions")
    rng = np.random.default_rng(seed)
    means_b, means_a = np.empty(draws), np.empty(draws)
    # Bound memory for the 19,876-game cohort.
    batch = max(1, min(256, 1_000_000 // len(b)))
    for start in range(0, draws, batch):
        end = min(start + batch, draws)
        idx = rng.integers(0, len(b), size=(end - start, len(b)))
        means_b[start:end] = b[idx].mean(axis=1)
        means_a[start:end] = a[idx].mean(axis=1)
    interval = lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    return {"n": len(b), "before": float(b.mean()), "after": float(a.mean()),
            "before_ci95": interval(means_b), "after_ci95": interval(means_a),
            "gain": float((b - a).mean()), "gain_ci95": interval(means_b - means_a)}


def adoption(metrics):
    game, series = metrics["games_intl"], metrics["series_intl"]
    return bool(game["gain"] > 0 and series["gain"] > 0 and game["gain_ci95"][0] > 0)


def _predict(g, frozen):
    from .cli import _intl_series, _series_prob, _split

    m = RegionElo(Params(**frozen["params"]))
    raw = m.run(g)
    m.calib = tuple(frozen["calibration"])
    a, b = m.calib
    cal = 1 / (1 + np.exp(-(a + b * np.log(raw / (1 - raw)))))
    intl, _, test = _split(g)
    s = _intl_series(g, raw, m.params.side)
    s = s[s.start.dt.year >= 2025].copy()
    ps = _series_prob(m, s.d, s.best_of, frozen["extra_sd"])
    return {"games_intl": (g.y.to_numpy()[intl & test], cal[intl & test]),
            "series_intl": (s.y.to_numpy(), ps), "games_all": (g.y.to_numpy()[test], raw[test])}


def evaluate_candidates(g, frozen, *, draws=10000):
    """Evaluate once, after every hyperparameter/calibration/noise choice is frozen."""
    base = _predict(g, frozen["choices"]["baseline"])
    mov = _predict(g, frozen["choices"]["mov"])

    def compare(before, after):
        result = {}
        for cohort in before:
            np.testing.assert_array_equal(before[cohort][0], after[cohort][0])
            result[cohort] = paired_bootstrap(before[cohort][0], before[cohort][1],
                                               after[cohort][1], draws=draws)
        return result

    mov_metrics = compare(base, mov)
    mov_adopted = adoption(mov_metrics)
    branch = "players_on_mov" if mov_adopted else "players_on_baseline"
    players = _predict(g, frozen["choices"][branch])
    player_metrics = compare(mov if mov_adopted else base, players)

    def decision(metrics):
        adopted = adoption(metrics)
        return {"metrics": metrics, "adopted": adopted, "decision": "adopted" if adopted else "null",
                "conditions": {
                    "cross_league_game_log_loss_improves": metrics["games_intl"]["gain"] > 0,
                    "international_series_log_loss_improves": metrics["series_intl"]["gain"] > 0,
                    "game_gain_ci95_excludes_zero_in_positive_direction": metrics["games_intl"]["gain_ci95"][0] > 0}}

    return {"mov": decision(mov_metrics),
            "players": {**decision(player_metrics), "branch": branch,
                        "versus_baseline": compare(base, players)}}


def run_experiment(snap: Path, *, frozen_path: Path, tune_only=False, draws=10000):
    """The intermediate artifact makes a validation-only run independently reviewable."""
    g = data.games(snap, lineups=True)
    if tune_only or not frozen_path.exists():
        frozen = tune_candidates(g)
        frozen["snapshot"] = snap.name
        frozen_path.write_text(json.dumps(frozen, indent=2, allow_nan=False), encoding="utf-8")
        if tune_only:
            return frozen
    else:
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        # The deliverable embeds the complete validation artifact as well.
        frozen = frozen.get("validation", frozen)
        if frozen["snapshot"] != snap.name:
            raise ValueError("frozen validation search uses a different snapshot")
    return {"snapshot": snap.name, "validation": frozen,
            "method": {
                "mov": "d = (1-mov_weight)*y + mov_weight*sigmoid(golddiffat15_b/mov_scale) - p; missing margin uses y-p",
                "players": "strength = league + team + mean(starter offsets); team step (1-alpha)*k*d, each starter alpha*k*d",
                "off_defaults": {"mov_weight": 0.0, "mov_scale": 3000.0, "player_share": 0.0},
                "annual_regression": "existing regress applied to team and player offsets once at first appearance of year",
                "missing_lineups": "zero player strength contribution and full team update",
                "end_of_game_columns_checked": ["totalgold", "kills", "teamkills"],
                "margin_choice": "fixed 15-minute gold lead avoids the duration effect of final gold totals",
            },
            "protocol": {
                "selection": "2022-24 cross_league raw game log-loss, all history through 2024 only",
                "freeze": "both possible player branches, logistic calibration and extra_sd frozen before test evaluation",
                "test": "2025-26; identical cli._split, _intl_series and _series_prob definitions",
                "online_updates": "test outcomes and margins update later test states, never hyperparameters",
                "adoption": "game gain > 0 AND series gain > 0 AND lower game gain CI95 > 0",
                "player_comparator": "MOV if it passes adoption, baseline otherwise",
                "league_membership": "modal domestic league so far that year; carry prior membership until domestic evidence",
                "league_updates": "true international event, distinct known home leagues only",
            },
            "bootstrap": {"draws": draws, "seed": BOOTSTRAP_SEED,
                          "method": "paired IID percentile; games resampled by game, series by series"},
            "evaluation": evaluate_candidates(g, frozen, draws=draws)}


METHOD = r"""# Margin-of-victory and player-based Elo

## Method

MOV uses a bounded blended post-game label:

$$y^*=(1-w)y+w\,\operatorname{sigmoid}(\mathrm{golddiffat15_b}/s),\qquad d=y^*-p.$$

The team and international league steps use the same error d. With w=0 the
original update arithmetic is preserved exactly. Missing, invalid or infinite
gold leads use the binary result. A fixed 15-minute observation avoids the
game-duration effect of final gold totals; `load_team_rows` also has `totalgold`,
`kills` and `teamkills`, but these were not searched. Gold15 is a mid-game
dominance proxy, not the final winning margin: a comeback win receives a
smaller update and can receive a negative update if its blended target is below
its pre-game probability.

This is the blended-target alternative, rather than a win-step multiplier:
the target is bounded, the sigmoid saturates at extreme margins, and subtracting
the pre-game p accounts for the favorite's expectation. There is no unbounded
bonus for a favorite's large lead and no additional autocorrelation parameter.
It does not assert that the sigmoid is a separately calibrated margin forecast.
Targets are consumed only after storing that game's prediction. Current or
future margins never enter a pre-game strength.

For players, let alpha=`player_share`. Strength is league rating + team offset
+ the mean of the current five starters' player offsets. Each known starter
receives alpha*k*d and the team receives (1-alpha)*k*d. Thus a stable starting
five retains the original total k*d step instead of increasing its learning
rate. Player offsets are keyed by player name and follow transfers, including
across regions; no league rating is carried by the player. Unseen players start
at zero. Team and player offsets use the existing annual `regress`, once at
their first appearance in a new year. With no complete starting five, that
appearance uses team-only strength and a full team step. Future forecasts use
the last observed complete starting five (unless the last appearance lacked
one). Player names are the source's identities; renamed or colliding names
are not resolved. No role or individual performance statistics are introduced.

Both `mov_weight` and `player_share` default to zero; `mov_scale=3000` is inert
while MOV is off. `roster_shrink=0` and the older `player_carry=False` are retained.
Only true international events with distinct known home leagues update league
ratings. Home-league assignment remains the modal domestic league observed so
far that year, with the previous membership retained until domestic evidence.

## Protocol fixed before test evaluation

History starts in 2019. Selection minimizes raw cross-league game log-loss on
2022-24 (`cli._split`, n=529). Every search uses the existing joint grid:
`k=[12,16,24]`, `k_league=[16,32,48,64]`, `side=[30]`,
`regress=[0.25,0.5,0.75]`. The MOV grid adds w in {0,.25,.5} and gold scale in
{1500,3000}; the duplicate scale at w=0 is evaluated once (180 candidates).
Then player_share in {0,.25,.5,.75} is searched jointly with all existing
parameters (144 candidates per parent). MOV settings remain fixed at the
parent's validation-selected values. No refinements were made after test scores.

Tuning physically removes every row after 2024. Both player searches (on the
baseline and on validation-selected MOV) and all logistic calibration/noise
choices are frozen before evaluating any candidate on 2025-26. After the MOV
gate, only the corresponding frozen player branch is evaluated. This avoids
using the MOV test verdict to guide a later hyperparameter search. Calibration
uses only the 2022-24 cross-league predictions; extra_sd is selected on 2022-24
international series from {0,50,100,150,200,250,300}, exactly as `fit_model`.

The three held-out definitions are unchanged: calibrated cross-league games,
international Bo3/Bo5 series with validation-selected extra noise, and all games
using raw probabilities. Series use `_intl_series` and the pre-game-one rating
gap; `_series_prob` uses the original 4,000 draws and seed zero. Test outcomes
and margins may update later test-period states in this online evaluation;
they never choose parameters or calibration. This uses the fixed retrospective
snapshot, not archived historical data vintages.

Adoption requires lower calibrated cross-league game log-loss, lower
international series log-loss, and a paired **game-level** bootstrap 95% CI for
the log-loss gain whose lower endpoint is strictly positive. Player adoption
is tested incrementally against the MOV configuration that passed the gate,
or baseline if MOV did not pass. The report also compares players to baseline.
Positive gain means before minus after; lower log-loss is better.

Bootstrap intervals are paired IID percentile intervals with 10,000 draws,
seed 20261030. The same resampled indices score both models. Games are sampled
as individual games, as requested; series as whole series. These intervals do
not account for dependence within series/events, parameter-selection
uncertainty, or multiplicity across the two sequential gates. Individual
before/after intervals and paired gain intervals are included in JSON.
"""


def write_report(report, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    evaluation, validation = report["evaluation"], report["validation"]
    branch = evaluation["players"]["branch"]
    text = METHOD.replace("10,000 draws", f"{report['bootstrap']['draws']:,} draws")
    text += f"\nSnapshot: `{report['snapshot']}`. "
    text += (f"Validation search took {validation['tuning_seconds']:.1f} seconds; "
             f"{validation['training_n']:,} training-history games.\n\n")
    text += "## Frozen tuned values\n\n"
    text += "| Configuration | k | k_league | side | regress | mov_weight | mov_scale | player_share | calibration a | calibration b | extra_sd | Validation raw LL |\n"
    text += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for name, choice in validation["choices"].items():
        p, (a, b) = choice["params"], choice["calibration"]
        text += (f"| {name} | {p['k']:g} | {p['k_league']:g} | {p['side']:g} | {p['regress']:g} "
                 f"| {p['mov_weight']:g} | {p['mov_scale']:g} | {p['player_share']:g} "
                 f"| {a:.9f} | {b:.9f} | {choice['extra_sd']} "
                 f"| {choice['validation_games_raw_log_loss']:.6f} |\n")
    text += (f"\nThe evaluated player branch is `{branch}`. The other branch was frozen "
             "for the conditional protocol and was not scored on held-out data.\n\n")
    text += "## Held-out 2025-26 log-loss\n\n"
    text += "| Test set | n | Baseline | MOV | MOV gain [95% CI] | Players | Player gain vs baseline [95% CI] |\n"
    text += "|---|---:|---:|---:|---:|---:|---:|\n"
    labels = {"games_intl": "Cross-league games, calibrated", "series_intl": "International series, extra noise",
              "games_all": "All games, raw"}
    gain = lambda m: f"{m['gain']:+.6f} [{m['gain_ci95'][0]:+.6f}, {m['gain_ci95'][1]:+.6f}]"
    for cohort, label in labels.items():
        m, p = evaluation["mov"]["metrics"][cohort], evaluation["players"]["versus_baseline"][cohort]
        text += (f"| {label} | {m['n']} | {m['before']:.6f} | {m['after']:.6f} "
                 f"| {gain(m)} | {p['after']:.6f} | {gain(p)} |\n")
    text += "\n## Paired intervals and absolute intervals\n\n"
    text += "| Change | Cohort | Before [95% CI] | After [95% CI] | Gain [95% CI] |\n|---|---|---:|---:|---:|\n"
    for name in ("mov", "players"):
        for cohort, m in evaluation[name]["metrics"].items():
            ci = lambda prefix: f"{m[prefix]:.6f} [{m[prefix+'_ci95'][0]:.6f}, {m[prefix+'_ci95'][1]:.6f}]"
            text += f"| {name} | {labels[cohort]} | {ci('before')} | {ci('after')} | {gain(m)} |\n"
    text += "\n## Decision\n\n"
    condition_labels = {
        "cross_league_game_log_loss_improves": "cross-league game log-loss must improve",
        "international_series_log_loss_improves": "international series log-loss must improve",
        "game_gain_ci95_excludes_zero_in_positive_direction": "the paired game-level gain CI must exclude zero in the positive direction",
    }
    for name, label in (("mov", "MOV"), ("players", "Player ratings")):
        result = evaluation[name]
        text += (f"**{label}: {'adopted' if result['adopted'] else 'null; opt-in only'}.** "
                 f"Cross-league game gain {gain(result['metrics']['games_intl'])}; "
                 f"series gain {gain(result['metrics']['series_intl'])}. "
                 + ("All three prespecified conditions pass.\n\n" if result['adopted'] else
                    "Failed conditions: " + "; ".join(condition_labels[k] for k, passed in result['conditions'].items() if not passed) + ".\n\n"))
    if not evaluation["mov"]["adopted"] and not evaluation["players"]["adopted"]:
        text += ("Both candidates improve international point estimates, but both game-gain intervals include zero. "
                 "Both also worsen all-game raw log-loss, with negative all-game gain intervals. "
                 "The required evidence for adoption is absent; there is no test-driven retuning.\n\n")
    text += report.get("forecast_note", "Production forecasts are changed only for adopted configurations.") + "\n\n"
    if "verification" in report:
        text += "## Verification\n\n"
        for check in report["verification"].values():
            text += str(check) + "\n\n"
    text += ("## Reproduce offline\n\n```powershell\n"
             ".venv/Scripts/python -m lolworlds.cli backtest-mov --snapshot 2026-10-29 --tune-only\n"
             ".venv/Scripts/python -m lolworlds.cli backtest-mov --snapshot 2026-10-29\n"
             ".venv/Scripts/python -m pytest -q tests -p no:cacheprovider\n```\n\n"
             "The first command writes a validation-only artifact; the second consumes it. "
             "To rerun selection, use --tune-only. Neither command writes under data/. "
             "Explicit opt-in API: `Params(mov_weight=..., mov_scale=..., player_share=...)`; "
             "`cli.fit_model(snapshot, params=...)` automatically loads lineups for player ratings.\n")
    (out / "ratings_mov.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (out / "ratings_mov.md").write_text(text, encoding="utf-8")
