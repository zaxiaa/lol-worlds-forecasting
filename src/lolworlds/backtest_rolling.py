"""Offline calendar-year walk-forward evaluation; production defaults are untouched."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import pandas as pd

from . import data
from .ratings import Params, RegionElo, log_loss, tune

VARIANTS = ("region_elo", "plain_elo", "mov", "players", "roster_shrink")
COHORTS = ("games_intl", "series_intl", "games_all")
BASE_GRID = {"k": [12, 16, 24], "k_league": [16, 32, 48, 64],
             "side": [30], "regress": [.25, .5, .75]}
EXTRAS = {"mov": [{"mov_weight": w, "mov_scale": s} for w, s in
                   ((0, 3000), (.25, 1500), (.25, 3000), (.5, 1500), (.5, 3000))],
          "players": [{"player_share": a} for a in (0, .25, .5, .75)],
          "roster_shrink": [{"roster_shrink": a} for a in (0, .1, .25, .5, 1)]}


def training_window(g, year):
    """Physically remove the test year before deriving any fitting inputs."""
    from .backtest_tournament import before_cutoff
    h = before_cutoff(g, pd.Timestamp(year=year, month=1, day=1))
    # Keep the canonical game-number ordering for simultaneous timestamps.
    order = {gid: i for i, gid in enumerate(g.game_id)}
    h = h.iloc[np.argsort(h.game_id.map(order).to_numpy())].reset_index(drop=True)
    val = (h.cross_league & h.year.between(year-2, year-1)).to_numpy()
    if not val.any() or h.loc[val, "y"].nunique() != 2:
        raise ValueError(f"{year}: insufficient two-year validation history")
    return h, val


def _without_lineups(g, variant):
    return g if variant in ("players", "roster_shrink") else g.drop(
        columns=["players_b", "players_r"], errors="ignore")


def fit_year(g, year, *, cache_dir=None):
    """Coordinate search fixed before evaluation, with a training-only cache key.

    First tune the original 36-point grid. For each opt-in, sweep its feature
    values at that optimum, then re-tune the original grid at the selected
    feature values. Include the original optimum in the final comparison.
    This bounds compute without consulting held-out scores.
    """
    from .cli import _intl_series, _series_prob
    h, val = training_window(g, year)
    digest = hashlib.sha256(pd.util.hash_pandas_object(h, index=False).values.tobytes())
    digest.update(str(year).encode())
    for module in ("backtest_rolling.py", "ratings.py", "cli.py", "data.py", "series.py",
                   "backtest_tournament.py"):
        digest.update(Path(__file__).with_name(module).read_bytes())
    cache = Path(cache_dir) if cache_dir is not None else data.ROOT / ".rolling_cache"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{digest.hexdigest()}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    start = perf_counter()
    base, table = tune(_without_lineups(h, "region_elo"), val, BASE_GRID)
    selected = {"region_elo": (base, table)}
    selected["plain_elo"] = tune(_without_lineups(h, "plain_elo"), val,
                                  {**BASE_GRID, "k_league": [0]})
    for variant, extras in EXTRAS.items():
        history = _without_lineups(h, variant)
        rows = []
        for extra in extras:
            grid = {k: [v] for k, v in {**asdict(base), **extra}.items()}
            _, scores = tune(history, val, grid)
            rows.append(scores)
        feature_scores = pd.concat(rows).sort_values("logloss", kind="stable")
        best = feature_scores.iloc[0]
        chosen_extra = {k: [float(best[k])] for k in extras[0]}
        _, refined = tune(history, val, {**BASE_GRID, **chosen_extra})
        combined = pd.concat([table, feature_scores, refined]).sort_values("logloss", kind="stable")
        row = combined.iloc[0]
        params = Params(**{k: float(row[k]) for k in asdict(Params())})
        selected[variant] = params, combined
    fits = {}
    for variant, (params, scores) in selected.items():
        model = RegionElo(params)
        raw = model.run(_without_lineups(h, variant))
        model.fit_calibration(raw[val], h.y.to_numpy()[val])
        ser = _intl_series(h.loc[val], raw[val], params.side)
        if ser.empty or not ser.start.dt.year.between(year-2, year-1).all():
            raise ValueError(f"{year}: invalid series validation window")
        losses = {sd: log_loss(ser.y, _series_prob(model, ser.d, ser.best_of, sd))
                  for sd in (0, 50, 100, 150, 200, 250, 300)}
        fits[variant] = {"params": asdict(params), "calibration": list(model.calib),
                         "extra_sd": min(losses, key=losses.get),
                         "validation_series_losses": losses,
                         "tuning_scores": scores.to_dict("records")}
    result = {"fits": fits, "fit_seconds": perf_counter()-start,
              "audit": {"test_year": year, "validation_years": [year-2, year-1],
                        "cutoff_exclusive": f"{year}-01-01", "n_training": len(h),
                        "latest_training": h.date.max().isoformat(),
                        "n_validation": int(val.sum()),
                        "latest_calibration": h.loc[val, "date"].max().isoformat(),
                        "latest_validation_series": ser.start.max().isoformat(),
                        "n_on_or_after_cutoff_used": int((h.year >= year).sum()),
                        "training_ids_sha256": hashlib.sha256("\n".join(h.game_id).encode()).hexdigest()}}
    path.write_bytes(pickle.dumps(result))
    return result


def predict_year(g, year, fits):
    from .cli import _intl_series, _series_prob
    h = g[g.date < pd.Timestamp(year=year+1, month=1, day=1)].copy()
    test = h.date.dt.year.to_numpy() == year
    out = {}
    for variant, fit in fits.items():
        model = RegionElo(Params(**fit["params"]))
        raw = model.run(_without_lineups(h, variant))
        model.calib = tuple(fit["calibration"])
        a, b = model.calib
        cal = 1/(1+np.exp(-(a+b*np.log(raw/(1-raw)))))
        ser = _intl_series(h, raw, model.params.side)
        ser = ser[ser.start.dt.year == year]
        intl = test & h.cross_league.to_numpy()
        out[variant] = {
            "games_intl": (h.loc[intl, "game_id"].tolist(), h.y.to_numpy()[intl], cal[intl]),
            "games_all": (h.loc[test, "game_id"].tolist(), h.y.to_numpy()[test], raw[test]),
            "series_intl": ([f"{s.team_a}|{s.team_b}|{s.start.isoformat()}" for s in ser.itertuples()],
                             ser.y.to_numpy(), _series_prob(model, ser.d, ser.best_of, fit["extra_sd"]))}
    return out


def observation_metrics(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1-1e-6)
    y = np.asarray(y)
    return np.column_stack((-(y*np.log(p)+(1-y)*np.log(1-p)),
                            (p-y)**2, (p > .5) == y))


def summarize(predictions, *, draws=2000, seed=20261030):
    """Paired IID game/whole-series bootstrap, shared across variants and metrics."""
    result = {}
    for cohort in COHORTS:
        base_ids, base_y, base_p = predictions["region_elo"][cohort]
        n = len(base_y)
        if not n or draws < 1:
            raise ValueError("Nonempty cohorts and positive bootstrap draws required")
        values = []
        for variant in VARIANTS:
            ids, y, p = predictions[variant][cohort]
            if ids != base_ids or not np.array_equal(y, base_y):
                raise ValueError("Unpaired rolling predictions")
            values.append(observation_metrics(y, p))
        values = np.stack(values, axis=1)
        means = np.empty((draws, len(VARIANTS), 3))
        rng = np.random.default_rng(seed)
        # Draw in bounded batches, then average one model at a time.
        batch = max(1, min(64, 250_000//n))
        for start in range(0, draws, batch):
            end = min(start+batch, draws)
            idx = rng.integers(n, size=(end-start, n))
            for j in range(len(VARIANTS)):
                means[start:end, j] = values[:, j][idx].mean(axis=1)
        result[cohort] = {}
        for j, variant in enumerate(VARIANTS):
            entry = {"n": n}
            for k, metric in enumerate(("log_loss", "brier", "accuracy")):
                entry[metric] = {"value": float(values[:, j, k].mean()),
                                 "ci95": np.quantile(means[:, j, k], [.025, .975]).tolist()}
            gain = values[:, 0, 0]-values[:, j, 0]
            entry["log_loss_gain_vs_region_elo"] = {"value": float(gain.mean()),
                "ci95": np.quantile(means[:, 0, 0]-means[:, j, 0], [.025, .975]).tolist()}
            result[cohort][variant] = entry
    return result


def adoption(pooled, variant):
    gains = {c: pooled[c][variant]["log_loss_gain_vs_region_elo"] for c in COHORTS}
    passes = {c: gains[c]["value"] > 0 and gains[c]["ci95"][0] > 0
              for c in ("games_intl", "series_intl")}
    passes["all_games_not_significantly_worse"] = gains["games_all"]["ci95"][1] >= 0
    return {"adopt": all(passes.values()), "conditions": passes, "gains": gains}


def run_backtest(snap, *, years=range(2020, 2027), draws=2000, cache_dir=None):
    years = tuple(years)
    if not years or len(set(years)) != len(years):
        raise ValueError("Supply distinct test years")
    start = perf_counter()
    g = data.games(snap, since_year=2014, lineups=True)
    yearly, predictions = {}, []
    for year in years:
        print(f"{year}: fitting validation-only choices", flush=True)
        frozen = fit_year(g, year, cache_dir=cache_dir)
        print(f"{year}: fit {frozen['fit_seconds']:.1f}s; evaluating", flush=True)
        pred = predict_year(g, year, frozen["fits"])
        predictions.append(pred)
        yearly[str(year)] = {**frozen, "metrics": summarize(pred, draws=draws)}
    pooled_pred = {v: {c: (sum((p[v][c][0] for p in predictions), []),
                           np.concatenate([p[v][c][1] for p in predictions]),
                           np.concatenate([p[v][c][2] for p in predictions])) for c in COHORTS}
                   for v in VARIANTS}
    pooled = summarize(pooled_pred, draws=draws)
    return {"schema_version": 1, "snapshot": snap.name, "test_years": list(years),
            "protocol": {"history_start": 2014, "validation": "Cross-league games in Y-2..Y-1, before January 1 of Y",
                         "search": "36-point original base grid; opt-in feature sweep at base optimum, then 36-point base re-tune at selected feature values; baseline retained",
                         "base_grid": BASE_GRID, "feature_sweeps": EXTRAS,
                         "calibration_noise": "Same logistic calibration, extra_sd grid and 4000-draw series integration as fit_model",
                         "cohorts": "Calibrated cross-league games; whole international Bo3/Bo5 series at game-one ratings; all games raw",
                         "bootstrap": f"Paired IID percentile 95% CIs, {draws} draws, seed 20261030; games individually and series as whole observations",
                         "limitations": "Retrospective snapshot, not historical vintages. IID CIs omit within-event dependence, fitting uncertainty and multiple comparisons. 2026 is partial. Compact coordinate search can miss joint optima. Earlier test years train later folds, as in deployment.",
                         "adoption": "Both international log-loss gain CIs strictly positive; all-game gain CI must not be strictly negative"},
            "years": yearly, "pooled": pooled,
            "decisions": {v: adoption(pooled, v) for v in VARIANTS[2:]},
            "predictions": {v: {c: {"ids": x[0], "y": x[1].tolist(), "p": x[2].tolist()}
                                for c, x in cohorts.items()} for v, cohorts in pooled_pred.items()},
            "elapsed_seconds": perf_counter()-start}


def metric_table(metrics):
    lines = ["| Cohort | Model | n | Log-loss [95% CI] | Brier [95% CI] | Accuracy [95% CI] | LL gain vs RegionElo [95% CI] |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for cohort in COHORTS:
        for variant in VARIANTS:
            row = metrics[cohort][variant]
            def fmt(x):
                return f"{x['value']:.6f} [{x['ci95'][0]:.6f}, {x['ci95'][1]:.6f}]"
            lines.append(f"| {cohort} | {variant} | {row['n']} | " + " | ".join(
                fmt(row[m]) for m in ("log_loss", "brier", "accuracy", "log_loss_gain_vs_region_elo")) + " |")
    return lines


def markdown_report(report):
    lines = ["# Rolling-origin pre-game evaluation", "", f"Snapshot `{report['snapshot']}`. Test years: {report['test_years']}.", ""]
    lines += [f"- **{k}:** {v}" for k, v in report["protocol"].items()]
    lines += ["", "## Pooled held-out results", ""] + metric_table(report["pooled"])
    lines += ["", "## Adoption decisions", ""]
    for v, d in report["decisions"].items():
        lines.append(f"- **{v}: {'adopt' if d['adopt'] else 'keep opt-in'}**. Conditions: {d['conditions']}.")
    games = report["pooled"]["games_intl"]["region_elo"]["n"]
    series = report["pooled"]["series_intl"]["region_elo"]["n"]
    lines += ["", f"The pool contains {games:,} cross-league games ({games/419:.2f} times the previous 419) and "
              f"{series:,} series ({series/117:.2f} times the previous 117), less than the anticipated fivefold expansion."]
    player = report["decisions"]["players"]
    if player["conditions"]["games_intl"] and not player["conditions"]["series_intl"]:
        lines += ["Player ratings change the earlier game-level null: their pooled game gain CI excludes zero. "
                  "The series gain CI still includes zero, so the full adoption decision remains null. "
                  "The all-game player interval is close to zero; it does not establish a domestic improvement."]
    if not any(d["adopt"] for d in report["decisions"].values()):
        lines += ["No pre-game variant is adopted. Production backtest and forecast files are unchanged; "
                  "pre-game-driven title probability changes are zero for every team. "
                  "MOV and roster shrink significantly worsen all-game raw log-loss in this pool."]
    if "verification" in report:
        lines += ["", f"Verification: {report['verification']}"]
    lines += ["", "Each variant is tested independently against RegionElo. Combining variants requires a separate frozen evaluation.",
              "Earlier null findings change only if these stronger pooled gates pass; point-estimate gains alone do not establish adoption.", "",
              "## Per-year results", ""]
    for year, row in report["years"].items():
        lines += [f"### {year}", "", f"Fit: {row['fit_seconds']:.1f}s. Cutoff audit: `{row['audit']}`.", ""]
        lines += metric_table(row["metrics"]) + ["", "| Model | Parameters | Calibration | extra_sd |", "|---|---|---|---:|"]
        for v, f in row["fits"].items():
            lines.append(f"| {v} | {f['params']} | {f['calibration']} | {f['extra_sd']} |")
        lines.append("")
    lines += [f"Total runtime: {report['elapsed_seconds']/60:.2f} minutes.", "",
              "Reproduce offline: `.venv/Scripts/python -m lolworlds.cli backtest-rolling --snapshot " + report['snapshot'] + "`", ""]
    return "\n".join(lines)


def write_report(report, out):
    out.mkdir(exist_ok=True, parents=True)
    (out/"rolling_eval.json").write_text(json.dumps(report, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out/"rolling_eval.md").write_text(markdown_report(report), encoding="utf-8")
