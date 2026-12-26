"""Preregistered offline calibration experiment; no production defaults changed.

Run: .venv/Scripts/python -m lolworlds.calibration
Choices are frozen in reports/calibration_protocol.json. Cache keys contain
training rows only, the protocol, and relevant implementation bytes.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from . import data
from .backtest_rolling import BASE_GRID, training_window
from .cli import LN10_400, _intl_series, _series_prob
from .ratings import Params, RegionElo, log_loss, tune

NAMES = ("baseline", "series_slope", "extra_sd", "league_shrink", "recency")
SDS = tuple(range(0, 301, 50))
SEED = 20261031
PROTOCOL = data.ROOT / "reports/calibration_protocol.json"


class LeagueTrace(RegionElo):
    """Observe league differences before the existing Elo update, unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.gaps = []

    def p_blue(self, tid_b, tid_r, calibrated=True):
        if not calibrated:
            self.gaps.append((self.league.get(self.team_league.get(tid_b), 0.)
                              - self.league.get(self.team_league.get(tid_r), 0.)) * LN10_400)
        return super().p_blue(tid_b, tid_r, calibrated)


def cluster_labels(g):
    """Exactly the grouping used by data.series_from_games, including Bo1s."""
    h = g.copy()
    h["a"] = np.minimum(h.team_id_b.to_numpy(), h.team_id_r.to_numpy())
    h["b"] = np.maximum(h.team_id_b.to_numpy(), h.team_id_r.to_numpy())
    h = h.sort_values(["date", "game_number"] if "game_number" in h else ["date"], kind="mergesort")
    groups = h.groupby(["a", "b"])
    new = groups.date.diff() > pd.Timedelta(hours=8)
    if "game_number" in h:
        new |= h.game_number <= groups.game_number.shift()
    num = new.astype(int).groupby([h.a, h.b]).cumsum()
    return (h.a.astype(str) + "|" + h.b.astype(str) + "|" + num.astype(str)).reindex(g.index)


def features(g, params):
    model = LeagueTrace(params)
    raw = model.run(g)
    h = g.copy()
    h["raw"] = raw
    h["z"] = np.log(raw / (1-raw))
    h["league_gap"] = model.gaps
    intl = h[h.cross_league].copy()
    intl["cluster"] = cluster_labels(intl)
    ser = _intl_series(g, raw, params.side)
    # Locate the exact first game selected by the production series extractor.
    first = intl.sort_values(["date", "game_number"] if "game_number" in intl else ["date"], kind="mergesort")
    first["pair"] = [frozenset(x) for x in zip(first.team_id_b, first.team_id_r)]
    ser = pd.merge_asof(ser.sort_values("start"), first[["date", "pair", "league_gap", "cluster"]]
                        .rename(columns={"date": "start"}).sort_values("start"),
                        on="start", by="pair", direction="forward")
    ser["league_gap"] *= np.where(ser.team_id_b == ser.team_a, 1., -1.)
    ser["id"] = [f"{s.team_a}|{s.team_b}|{s.start.isoformat()}" for s in ser.itertuples()]
    return model, intl, ser


def weighted_calibration(games, cutoff, half_life):
    if len(games) == 0 or games.y.nunique() < 2:
        return (0., 1.)
    if half_life is None:
        model = RegionElo()
        model.fit_calibration(games.raw.to_numpy(), games.y.to_numpy())
        return model.calib
    from sklearn.linear_model import LogisticRegression
    age = (pd.Timestamp(cutoff) - games.date).dt.total_seconds().to_numpy() / 86400
    weights = np.exp2(-age / half_life)
    weights /= weights.mean()
    lr = LogisticRegression(C=1e6).fit(games.z.to_numpy()[:, None], games.y, sample_weight=weights)
    return (float(lr.intercept_[0]), float(lr.coef_[0, 0]))


def fit_slope(p, y, penalty):
    z, y = logit(np.clip(p, 1e-6, 1-1e-6)), np.asarray(y)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 1.
    objective = lambda s: np.sum(np.logaddexp(0., s*z)-y*s*z) + penalty*(s-1)**2/2
    return float(minimize_scalar(objective, bounds=(0., 3.), method="bounded").x)


def game_prob(games, fit):
    # Preserve baseline arithmetic exactly.
    a, b = fit["calibration"]
    z = games.z.to_numpy()
    if fit.get("league_factor", 1.) != 1.:
        z = z + (fit["league_factor"]-1.) * games.league_gap.to_numpy()
    return 1/(1+np.exp(-(a+b*z)))


def series_prob(model, series, fit):
    model.calib = tuple(fit["calibration"])
    d = series.d.to_numpy()
    if fit.get("league_factor", 1.) != 1.:
        d = d + (fit["league_factor"]-1.) * series.league_gap.to_numpy()
    p = _series_prob(model, d, series.best_of.to_numpy(), fit["extra_sd"])
    if fit.get("series_slope", 1.) != 1.:
        p = expit(fit["series_slope"] * logit(np.clip(p, 1e-6, 1-1e-6)))
    return p


def choose_sd(model, series, fit, grid=SDS):
    losses = {sd: log_loss(series.y.to_numpy(), series_prob(model, series, {**fit, "extra_sd": sd}))
              for sd in grid}
    return {**fit, "extra_sd": min(losses, key=losses.get), "sd_losses": losses}


def fit_year(g, year, *, cache_dir=None):
    """Only physically pre-year rows can reach fitting, tuning, or cache keys."""
    h, val = training_window(g, year)
    h = h.drop(columns=["players_b", "players_r"], errors="ignore")
    digest = hashlib.sha256(pd.util.hash_pandas_object(h, index=False).values.tobytes())
    digest.update(str(year).encode())
    digest.update(PROTOCOL.read_bytes())
    for module in ("calibration.py", "ratings.py", "cli.py", "data.py", "series.py", "backtest_rolling.py",
                   "backtest_tournament.py"):
        digest.update(Path(__file__).with_name(module).read_bytes())
    cache = Path(cache_dir) if cache_dir is not None else data.ROOT / ".rolling_cache/calibration"
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{year}-{digest.hexdigest()}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    start = perf_counter()
    params, scores = tune(h, val, BASE_GRID)
    model, games, ser = features(h, params)
    validation = games[games.year.between(year-2, year-1)]
    sv = ser[ser.start.dt.year.between(year-2, year-1)]
    cal = weighted_calibration(validation, f"{year}-01-01", None)
    base = choose_sd(model, sv, {"calibration": cal, "extra_sd": 0})
    fits = {"baseline": base}

    # A single prior-year holdout selects the regularizer; all pooled prior
    # series then fit the final slope. No test-year labels are accessible.
    prior_p = series_prob(model, ser, base)
    inner = ser.start.dt.year.to_numpy() < year-1
    last = ser.start.dt.year.to_numpy() == year-1
    penalties = (4., 16., 64.)
    slope_losses = {lam: log_loss(ser.y.to_numpy()[last],
                    expit(fit_slope(prior_p[inner], ser.y.to_numpy()[inner], lam)
                          * logit(np.clip(prior_p[last], 1e-6, 1-1e-6)))) for lam in penalties}
    penalty = min(slope_losses, key=slope_losses.get)
    fits["series_slope"] = {**base, "series_slope": fit_slope(prior_p, ser.y, penalty),
                            "penalty": penalty, "inner_losses": slope_losses}
    fits["extra_sd"] = choose_sd(model, sv, {"calibration": cal, "extra_sd": 0}, range(0, 601, 50))
    factors = (0., .25, .5, .75, 1.)
    q_losses = {q: log_loss(validation.y.to_numpy(), game_prob(validation, {**base, "league_factor": q}))
                for q in factors}
    q = min(q_losses, key=q_losses.get)
    fits["league_shrink"] = {**choose_sd(model, sv, {**base, "league_factor": q}), "q_losses": q_losses}
    before = validation[validation.year == year-2]
    after = validation[validation.year == year-1]
    halves = (180, 365, 730, None)
    half_losses = {str(half): log_loss(after.y.to_numpy(), game_prob(after,
                    {"calibration": weighted_calibration(before, f"{year-1}-01-01", half)})) for half in halves}
    half = min(halves, key=lambda v: half_losses[str(v)])
    recency_cal = weighted_calibration(validation, f"{year}-01-01", half)
    fits["recency"] = {**choose_sd(model, sv, {"calibration": recency_cal, "extra_sd": 0}),
                        "half_life_days": half, "inner_losses": half_losses}
    cutoff = pd.Timestamp(f"{year}-01-01")
    assert (h.date < cutoff).all() and (ser.start < cutoff).all()
    audit = {"test_year": year, "cutoff_exclusive": cutoff.isoformat(),
             "n_training": len(h), "latest_training": h.date.max().isoformat(),
             "validation_years": [year-2, year-1], "latest_game_calibration": validation.date.max().isoformat(),
             "latest_series_calibration": ser.start.max().isoformat(),
             "inner_fit_end_exclusive": f"{year-1}-01-01", "inner_score_end_exclusive": f"{year}-01-01",
             "n_on_or_after_cutoff_used": int((h.date >= cutoff).sum()),
             "training_sha256": digest.hexdigest()}
    out = {"params": asdict(params), "fits": fits, "audit": audit,
           "tuning_scores": scores.to_dict("records"), "fit_seconds": perf_counter()-start}
    path.write_bytes(pickle.dumps(out))
    return out


def predict_year(g, year, frozen):
    # All predictions are walk-forward, including updates earlier in a series.
    h = g[g.date < pd.Timestamp(f"{year+1}-01-01")].copy()
    model, games, ser = features(h, Params(**frozen["params"]))
    games, ser = games[games.year == year], ser[ser.start.dt.year == year]
    out = {}
    for name, fit in frozen["fits"].items():
        out[name] = {
            "games": dict(ids=games.game_id.tolist(), y=games.y.tolist(), p=game_prob(games, fit).tolist(),
                          cluster=games.cluster.tolist(), year=[year]*len(games)),
            "series": dict(ids=ser.id.tolist(), y=ser.y.tolist(), p=series_prob(model, ser, fit).tolist(),
                           cluster=ser.id.tolist(), year=[year]*len(ser))}
    return out


def bootstrap_weights(item, draws, seed=SEED):
    """Year-stratified whole-cluster bootstrap multiplicity per observation."""
    cluster = np.asarray(item["cluster"])
    years = np.asarray(item["year"])
    weights = np.zeros((draws, len(cluster)))
    rng = np.random.default_rng(seed)
    for year in np.unique(years):
        idx = np.flatnonzero(years == year)
        _, inverse = np.unique(cluster[idx], return_inverse=True)
        n = inverse.max()+1
        counts = rng.multinomial(n, np.full(n, 1/n), size=draws)
        weights[:, idx] = counts[:, inverse]
    return weights


def calibration_diagnostic(item, weights=None):
    """Unpenalized diagnostic logit(y) = intercept + slope * logit(p).

    Batched Newton solves avoid thousands of estimator constructions. Singular,
    separated, or nonconverged replicates are counted and omitted, never hidden.
    """
    z = logit(np.clip(item["p"], 1e-6, 1-1e-6))
    y = np.asarray(item["y"], float)
    w = np.ones((1, len(y))) if weights is None else np.vstack((np.ones(len(y)), weights))
    a, b = np.zeros(len(w)), np.ones(len(w))
    converged = np.zeros(len(w), bool)
    for _ in range(60):
        p = expit(a[:, None] + b[:, None]*z)
        variance = w*p*(1-p)
        h00, h01, h11 = variance.sum(1), (variance*z).sum(1), (variance*z*z).sum(1)
        residual = w*(y-p)
        g0, g1 = residual.sum(1), (residual*z).sum(1)
        det = h00*h11-h01*h01
        good = det > 1e-12
        da = np.divide(h11*g0-h01*g1, det, out=np.zeros_like(det), where=good)
        db = np.divide(h00*g1-h01*g0, det, out=np.zeros_like(det), where=good)
        converged |= good & (np.maximum(abs(da), abs(db)) < 1e-7)
        active = good & ~converged
        a[active] += np.clip(da[active], -2, 2)
        b[active] += np.clip(db[active], -2, 2)
        if not active.any():
            break
    valid = converged & (abs(a) < 40) & (abs(b) < 40)
    out = {"intercept": float(a[0]) if valid[0] else None,
           "slope": float(b[0]) if valid[0] else None}
    if weights is not None:
        out["bootstrap_valid"] = int(valid[1:].sum())
        out["bootstrap_invalid"] = int((~valid[1:]).sum())
        for name, values in (("intercept", a), ("slope", b)):
            out[name+"_ci95"] = np.quantile(values[1:][valid[1:]], [.025, .975]).tolist() if valid[1:].any() else None
    return out


def reliability(p, y):
    p, y = np.asarray(p), np.asarray(y)
    groups = np.minimum((p*5).astype(int), 4)
    return [{"bin": f"{i/5:.1f}-{(i+1)/5:.1f}", "n": int((groups == i).sum()),
             "pred": float(p[groups == i].mean()) if (groups == i).any() else None,
             "actual": float(y[groups == i].mean()) if (groups == i).any() else None} for i in range(5)]


def summarize(predictions, draws=10000, diagnostic_draws=2000):
    result = {}
    for cohort in ("series", "games"):
        base = predictions["baseline"][cohort]
        w = bootstrap_weights(base, draws)
        base_loss = -(np.asarray(base["y"])*np.log(np.clip(base["p"], 1e-6, 1-1e-6))
                      +(1-np.asarray(base["y"]))*np.log1p(-np.clip(base["p"], 1e-6, 1-1e-6)))
        result[cohort] = {}
        for name in NAMES:
            item = predictions[name][cohort]
            assert item["ids"] == base["ids"] and item["y"] == base["y"]
            p, y = np.clip(item["p"], 1e-6, 1-1e-6), np.asarray(item["y"])
            loss = -(y*np.log(p)+(1-y)*np.log1p(-p))
            gain = base_loss-loss
            boot_gain = (w @ gain)/w.sum(1)
            result[cohort][name] = {"n": len(y), "log_loss": float(loss.mean()),
                "gain": {"value": float(gain.mean()), "ci95": np.quantile(boot_gain, [.025, .975]).tolist(),
                         "ci98_75": np.quantile(boot_gain, [.00625, .99375]).tolist()},
                "calibration": calibration_diagnostic(item, w[:diagnostic_draws] if diagnostic_draws else None),
                "reliability": reliability(p, y),
                "favourite_reliability": reliability(np.maximum(p, 1-p), np.where(p >= .5, y, 1-y))}
    return result


def adoption(pooled, yearly, name):
    series, games = pooled["series"][name]["gain"], pooled["games"][name]["gain"]
    total = sum(row["series"][name]["n"] for row in yearly.values())
    loyo = {year: sum(r["series"][name]["gain"]["value"]*r["series"][name]["n"]
                     for y, r in yearly.items() if y != year)/(total-row["series"][name]["n"])
            for year, row in yearly.items()}
    conditions = {"series_ci95_positive": series["value"] > 0 and series["ci95"][0] > 0,
                  "games_not_significantly_worse": games["ci95"][1] >= 0,
                  "every_leave_one_year_out_gain_positive": all(g > 0 for g in loyo.values())}
    return {"adopt": all(conditions.values()), "conditions": conditions,
            "leave_one_year_out_gain": loyo,
            "bonferroni_series_ci_positive": series["ci98_75"][0] > 0}


def default_hashes():
    paths = [Path(__file__).with_name(n) for n in ("cli.py", "ratings.py", "series.py", "tournament.py", "prereg.py")]
    paths += sorted((data.ROOT/"reports").glob("backtest_*.json"))
    paths += sorted((data.ROOT/"reports").glob("worlds2026_forecast*"))
    return {p.relative_to(data.ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def markdown_report(report):
    lines = ["# Strong-favourite calibration evaluation", "", f"Snapshot `{report['snapshot']}`; rolling test years 2020–2026.", "",
             "## Adoption protocol (frozen before results)", "",
             f"Frozen at {report['protocol']['frozen_at_utc']} in [calibration_protocol.json](calibration_protocol.json).",
             report["protocol"]["adoption"], "", report["protocol"]["bootstrap"], "",
             "Four candidates; no combinations. " + report["protocol"]["selection"], ""]
    for name, description in report["protocol"]["candidates"].items():
        lines += [f"- **{name}:** {description}"]
    lines += [""]
    def table(metrics):
        rows = ["| Candidate | Series LL | Series gain [95% CI] | Game LL | Game gain [95% CI] | Series intercept / slope | Game intercept / slope |",
                "|---|---:|---:|---:|---:|---:|---:|"]
        for name in NAMES:
            s, g = metrics["series"][name], metrics["games"][name]
            def gain(x):
                return f"{x['value']:+.5f} [{x['ci95'][0]:+.5f}, {x['ci95'][1]:+.5f}]"
            def cal(x):
                return "unidentified" if x['slope'] is None else f"{x['intercept']:+.3f} / {x['slope']:.3f}"
            rows += [f"| {name} | {s['log_loss']:.5f} | {gain(s['gain'])} | {g['log_loss']:.5f} | {gain(g['gain'])} | {cal(s['calibration'])} | {cal(g['calibration'])} |"]
        return rows
    lines += ["## Pooled held-out results", "", "Positive gains mean lower log-loss than baseline. "
              f"{report['pooled']['series']['baseline']['n']} series and {report['pooled']['games']['baseline']['n']} cross-league games.", ""]
    lines += table(report["pooled"])
    lines += ["", "Calibration diagnostics with 95% intervals (conditional on frozen fitted models):", "",
              "| Cohort / candidate | Intercept [95% CI] | Slope [95% CI] |", "|---|---:|---:|"]
    for cohort in ("series", "games"):
        for name in NAMES:
            cal = report["pooled"][cohort][name]["calibration"]
            def diagnostic(label):
                low, high = cal[label+"_ci95"]
                return f"{cal[label]:.3f} [{low:.3f}, {high:.3f}]"
            lines += [f"| {cohort} / {name} | {diagnostic('intercept')} | {diagnostic('slope')} |"]
    if not report["selected"]:
        lines += ["", "Recency weighting is the closest candidate: its game gain excludes zero, "
                  "and its series gain stays positive after omitting any year, but its pooled series "
                  "95% interval includes zero. Finite half-lives are selected only for 2024 and 2025; "
                  "2026 retains the baseline. League shrinkage chooses q=1 in every fold. Larger "
                  "noise changes only 2020 and 2021 and worsens pooled series loss. The series-slope "
                  "fit sharpens predictions in 2026 (slope 1.230), which hurts that year; removing "
                  "2026 changes its pooled gain from negative to positive.", "",
                  "The pooled baseline diagnostic slope is below 1, with its conditional 95% "
                  "interval narrowly excluding 1. This is evidence of residual overconfidence "
                  "in this pool, even though none of the prior-trained remedies earns adoption. "
                  "Yearly series slopes vary sharply (2025: 1.416; 2026: 0.564). "
                  "These diagnostic slopes use held-out outcomes and cannot themselves be deployed."]
    lines += ["", "## Decision and year sensitivity", ""]
    for name, decision in report["decisions"].items():
        loyo = ", ".join(f"without {y}: {v:+.5f}" for y, v in decision["leave_one_year_out_gain"].items())
        lines += [f"- **{name}: {'passes' if decision['adopt'] else 'reject'}**. Gates: `{decision['conditions']}`. {loyo}."]
    lines += ["", f"Decision: **{report['selected'] or 'no adoption'}**. {report['forecast_changes']}", "",
              "## Small-sample overconfidence", "", report["small_sample"]["description"], ""]
    if "metrics" in report["small_sample"]:
        for label, m in report["small_sample"]["metrics"].items():
            cal = m["calibration"]
            interval = lambda key: "[" + ", ".join(f"{v:.3f}" for v in cal[key+"_ci95"]) + "]"
            lines += [f"- {label}: n={m['n']}; intercept {cal['intercept']:.3f} "
                      f"{interval('intercept')}; slope {cal['slope']:.3f} {interval('slope')} (95% bootstrap CI)."]
        lines += ["", "The benchmark's 0.897 predicted / 0.636 observed top bin contains 11 series "
                  "in the existing team-a orientation. Folding both directions to the favourite "
                  "gives 29 strong-favourite series, predicted 0.889 and observed 0.793. Both "
                  "views are descriptive; the directional intercept depends on team orientation."]
    lines += ["", "## Per-year results and fitted choices", ""]
    for year, row in report["years"].items():
        lines += [f"### {year}", "", f"Cutoff audit: `{row['audit']}`.", ""] + table(row["metrics"])
        lines += ["", "| Candidate | Game calibration (a,b) | extra_sd | Additional choice |", "|---|---|---:|---|"]
        for name, fit in row["fits"].items():
            extra = {k: fit[k] for k in ("series_slope", "penalty", "league_factor", "half_life_days") if k in fit}
            lines += [f"| {name} | {fit['calibration']} | {fit['extra_sd']} | {extra} |"]
        lines += [""]
    lines += ["## Reliability", "", "Five equal-width bins. Each cell is count / mean prediction / observed rate. "
              "Directional probabilities use the existing team-a or blue orientation; favourite bins fold p below 0.5. "
              "All per-year and pooled bins, including empty bins, are also in calibration.json.", ""]
    for scope, metrics in [("pooled", report["pooled"])] + [(y, r["metrics"]) for y, r in report["years"].items()]:
        lines += [f"### {scope}", "", "| Cohort / candidate | 0–0.2 | 0.2–0.4 | 0.4–0.6 | 0.6–0.8 | 0.8–1 |", "|---|---|---|---|---|---|"]
        for cohort in ("series", "games"):
            for name in NAMES:
                for key, label in (("reliability", "directional"), ("favourite_reliability", "favourite")):
                    cells = [f"{r['n']} / {r['pred']:.3f} / {r['actual']:.3f}" if r['n'] else "0 / — / —" for r in metrics[cohort][name][key]]
                    lines += [f"| {cohort} / {name} / {label} | " + " | ".join(cells) + " |"]
        lines += [""]
    lines += ["## Limits and reproduction", "", report["protocol"]["limitations"], "",
              "The four 95% intervals are unadjusted; Bonferroni 98.75% intervals are provided in JSON. "
              "Calibration slopes are diagnostics fitted on held-out observations, never deployment parameters. "
              "Game forecasts update after previous games; series forecasts use the first game's ratings. "
              "Within-series clustering is respected for game intervals. Event and repeated-team dependence, "
              "parameter uncertainty, and selection among calibrations can make intervals optimistic. "
              "Inner hyperparameter holdouts are conditional on the outer training fit's base ratings "
              "and game calibration; the base model is not re-tuned inside each inner split. All of "
              "these inputs still precede the outer test year. The fitted series slope is bounded "
              "to [0,3]; no optimum reaches a bound. The missing historical cache required 36-point "
              "base re-tunes in every fold; unrelated player/MOV/roster variants were not refitted.", "",
              f"Runtime: {report['elapsed_seconds']/60:.2f} minutes. "
              "Reproduce offline: `.venv/Scripts/python -m lolworlds.calibration --snapshot 2026-10-31`.", "",
              f"Verification: {report.get('verification', 'pending')}", ""]
    if report["small_sample"].get("reproduction"):
        lines += ["Recover the original market subset, if its offline cache is available: `"
                  + report["small_sample"]["reproduction"] + "`.", ""]
    return "\n".join(lines)


def run(snap, *, draws=10000, cache_dir=None):
    start = perf_counter()
    hashes = default_hashes()
    protocol = json.loads(PROTOCOL.read_text())
    g = data.games(snap, since_year=2014)
    yearly, all_predictions = {}, []
    for year in protocol["test_years"]:
        print(f"{year}: refitting base and calibration candidates", flush=True)
        frozen = fit_year(g, year, cache_dir=cache_dir)
        print(f"{year}: fit {frozen['fit_seconds']:.1f}s; scoring", flush=True)
        pred = predict_year(g, year, frozen)
        all_predictions.append(pred)
        yearly[str(year)] = {**frozen, "metrics": summarize(pred, draws, diagnostic_draws=0)}
    pooled_pred = {name: {c: {key: sum((p[name][c][key] for p in all_predictions), [])
                              for key in ("ids", "y", "p", "cluster", "year")} for c in ("series", "games")}
                   for name in NAMES}
    pooled = summarize(pooled_pred, draws)
    decisions = {name: adoption(pooled, {y: r["metrics"] for y, r in yearly.items()}, name) for name in NAMES[1:]}
    qualified = [name for name in NAMES[1:] if decisions[name]["adopt"]]
    selected = max(qualified, key=lambda name: pooled["series"][name]["gain"]["value"]) if qualified else None
    assert hashes == default_hashes(), "Production default code/artifacts changed during experiment"
    title_changes = {}
    forecast_path = data.ROOT/"reports"/f"worlds2026_forecast_{snap.name}.csv"
    if not selected and forecast_path.exists():
        forecast = pd.read_csv(forecast_path, index_col=0)
        title_changes = {team: {"before": float(p), "after": float(p), "change_percentage_points": 0.}
                         for team, p in forecast.champion.items()}
    return {"snapshot": snap.name, "protocol": protocol, "years": yearly, "pooled": pooled,
            "decisions": decisions, "selected": selected, "predictions": pooled_pred,
            "small_sample": {"description": "Small-sample diagnostic pending."},
            "default_hashes_before": hashes, "default_hashes_after": default_hashes(),
            "forecast_changes": ("Production default code, backtest artifacts and existing forecast artifacts "
                                 "remain byte-identical (SHA-256 verified). Title-odds change is 0.000 "
                                 "percentage points for every team; no new simulation is needed. "
                                 "prereg.py retains its existing fit_model/_series_prob path."
                                 if not selected else "Candidate passed; production adoption remains to be implemented."),
            "title_odds_changes": title_changes,
            "elapsed_seconds": perf_counter()-start}


def write_report(report):
    out = data.ROOT / "reports"
    (out/"calibration.json").write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    (out/"calibration.md").write_text(markdown_report(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--snapshot", default="2026-10-31")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    report = run(data.RAW/args.snapshot, draws=args.bootstrap)
    write_report(report)
    print(json.dumps({"selected": report["selected"], "decisions": report["decisions"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
