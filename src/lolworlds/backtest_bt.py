"""Validation-only BT tuning and evaluation using the existing Elo test cohorts."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from . import data
from .ratings import Params, RegionElo, log_loss
from .ratings_bt import BTParams, DynamicBT, series_probability, tune


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if not len(y) or not np.isfinite(p).all():
        raise ValueError("metrics require nonempty outcomes and finite predictions")
    reliability = []
    bins = np.minimum((p * 10).astype(int), 9)
    for i in range(10):
        m = bins == i
        reliability.append({"bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}", "n": int(m.sum()),
                            "mean_prediction": float(p[m].mean()) if m.any() else None,
                            "observed_rate": float(y[m].mean()) if m.any() else None})
    return {"n": len(y), "log_loss": log_loss(y, p), "brier": float(np.mean((p - y)**2)),
            "accuracy": float(np.mean((p > 0.5) == y)), "reliability": reliability}


def intl_series(g, trace):
    """Exactly _intl_series' cohort and first-game alignment, with BT moments.

    Do not invert the variance-integrated game probability to recover a latent
    gap: it is not the posterior mean. Carry that mean and variance explicitly.
    """
    from .cli import _intl_series

    s = _intl_series(g, np.full(len(g), 0.5), 0).drop(columns="d")
    first = g.assign(bt_mean=trace.diff_mean.to_numpy(), bt_var=trace.diff_var.to_numpy())
    first = first[first.cross_league].sort_values("date")
    first["pair"] = [frozenset(x) for x in zip(first.team_id_b, first.team_id_r)]
    first = first[["date", "pair", "bt_mean", "bt_var"]].rename(columns={"date": "start"})
    s = pd.merge_asof(s.sort_values("start"), first.sort_values("start"),
                      on="start", by="pair", direction="forward")
    if s[["bt_mean", "bt_var"]].isna().any().any():
        raise ValueError("an international series has no pre-series posterior")
    s["d"] = np.where(s.team_id_b == s.team_a, s.bt_mean, -s.bt_mean)
    return s


def _elo_reference(snap, g):
    """Replay the frozen champion, including its original calibration/noise."""
    from .cli import _intl_series, _series_prob

    path = data.ROOT / "reports" / f"backtest_{snap.name}.json"
    if not path.exists():
        raise FileNotFoundError(f"run the existing backtest first to freeze the Elo reference: {path}")
    ref = json.loads(path.read_text())
    model = RegionElo(Params(**ref["params"]))
    raw = model.run(g)
    model.calib = ref["calibration"]["a"], ref["calibration"]["b"]
    a, b = model.calib
    pred = 1 / (1 + np.exp(-(a + b * np.log(raw / (1 - raw)))))
    series = _intl_series(g, raw, model.params.side)
    series["p"] = _series_prob(model, series.d.to_numpy(), series.best_of.to_numpy(), ref["extra_sd"])
    return pred, series, ref


def fit_bt_model(snap: Path, verbose=True, retune=True, *, tuning_grid=None):
    """Return (fitted model, games, report, tuning table); never writes under data/."""
    from .cli import _split

    g = data.games(snap)
    intl, val, test = _split(g)
    cached = data.ROOT / "reports" / f"backtest_bt_{snap.name}.json"
    if tuning_grid is not None:
        # Allows a separately completed validation search to be evaluated once.
        grid = tuning_grid.sort_values("logloss")
        params = BTParams(**{k: float(grid.iloc[0][k]) for k in asdict(BTParams())})
    elif not retune and cached.exists():
        params, grid = BTParams(**json.loads(cached.read_text())["params"]), None
    else:
        params, grid = tune(g, progress=verbose)
    model = DynamicBT(params)
    t0 = perf_counter()
    trace = model.run(g)
    runtime = perf_counter() - t0
    series = intl_series(g, trace)
    series["p"] = series_probability(series.d, series.bt_var, series.best_of, params.side)
    sv = series.start.dt.year.between(2022, 2024)
    st = series.start.dt.year >= 2025
    elo_p, elo_series, reference = _elo_reference(snap, g)
    elo_test_series = elo_series[elo_series.start.dt.year >= 2025]
    cohort = ["team_a", "team_b", "start", "best_of", "y"]
    pd.testing.assert_frame_equal(series.loc[st, cohort].reset_index(drop=True),
                                  elo_test_series[cohort].reset_index(drop=True))
    games_bt = metrics(g.y[intl & test], trace.p_blue[intl & test])
    games_elo = metrics(g.y[intl & test], elo_p[intl & test])
    series_bt = metrics(series.y[st], series.p[st])
    series_elo = metrics(elo_test_series.y, elo_test_series.p)
    if not (np.isclose(games_elo["log_loss"], reference["test_games_intl"]["region_elo_calibrated"], atol=1e-10, rtol=0)
            and np.isclose(series_elo["log_loss"], reference["test_series_intl"]["with_extra_noise"], atol=1e-10, rtol=0)):
        raise ValueError("Elo replay does not reproduce the frozen reference")
    report = {
        "model": "dynamic_hierarchical_probit_bt", "snapshot": snap.name,
        "params": asdict(params), "units": "probit; process variances per day",
        "n_games": len(g), "walk_forward_seconds": runtime,
        "protocol": {
            "training_history": "all available games since 2019, strictly online",
            "tuning": "2022-24 cross_league game log-loss only; history truncated after 2024",
            "search": "seed 2026; default + 24 log-uniform draws + two coordinate passes (2.0, 1.4)",
            "game_test": "_split: cross_league and year >= 2025",
            "series_test": "_intl_series: cross_league rows, 8h gap, inferred Bo3/Bo5, start year >= 2025",
            "series_prediction": "first-game latent posterior; shared strength across all games, 40-node Gauss-Hermite",
            "league_membership": "modal observed domestic league in the season so far; carry previous membership until observed",
            "posterior_projection": "dense leagues and team/home-league covariance; conditional residual teams independent",
            "source_id_handling": "missing IDs keyed by team name; identical opponent IDs give side-only prediction, no rating update",
            "frozen_elo_reference": f"reports/backtest_{snap.name}.json",
        },
        "validation_games_intl": metrics(g.y[intl & val], trace.p_blue[intl & val]),
        "validation_series_intl": metrics(series.y[sv], series.p[sv]),
        "test_games_intl": {"n": games_bt["n"], "bt": games_bt, "region_elo_calibrated": games_elo},
        "test_series_intl": {"n": series_bt["n"], "bt_posterior": series_bt, "region_elo_extra_noise": series_elo},
        "by_test_year": {},
    }
    for year in sorted(g.loc[test, "year"].unique()):
        gm = intl & (g.year.to_numpy() == year)
        bs = series[series.start.dt.year == year]
        es = elo_series[elo_series.start.dt.year == year]
        report["by_test_year"][str(year)] = {
            "games_bt": metrics(g.y[gm], trace.p_blue[gm]), "games_elo": metrics(g.y[gm], elo_p[gm]),
            "series_bt": metrics(bs.y, bs.p), "series_elo": metrics(es.y, es.p),
        }
    if verbose:
        print(f"BT: {len(g):,} games in {runtime:.2f}s; test game LL {games_bt['log_loss']:.6f}, "
              f"series LL {series_bt['log_loss']:.6f}", flush=True)
    return model, g, report, grid


def write_report(report, out: Path):
    """Write the model derivation and measured head-to-head, not a canned verdict."""
    params = report["params"]
    games, series = report["test_games_intl"], report["test_series_intl"]
    rows = [("Games", "RegionElo, calibrated", games["region_elo_calibrated"]),
            ("Games", "Dynamic BT", games["bt"]),
            ("Bo3/Bo5 series", "RegionElo + fitted noise", series["region_elo_extra_noise"]),
            ("Bo3/Bo5 series", "Dynamic BT posterior", series["bt_posterior"])]
    table = "| Test set | Model | n | Log-loss | Brier | Accuracy |\n|---|---|---:|---:|---:|---:|\n"
    for cohort, name, m in rows:
        table += f"| {cohort} | {name} | {m['n']} | {m['log_loss']:.6f} | {m['brier']:.6f} | {m['accuracy']:.3%} |\n"
    wins_both = (games["bt"]["log_loss"] < games["region_elo_calibrated"]["log_loss"]
                 and series["bt_posterior"]["log_loss"] < series["region_elo_extra_noise"]["log_loss"])
    verdict = ("The BT challenger has lower held-out log-loss on both games and series. "
               "I recommend its posterior forecast for Worlds 2026, with the Elo forecast retained as a sensitivity check. "
               if wins_both else
               "Keep RegionElo as the Worlds 2026 production forecast. The BT challenger does not improve held-out "
               "log-loss on both games and series, so explicit uncertainty alone is not enough reason to replace the champion. ")
    text = r"""# Dynamic Bayesian paired-comparison challenger

## Model and inference

Strength is $s_i(t)=L_{h(i,t)}(t)+d_i(t)$. Independent latent innovations give
$L_l(t+\Delta)\sim N(L_l(t),q_L\Delta)$ and
$d_i(t+\Delta)\sim N(d_i(t),q_T\Delta)$, with elapsed time in days.
At each calendar-year boundary add $v_{L,season}$ and $v_{T,season}$ to the
corresponding innovation variances (including skipped years). Means do not
regress or reset. New league and team effects have independent zero-mean
Gaussian priors with variances $v_{L,0}$ and $v_{T,0}$.

This is the **probit / Thurstone variant** of Bradley-Terry:
$P(y=1\mid s_b,s_r)=\Phi(s_b-s_r+\gamma)$. The latent performance noise variance
is fixed to one, identifying the scale. If the current gap has mean $m$ and
variance $v$, its variance-integrated pre-game probability is exactly
$\Phi((m+\gamma)/\sqrt{1+v})$.

The filter maintains $q(L)\prod_i q(d_i\mid L_{h(i)})$, with a dense league
covariance $S$ and conditional $d_i=a_i+b_i L_{h(i)}+\epsilon_i$,
$\epsilon_i\sim N(0,r_i)$. This preserves team/league covariance; it is not
independent league and team rating noise. The joint strength covariance is
$HSH^T+\operatorname{diag}(r)$, where $H_{i,h(i)}=1+b_i$.

For a result let $u=2y-1$, $z=u(m+\gamma)/\sqrt{1+v}$ and
$\lambda=\phi(z)/\Phi(z)$. Define
$\alpha=u\lambda/\sqrt{1+v}$ and
$\beta=\lambda(\lambda+z)/(1+v)$. If $c=\operatorname{Cov}(x,s_b-s_r)$,
the exact tilted first two moments are $\mu^+=\mu+c\alpha$ and
$\Sigma^+=\Sigma-\beta cc^T$. The posterior is then projected into the
conditional family, retaining the dense league marginal and each participating
team's joint marginal with its home league. Independent random-walk propagation
is projected the same way, preserving each team deviation's marginal moments
and its covariance with its home league. Team diffusion is applied lazily.

This is assumed-density filtering, **not an exact Bayesian posterior**. Projection
discards residual team/team correlations and conditional dependence on other
leagues; uncertainty can consequently be understated. Each observation costs
$O(K^2+T)$ and storage is $O(K^2+T)$ for K leagues and T observed team identities,
without a dense T-by-T filter. The online loop uses numpy and Python's math
functions; vectorized forecast CDFs use the already installed SciPy.

`run(g)` returns pre-game probabilities, strength means/variances and gap
covariance, plus post-update marginal means/variances. `posterior(ids)` supplies
joint strength moments, and `advance_to(date)` adds time uncertainty without
observations. League membership uses only the domestic observations seen so far
(the same LTA/PCS aliases as the data layer); missing IDs use names. Twelve
source games with the same ID on both sides carry no strength evidence.

## Tuning and evaluation protocol

All games from 2019 onward inform sequential states, but hyperparameters are
selected **only by 2022-24 cross-league game log-loss**. The tuner physically
removes 2025-26 rows before preparing identities or running candidates. The
search is fixed in advance: seed 2026, the default plus 24 log-uniform candidates,
then two coordinate passes (factors 2.0 and 1.4, including side refinements).
The full candidate table is saved alongside the backtest. No extra noise or
probability recalibration is fitted to BT. Series are not a tuning target.

Game and series cohorts use `cli._split` and `cli._intl_series` unchanged.
Series use only the posterior before game one; their outcome-based best-of
inference, eight-hour grouping and side-neutral assumptions match the champion.
The shared gap is integrated with 40-node Gauss-Hermite quadrature **outside**
the best-of calculation. The frozen Elo params, calibration and extra_sd are
replayed; its test log-loss must match the existing report to 1e-10.
Test-period outcomes update later online states, as in Elo, but never tune
hyperparameters. These are snapshot-based retrospective evaluations, not a
claim to have archived historical data vintages.

## Tuned hyperparameters

"""
    text += "| Parameter | Value |\n|---|---:|\n"
    for name, value in params.items():
        text += f"| {name} | {value:.9g} |\n"
    text += (f"\nAll variances are in squared probit units; process rates are per day. "
             f"Side is in probit units. Validation game log-loss: {report['validation_games_intl']['log_loss']:.6f} "
             f"on {report['validation_games_intl']['n']} games. Full walk-forward: "
             f"{report['n_games']:,} games in {report['walk_forward_seconds']:.2f} seconds on this machine.\n\n"
             "## Held-out 2025-26 head-to-head\n\n" + table)
    text += "\n| Year | Games n | BT game LL | Elo game LL | Series n | BT series LL | Elo series LL |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for year, m in report["by_test_year"].items():
        text += (f"| {year} | {m['games_bt']['n']} | {m['games_bt']['log_loss']:.6f} | {m['games_elo']['log_loss']:.6f} "
                 f"| {m['series_bt']['n']} | {m['series_bt']['log_loss']:.6f} | {m['series_elo']['log_loss']:.6f} |\n")
    text += "\n## Reliability (equal-width bins)\n\nEmpty bins are omitted here and retained with null rates in JSON.\n\n"
    for cohort, name, m in rows:
        text += f"### {cohort}: {name}\n\n| Bin | n | Mean prediction | Observed win rate |\n|---|---:|---:|---:|\n"
        for b in m["reliability"]:
            if b["n"]:
                text += f"| {b['bin']} | {b['n']} | {b['mean_prediction']:.4f} | {b['observed_rate']:.4f} |\n"
        text += "\n"
    text += ("## Worlds 2026 recommendation\n\n" + verdict +
             "The existing default remains unchanged. The test contains only 417 games and 116 series, with dependent "
             "games within events and series; differences are descriptive, not proof of superiority. "
             "This approximation does not model rosters, Fearless depth, changing strengths within a tournament, "
             "or future side selection. Its Gaussian variance is conditional on fixed fitted hyperparameters, "
             "not uncertainty about those hyperparameters.\n\n"
             "For each BT tournament simulation, one correlated posterior strength vector is drawn and held fixed "
             "through Swiss and knockouts. Shared league uncertainty and retained team/league covariance are included; "
             "there is no fitted extra_sd and no second integration of game probabilities. The forecast's `rating` "
             "column is a posterior mean in native probit units, not Elo points.\n\n"
             "## Reproduce (offline, existing venv)\n\n```powershell\n"
             ".venv/Scripts/python -m lolworlds.cli backtest-bt --snapshot 2026-10-29\n"
             ".venv/Scripts/python -m lolworlds.cli forecast --model bt --snapshot 2026-10-29 --config config/worlds2026.yaml -n 20000\n"
             ".venv/Scripts/python -m pytest -q tests\n```\n")
    out.write_text(text, encoding="utf-8")
