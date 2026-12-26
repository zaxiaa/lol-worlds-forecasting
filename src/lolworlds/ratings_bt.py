"""Dynamic hierarchical paired-comparison ratings with Gaussian uncertainty.

This is the probit (Thurstone) variant of Bradley--Terry. The assumed-density
family is q(L) prod_i q(d_i | L_home(i)): league covariance is dense and each
team retains its covariance with its home league. Projection discards residual
team/team correlations and dependence on other leagues conditional on home.
No smoothing, future outcomes, or full-season membership counts are used.
The filtering loop uses only numpy and the Python standard library.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from math import erfc, exp, pi, sqrt

import numpy as np
import pandas as pd

from .data import INTERNATIONAL, LEAGUE_ALIASES
from .ratings import log_loss


@dataclass(frozen=True)
class BTParams:
    # Variances in squared probit units; process rates are per calendar day.
    team_process_var: float = 0.002
    league_process_var: float = 0.0001
    team_prior_var: float = 0.5
    league_prior_var: float = 1.0
    team_season_var: float = 0.3
    league_season_var: float = 0.05
    side: float = 0.1

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not np.isfinite(value) or (name != "side" and value < 0):
                raise ValueError(f"invalid {name}: {value}")
        if self.team_prior_var <= 0 or self.league_prior_var <= 0:
            raise ValueError("prior variances must be positive")


def _cdf(x: float) -> float:
    return 0.5 * erfc(-x / sqrt(2))


def _moments(mean: float, variance: float, y: int):
    """Predictive probability and first/negative-second log-Z derivatives."""
    scale = sqrt(1 + max(variance, 0.0))
    z = mean / scale
    signed = z if y else -z
    if signed < -10:
        # Inverse Mills ratio; avoids underflow for arbitrarily unlikely wins.
        a = -signed
        mills = a + 1 / a - 2 / a**3 + 10 / a**5 - 74 / a**7
    else:
        mills = exp(-0.5 * signed**2) / sqrt(2 * pi) / _cdf(signed)
    alpha = (1 if y else -1) * mills / scale
    beta = mills * (mills + signed) / scale**2
    return _cdf(z), alpha, max(beta, 0.0)


@dataclass
class _Games:
    index: pd.Index
    teams: list
    leagues: list
    blue: np.ndarray
    red: np.ndarray
    home_blue: np.ndarray
    home_red: np.ndarray
    days: np.ndarray
    years: np.ndarray
    y: np.ndarray

    def __len__(self):
        return len(self.y)


def prepare_games(g: pd.DataFrame) -> _Games:
    """Encode identities and *prefix-only* modal domestic league membership.

    data.home_leagues uses full-season membership, appropriate as fixed metadata
    for the existing Elo. Here even membership is causal, so editing a suffix
    (including its leagues or identities) cannot change earlier predictions.
    Missing source IDs are keyed by the displayed team name, not one NaN team.
    """
    dates = pd.to_datetime(g.date)
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("games must have valid dates in chronological order")
    outcomes = g.y.to_numpy()
    if not np.isin(outcomes, [0, 1]).all():
        raise ValueError("game outcomes must be zero or one")
    teams, leagues, home, counts = {}, {}, {}, {}
    blue, red, lb, lr = (np.empty(len(g), dtype=int) for _ in range(4))
    nb = g.get("team_name_b", pd.Series("blue", index=g.index)).to_numpy()
    nr = g.get("team_name_r", pd.Series("red", index=g.index)).to_numpy()
    rows = zip(g.team_id_b, g.team_id_r, nb, nr, g.year, g.league)
    for j, (tb, tr, name_b, name_r, yr, league) in enumerate(rows):
        league = LEAGUE_ALIASES.get(league, league)
        for tid, name, out_id, out_home in ((tb, name_b, blue, lb), (tr, name_r, red, lr)):
            tid = tid if pd.notna(tid) else ("missing_id", str(name))
            i = teams.setdefault(tid, len(teams))
            if pd.notna(league) and league not in INTERNATIONAL:
                c = counts.setdefault((i, int(yr)), Counter())
                c[league] += 1
                # On ties retain the earlier leader, avoiding arbitrary flips.
                current = home.get(i)
                if current is None or c[league] > c[current]:
                    home[i] = league
            h = home.get(i)
            out_id[j] = i
            out_home[j] = leagues.setdefault(h, len(leagues)) if h is not None else -1
    days = (dates - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
    return _Games(g.index, list(teams), list(leagues), blue, red, lb, lr,
                  days.to_numpy(), g.year.to_numpy(dtype=int), outcomes.astype(int))


class DynamicBT:
    """Online Gaussian ADF with an explicit correlated posterior.

    Conditional deviation d_i = offset_i + loading_i * L_home(i) + eps_i,
    eps_i ~ N(0, residual_var_i). Together with (league_mean, league_cov),
    this defines a positive-semidefinite joint posterior, not iid rating noise.
    Strength and covariance APIs use native probit units.
    """

    def __init__(self, params: BTParams | None = None):
        self.params = params or BTParams()
        self._reset([], [])

    def _reset(self, teams, leagues):
        self.team_index = {t: i for i, t in enumerate(teams)}
        self.league_index = {l: i for i, l in enumerate(leagues)}
        self.team_league = {}
        self._leagues = leagues
        nt, nl = len(teams), len(leagues)
        self.offset = np.zeros(nt)
        self.loading = np.zeros(nt)
        self.residual_var = np.full(nt, self.params.team_prior_var)
        self.home = np.full(nt, -1, dtype=int)
        self.last_day = np.full(nt, np.nan)
        self.last_year = np.zeros(nt, dtype=int)
        self.league_mean = np.zeros(nl)
        self.league_cov = np.eye(nl) * self.params.league_prior_var
        self._nt = self._nl = 0
        self.day = None
        self.year = None

    def _advance(self, day, year):
        if self.day is not None:
            if day < self.day:
                raise ValueError("cannot move a posterior backwards in time")
            q = ((day - self.day) * self.params.league_process_var
                 + (year - self.year) * self.params.league_season_var)
            if q and self._nl:
                # Independent league innovations preserve deviation means and
                # marginal variances. Reproject d_i | L_home onto the new L.
                ids = np.flatnonzero(self.home[:self._nt] >= 0)
                h = self.home[ids]
                old = self.league_cov[h, h]
                b = self.loading[ids]
                new_b = b * old / (old + q)
                self.offset[ids] += (b - new_b) * self.league_mean[h]
                self.residual_var[ids] += b * b * old * q / (old + q)
                self.loading[ids] = new_b
                ix = np.arange(self._nl)
                self.league_cov[ix, ix] += q
        self.day, self.year = day, year

    def advance_to(self, date):
        """Inflate uncertainty to a future time without observing outcomes."""
        date = pd.Timestamp(date)
        day = (date - pd.Timestamp("1970-01-01")) / pd.Timedelta(days=1)
        self._advance(float(day), date.year)

    def _team_drift(self, i):
        if np.isnan(self.last_day[i]):
            return 0.0
        return ((self.day - self.last_day[i]) * self.params.team_process_var
                + (self.year - self.last_year[i]) * self.params.team_season_var)

    def _touch(self, i, h):
        self._nt = max(self._nt, i + 1)
        if h >= 0:
            self._nl = max(self._nl, h + 1)
        self.residual_var[i] += self._team_drift(i)
        self.last_day[i], self.last_year[i] = self.day, self.year
        old_h = self.home[i]
        if old_h != h:
            b = self.loading[i]
            mean, var, cov = self.offset[i], self.residual_var[i], 0.0
            if old_h >= 0:
                mean += b * self.league_mean[old_h]
                var += b * b * self.league_cov[old_h, old_h]
                if h >= 0:
                    cov = b * self.league_cov[old_h, h]
            new_b = cov / self.league_cov[h, h] if h >= 0 else 0.0
            self.loading[i] = new_b
            self.offset[i] = mean - (new_b * self.league_mean[h] if h >= 0 else 0)
            self.residual_var[i] = max(var - new_b * cov, 1e-12)
            self.home[i] = h

    def _strength(self, i):
        h = self.home[i]
        if h < 0:
            return self.offset[i], self.residual_var[i]
        w = 1 + self.loading[i]
        return (self.offset[i] + w * self.league_mean[h],
                self.residual_var[i] + w * w * self.league_cov[h, h])

    def run(self, g: pd.DataFrame) -> pd.DataFrame:
        """Reset, walk forward, and return one trace row per input game.

        p_blue, mean_b/r, var_b/r, cov_br and diff_mean/var are BEFORE the
        current result. posterior_mean_b/r and posterior_var_b/r are after it.
        The fitted object holds the final joint posterior. Input must be sorted.
        """
        return self._run_prepared(prepare_games(g), trace=True)

    def _run_prepared(self, games: _Games, trace=False):
        self._reset(games.teams, games.leagues)
        out = np.empty((len(games), 13)) if trace else np.empty(len(games))
        rows = zip(games.blue, games.red, games.home_blue, games.home_red,
                   games.days, games.years, games.y)
        for n, (ib, ir, lb, lr, day, year, y) in enumerate(rows):
            self._advance(day, year)
            self._touch(ib, lb)
            self._touch(ir, lr)
            S = self.league_cov[:self._nl, :self._nl]
            m = self.league_mean[:self._nl]
            wb, wr = 1 + self.loading[ib], 1 + self.loading[ir]
            mb, vb = self._strength(ib)
            mr, vr = self._strength(ir)
            if ib == ir:
                # A few source rows label both academy squads with one ID.
                # Their strength difference is identically zero: no rating evidence.
                p = _cdf(self.params.side)
                out[n] = ((p, mb, mr, vb, vr, vb, 0, 0, mb, mr, vb, vr, day)
                          if trace else p)
                continue
            cov_br = wb * wr * S[lb, lr] if lb >= 0 and lr >= 0 else 0.0
            variance = max(vb + vr - 2 * cov_br, 0.0)
            p, alpha, beta = _moments(mb - mr + self.params.side, variance, y)
            # c = Cov(L, blue strength - red strength), including correlations
            # induced by previous international games.
            c = np.zeros(self._nl)
            if lb >= 0:
                c += wb * S[:, lb]
            if lr >= 0:
                c -= wr * S[:, lr]
            local = []
            for i, h, sign in ((ib, lb, 1), (ir, lr, -1)):
                b, r = self.loading[i], self.residual_var[i]
                mean = self.offset[i] + (b * m[h] if h >= 0 else 0.0)
                var = r + (b * b * S[h, h] if h >= 0 else 0.0)
                cd = sign * r + (b * c[h] if h >= 0 else 0.0)
                cross = b * S[h, h] - beta * cd * c[h] if h >= 0 else 0.0
                local.append((i, h, mean + alpha * cd, var - beta * cd**2, cross))
            m += alpha * c
            S -= beta * np.outer(c, c)
            for i, h, mean, var, cross in local:
                b = cross / S[h, h] if h >= 0 else 0.0
                self.loading[i] = b
                self.offset[i] = mean - (b * m[h] if h >= 0 else 0.0)
                self.residual_var[i] = max(var - b * cross, 1e-12)
            if trace:
                post_b, post_vb = self._strength(ib)
                post_r, post_vr = self._strength(ir)
                out[n] = (p, mb, mr, vb, vr, cov_br, mb - mr, variance,
                          post_b, post_r, post_vb, post_vr, day)
            else:
                out[n] = p
        self.team_league = {t: self._leagues[self.home[i]] if self.home[i] >= 0 else None
                            for t, i in self.team_index.items()}
        if not trace:
            return out
        return pd.DataFrame(out, index=games.index, columns=[
            "p_blue", "mean_b", "mean_r", "var_b", "var_r", "cov_br", "diff_mean", "diff_var",
            "posterior_mean_b", "posterior_mean_r", "posterior_var_b", "posterior_var_r", "day"])

    def strength(self, tid) -> float:
        """Posterior mean strength in probit units."""
        i = self.team_index.get(tid)
        return self._strength(i)[0] if i is not None else 0.0

    def strength_variance(self, tid) -> float:
        i = self.team_index.get(tid)
        if i is None:
            return self.params.team_prior_var + self.params.league_prior_var
        return self._strength(i)[1] + self._team_drift(i)

    def posterior(self, team_ids):
        """Return strength means and their full covariance, including shared leagues.

        Unknown teams are rejected: register their membership with observations
        before simulating so unrelated teams cannot silently share an unknown league.
        """
        ids = np.array([self.team_index[t] for t in team_ids], dtype=int)
        H = np.zeros((len(ids), len(self.league_index)))
        for row, i in enumerate(ids):
            if self.home[i] >= 0:
                H[row, self.home[i]] = 1 + self.loading[i]
        cov = H @ self.league_cov @ H.T
        # Repeated IDs denote the same random variable, not independent copies.
        residuals = np.array([self.residual_var[i] + self._team_drift(i) for i in ids])
        cov += (ids[:, None] == ids[None, :]) * residuals[:, None]
        return self.offset[ids] + H @ self.league_mean, (cov + cov.T) / 2

    def p_blue(self, blue, red):
        mean, cov = self.posterior([blue, red])
        variance = max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 0.0)
        return _cdf((mean[0] - mean[1] + self.params.side) / sqrt(1 + variance))

    def p_neutral(self, a, b):
        return 0.5 * (self.p_blue(a, b) + 1 - self.p_blue(b, a))

    def conditional_neutral(self, difference):
        """Conditional game probabilities after drawing strengths (no reintegration)."""
        from scipy.special import ndtr
        return 0.5 * (ndtr(difference + self.params.side) + ndtr(difference - self.params.side))


def series_probability(mean, variance, best_of, side, quadrature=40):
    """Integrate a series over one pre-series strength draw shared by all games."""
    from scipy.special import ndtr
    from .series import p_series

    nodes, weights = np.polynomial.hermite.hermgauss(quadrature)
    mean, variance, best_of = np.broadcast_arrays(mean, variance, best_of)
    d = mean.reshape(-1, 1) + np.sqrt(2 * np.maximum(variance.reshape(-1, 1), 0)) * nodes
    pg = 0.5 * (ndtr(d + side) + ndtr(d - side))
    out = np.empty(mean.size)
    for bo in np.unique(best_of):
        mask = best_of.ravel() == bo
        out[mask] = p_series(pg[mask], int(bo)) @ (weights / np.sqrt(np.pi))
    return out.reshape(mean.shape)


def tune(g: pd.DataFrame, candidates=24, seed=2026, progress=False):
    """Deterministic random search + coordinate refinement; never reads test rows.

    All games through 2024 update the filter, but only 2022--24 cross-league
    log-loss selects hyperparameters. No series outcomes enter selection.
    """
    history = g[g.year <= 2024]
    val = history.cross_league.to_numpy() & history.year.between(2022, 2024).to_numpy()
    if not val.any():
        raise ValueError("tuning needs 2022--24 cross-league games")
    games = prepare_games(history)
    rng = np.random.default_rng(seed)
    bounds = {
        "team_process_var": (0.0002, 0.012),
        "league_process_var": (0.000005, 0.002),
        "team_prior_var": (0.1, 2.0),
        "league_prior_var": (0.2, 3.0),
        "team_season_var": (0.01, 1.5),
        "league_season_var": (0.001, 0.5),
    }
    rows, seen = [], set()

    def evaluate(params):
        key = tuple(asdict(params).values())
        if key in seen:
            return
        seen.add(key)
        pred = DynamicBT(params)._run_prepared(games)
        score = log_loss(games.y[val], pred[val])
        rows.append({**asdict(params), "logloss": score})
        if progress:
            print(f"BT candidate {len(rows):3d}: validation log-loss {score:.6f}", flush=True)

    evaluate(BTParams())
    for _ in range(candidates):
        sample = {k: float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for k, (lo, hi) in bounds.items()}
        evaluate(BTParams(**sample, side=float(rng.uniform(-0.05, 0.25))))
    for factor in (2.0, 1.4):
        for key, (lo, hi) in bounds.items():
            best = min(rows, key=lambda r: r["logloss"])
            base = {k: best[k] for k in asdict(BTParams())}
            for mult in (1 / factor, factor):
                evaluate(BTParams(**{**base, key: float(np.clip(base[key] * mult, lo, hi))}))
        best = min(rows, key=lambda r: r["logloss"])
        base = {k: best[k] for k in asdict(BTParams())}
        for delta in (-0.05 / factor, 0.05 / factor):
            evaluate(BTParams(**{**base, "side": float(np.clip(base["side"] + delta, -0.05, 0.25))}))
    table = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    return BTParams(**{k: float(table.iloc[0][k]) for k in asdict(BTParams())}), table
