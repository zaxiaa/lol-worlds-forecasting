"""Region-aware Elo.

strength(team) = team_offset + league_rating[team's home league]
                 + mean(starters' player offsets), when opted in

Domestic games leave league ratings fixed. International games between
leagues also move the two league ratings, so one MSI upset shifts the
estimate for every team in that region. Plain Elo can't do that: leagues are
almost disconnected pools linked by a few hundred international games a year.

Everything is walk-forward: the prediction for game i only uses games < i.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import INTERNATIONAL


@dataclass
class Params:
    k: float = 24.0             # team offset step
    k_league: float = 8.0       # league rating step (cross-league games only)
    side: float = 30.0          # blue-side advantage, rating points
    regress: float = 0.25       # pull team offsets toward 0 at each new season
    roster_shrink: float = 0.0  # pull team offset toward 0 when starters change
    mov_weight: float = 0.0     # blend result with sigmoid(gold lead at 15 / scale)
    mov_scale: float = 3000.0   # gold units; irrelevant when mov_weight == 0
    player_share: float = 0.0   # fraction of team step assigned to each starter

    def __post_init__(self):
        for name in ("mov_weight", "player_share"):
            if not np.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if not np.isfinite(self.mov_scale) or self.mov_scale <= 0:
            raise ValueError("mov_scale must be finite and positive")


def _norm_lineup(pl) -> tuple[str, ...] | None:
    if pl is None or (isinstance(pl, float) and np.isnan(pl)):
        return None
    if isinstance(pl, tuple):
        if len(pl) == 5 and all(isinstance(x, str) and x for x in pl):
            return pl
        if len(pl) == 0:
            return None
    if isinstance(pl, dict):
        vals = tuple(str(v) for v in pl.values() if v is not None and pd.notna(v) and str(v) != "")
    else:
        vals = tuple(str(x) for x in pl if x is not None and pd.notna(x) and str(x) != "")
    return vals if len(vals) == 5 else None


def _extract_lineups(g: pd.DataFrame) -> tuple[np.ndarray | list | None, np.ndarray | list | None]:
    if "players_b" in g.columns and "players_r" in g.columns:
        return g["players_b"].to_numpy(dtype=object), g["players_r"].to_numpy(dtype=object)
    roles = ("top", "jng", "mid", "bot", "sup")
    if all(f"{r}_{s}" in g.columns for r in roles for s in ("b", "r")):
        return (list(zip(*(g[f"{r}_b"] for r in roles))),
                list(zip(*(g[f"{r}_r"] for r in roles))))
    if all(f"player{i}_{s}" in g.columns for i in range(1, 6) for s in ("b", "r")):
        return (list(zip(*(g[f"player{i}_b"] for i in range(1, 6)))),
                list(zip(*(g[f"player{i}_r"] for i in range(1, 6)))))
    return None, None


def roster_change_fraction(prev: tuple[str, ...], curr: tuple[str, ...]) -> float:
    """Fraction f in [0, 1] of the 5 starters in `curr` that changed from `prev`."""
    if prev == curr:
        return 0.0
    if len(set(prev)) == 5 and len(set(curr)) == 5:
        return (5 - len(set(prev) & set(curr))) / 5.0
    return sum(a != b for a, b in zip(prev, curr)) / 5.0


def roster_change_stats(g: pd.DataFrame) -> dict:
    """Walk-forward starter-change counts and average fraction f across `g`."""
    pb_col, pr_col = _extract_lineups(g)
    n = len(g)
    fb = np.zeros(n)
    fr = np.zeros(n)
    has_prev_b = np.zeros(n, dtype=bool)
    has_prev_r = np.zeros(n, dtype=bool)
    if pb_col is not None and pr_col is not None:
        last_roster: dict = {}
        for i, (tb, tr, pb, pr) in enumerate(
                zip(g.team_id_b.to_numpy(dtype=object), g.team_id_r.to_numpy(dtype=object), pb_col, pr_col)):
            for side_idx, (tid, pl) in enumerate(((tb, pb), (tr, pr))):
                lu = _norm_lineup(pl)
                if lu is None or pd.isna(tid):
                    continue
                prev = last_roster.get(tid)
                if prev is not None:
                    f = roster_change_fraction(prev, lu)
                    if side_idx == 0:
                        has_prev_b[i] = True
                        fb[i] = f
                    else:
                        has_prev_r[i] = True
                        fr[i] = f
                last_roster[tid] = lu
    any_change = (fb > 0) | (fr > 0)
    both_change = (fb > 0) & (fr > 0)
    all_prior = np.concatenate([fb[has_prev_b], fr[has_prev_r]])
    changed_f = all_prior[all_prior > 0]
    return {
        "n_games": n,
        "games_with_change": int(any_change.sum()),
        "games_both_change": int(both_change.sum()),
        "team_appearances_with_prior": int(len(all_prior)),
        "team_appearances_changed": int(len(changed_f)),
        "mean_f_changed": float(changed_f.mean()) if len(changed_f) else 0.0,
        "mean_f_all_prior": float(all_prior.mean()) if len(all_prior) else 0.0,
        "mean_f_game_changed": float((0.5 * (fb + fr))[any_change].mean()) if any_change.any() else 0.0,
        "mean_max_f_game_changed": float(np.maximum(fb, fr)[any_change].mean()) if any_change.any() else 0.0,
        "f_b": fb,
        "f_r": fr,
    }


@dataclass
class RegionElo:
    params: Params = field(default_factory=Params)
    team: dict = field(default_factory=dict)
    league: dict = field(default_factory=dict)
    team_league: dict = field(default_factory=dict)
    team_year: dict = field(default_factory=dict)
    team_roster: dict = field(default_factory=dict)
    player_offset: dict = field(default_factory=dict)
    player_year: dict = field(default_factory=dict)
    player_carry: bool = False
    # logistic recalibration of the raw rating difference: p = sigmoid(a + b * logit_raw)
    calib: tuple[float, float] = (0.0, 1.0)

    def __post_init__(self):
        if self.params.player_share and self.player_carry:
            raise ValueError("player_share and the legacy player_carry experiment cannot be combined")

    def strength(self, tid) -> float:
        strength = self.team.get(tid, 0.0) + self.league.get(self.team_league.get(tid), 0.0)
        if self.params.player_share:
            lineup = self.team_roster.get(tid)
            if lineup is not None:
                strength += sum(self.player_offset.get(p, 0.0) for p in lineup) / 5.0
        return strength

    def p_blue(self, tid_b, tid_r, calibrated: bool = True) -> float:
        z = (self.strength(tid_b) - self.strength(tid_r) + self.params.side) / 400 * np.log(10)
        if calibrated:
            z = self.calib[0] + self.calib[1] * z
        return 1 / (1 + np.exp(-z))

    def p_neutral(self, tid_a, tid_b) -> float:
        """Win prob for a game where either team is equally likely to be blue."""
        return 0.5 * (self.p_blue(tid_a, tid_b) + 1 - self.p_blue(tid_b, tid_a))

    def run(self, g: pd.DataFrame) -> np.ndarray:
        """Walk forward over `g` (sorted by date); return raw pre-game p(blue)."""
        P = self.params
        out = np.empty(len(g))
        # home league = most-played domestic league this year *so far* (causal);
        # before a team's first domestic game of the year, keep last year's
        dom_counts: dict[tuple, dict[str, int]] = {}
        pb_col, pr_col = _extract_lineups(g)
        has_lineups = pb_col is not None and pr_col is not None
        if not has_lineups:
            pb_col = pr_col = itertools.repeat(None)
        # These are post-game labels, never pre-game features. Missing margins
        # fall back to the binary result, including when the column is absent.
        targets = g.y.to_numpy()
        if P.mov_weight and "golddiffat15_b" in g:
            margins = pd.to_numeric(g["golddiffat15_b"], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(margins)
            targets = targets.astype(float, copy=True)
            targets[valid] = ((1 - P.mov_weight) * targets[valid]
                              + P.mov_weight / (1 + np.exp(-np.clip(margins[valid] / P.mov_scale, -700, 700))))
        # Materialize strings once: iterating Arrow arrays boxes each scalar in Python.
        cols = zip(g.team_id_b.to_numpy(dtype=object), g.team_id_r.to_numpy(dtype=object),
                   g.year.values, g.league.to_numpy(dtype=object), g.y.values,
                   pb_col, pr_col, targets)
        for i, (tb, tr, yr, lg, y, pb, pr, target) in enumerate(cols):
            lu_b, lu_r = (_norm_lineup(pb), _norm_lineup(pr)) if has_lineups else (None, None)
            for tid, lu in ((tb, lu_b), (tr, lu_r)):
                if lg not in INTERNATIONAL:
                    c = dom_counts.setdefault((tid, yr), {})
                    c[lg] = c.get(lg, 0) + 1
                c = dom_counts.get((tid, yr))
                if c:
                    self.team_league[tid] = max(c, key=c.get)
                if self.team_year.get(tid) != yr:
                    if tid in self.team:
                        self.team[tid] *= 1 - P.regress
                    self.team_year[tid] = yr
                if has_lineups:
                    if lu is not None and pd.notna(tid):
                        if P.player_share or (self.player_carry and P.roster_shrink):
                            for p_name in lu:
                                if self.player_year.get(p_name) != yr:
                                    if p_name in self.player_offset:
                                        self.player_offset[p_name] *= 1 - P.regress
                                    self.player_year[p_name] = yr
                        prev = self.team_roster.get(tid)
                        if prev is not None and P.roster_shrink and tid in self.team:
                            f = roster_change_fraction(prev, lu)
                            if f > 0.0:
                                if self.player_carry:
                                    changed = set(lu) - set(prev)
                                    incoming = sum(self.player_offset.get(p_name, 0.0) for p_name in changed)
                                    self.team[tid] = (1 - P.roster_shrink * f) * self.team[tid] + P.roster_shrink * incoming
                                else:
                                    self.team[tid] *= 1 - P.roster_shrink * f
                        self.team_roster[tid] = lu
                if P.player_share and lu is None:
                    # No known starting five: use a team-only prediction and
                    # update, rather than crediting an unobserved old roster.
                    self.team_roster.pop(tid, None)
            p = self.p_blue(tb, tr, calibrated=False)
            out[i] = p
            d = y - p
            if P.mov_weight:
                d = target - p
            if P.player_share:
                for tid, lu, sign in ((tb, lu_b, 1), (tr, lu_r, -1)):
                    step = sign * P.k * d
                    share = P.player_share if lu is not None else 0.0
                    self.team[tid] = self.team.get(tid, 0.0) + (1 - share) * step
                    if lu is not None:
                        for p_name in lu:
                            self.player_offset[p_name] = self.player_offset.get(p_name, 0.0) + share * step
            else:
                # Keep the original arithmetic exactly when the feature is off.
                self.team[tb] = self.team.get(tb, 0.0) + P.k * d
                self.team[tr] = self.team.get(tr, 0.0) - P.k * d
            if self.player_carry and P.roster_shrink and has_lineups:
                for tid, pl in ((tb, pb), (tr, pr)):
                    lu = _norm_lineup(pl)
                    if lu is not None and pd.notna(tid):
                        share = self.team[tid] / 5.0
                        for p_name in lu:
                            self.player_offset[p_name] = share
                            self.player_year[p_name] = yr
            lb, lr = self.team_league.get(tb), self.team_league.get(tr)
            # only true international events move league ratings: tier-2 cups
            # (EMEA Masters, KeSPA Cup...) mix academy and main rosters
            if lg in INTERNATIONAL and lb != lr and lb is not None and lr is not None:
                self.league[lb] = self.league.get(lb, 0.0) + P.k_league * d
                self.league[lr] = self.league.get(lr, 0.0) - P.k_league * d
        return out

    def fit_calibration(self, p_raw: np.ndarray, y: np.ndarray) -> None:
        from sklearn.linear_model import LogisticRegression
        z = np.log(p_raw / (1 - p_raw)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6).fit(z, y)
        self.calib = (float(lr.intercept_[0]), float(lr.coef_[0, 0]))


def log_loss(y, p) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune(g: pd.DataFrame, val_mask: np.ndarray, grid: dict | None = None) -> tuple[Params, pd.DataFrame]:
    """Grid-search Params on log-loss over `val_mask` games (international by default)."""
    grid = grid or {"k": [12, 16, 24], "k_league": [16, 32, 48, 64],
                    "side": [30], "regress": [0.25, 0.5, 0.75]}
    # Physically exclude games after the last validation observation. This is
    # equivalent to the original causal search, but cannot consult test rows.
    val_mask = np.asarray(val_mask, dtype=bool)
    if len(val_mask) != len(g) or not val_mask.any():
        raise ValueError("val_mask must select at least one game and match g")
    end = np.flatnonzero(val_mask)[-1] + 1
    g, val_mask = g.iloc[:end], val_mask[:end]
    rows = []
    for combo in itertools.product(*grid.values()):
        P = Params(**dict(zip(grid.keys(), combo)))
        p = RegionElo(P).run(g)
        rows.append({**vars(P), "logloss": log_loss(g.y.values[val_mask], p[val_mask])})
    res = pd.DataFrame(rows).sort_values("logloss", kind="mergesort")
    best = res.iloc[0]
    return Params(**{k: float(best[k]) for k in grid}), res


def tune_roster_shrink(
    g: pd.DataFrame,
    val_mask: np.ndarray,
    base_params: Params | None = None,
    shrink_values: list[float] | None = None,
) -> tuple[Params, pd.DataFrame]:
    """Tune `roster_shrink` on `val_mask` with the other Params fixed at `base_params`."""
    base = base_params or Params(k=12.0, k_league=32.0, side=30.0, regress=0.75)
    shrink_values = shrink_values or [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 1.0]
    grid = {
        "k": [base.k],
        "k_league": [base.k_league],
        "side": [base.side],
        "regress": [base.regress],
        "roster_shrink": shrink_values,
    }
    return tune(g, val_mask, grid=grid)
