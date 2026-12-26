"""Quick feasibility baselines on ChainCC + GPTilt data.

Superseded by src/lolworlds (ratings, draft and ingame modules). Retained to
reproduce the historical results referenced by docs/feasibility.md.

Usage: python baselines.py <chaincc_dir> <gptilt_dir>
  chaincc_dir: holds chaincc-style teams-YYYY.csv.gz files
  gptilt_dir:  holds games.parquet from gptilt/lol-esports-matches

Every evaluation is walk-forward / time-split: nothing from the test period
touches fitting or tuning.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CC, GP = Path(sys.argv[1]), Path(sys.argv[2])
INTL = {"WLDs", "MSI", "EWC", "FST"}


# Minimal numpy stand-ins for sklearn (its DLLs are blocked on this machine).
def log_loss(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score_loss(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def roc_auc_score(y, p):
    y = np.asarray(y, bool)
    r = pd.Series(np.asarray(p)).rank().values
    npos = y.sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos)))


class LogisticRegression:
    """L2 logistic regression via Newton's method; C matches sklearn's meaning."""

    def __init__(self, C=1.0, max_iter=50):
        self.C, self.max_iter = C, max_iter

    def fit(self, X, y):
        X = np.asarray(X, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
        y = np.asarray(y, float)
        w = np.zeros(Z.shape[1])
        reg = np.full(Z.shape[1], 1 / self.C)
        reg[0] = 0
        for _ in range(min(self.max_iter, 50)):
            p = 1 / (1 + np.exp(-Z @ w))
            grad = Z.T @ (p - y) + reg * w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(reg)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w
        return self

    def predict_proba(self, X):
        Z = np.column_stack([np.ones(len(X)), (np.asarray(X, float) - self.mu) / self.sd])
        p = 1 / (1 + np.exp(-Z @ self.w))
        return np.column_stack([1 - p, p])


def load_teams():
    frames = [pd.read_csv(f, low_memory=False) for f in sorted(CC.glob("teams-*.csv.gz"))]
    t = pd.concat(frames, ignore_index=True)
    t["date"] = pd.to_datetime(t["date"])
    return t


def to_games(t):
    """One row per game, blue perspective."""
    b = t[t.side == "Blue"].set_index("game_id")
    r = t[t.side == "Red"].set_index("game_id")
    g = b.join(r, lsuffix="_b", rsuffix="_r", how="inner").copy()
    g = g.rename(columns={"date_b": "date", "league_b": "league", "patch_b": "patch"})
    g["y"] = g["result_b"].astype(bool).astype(int)
    return g.sort_values("date").reset_index()


def report(name, y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    print(f"  {name:<38} n={len(y):>6}  logloss={log_loss(y, p):.4f}  "
          f"brier={brier_score_loss(y, p):.4f}  acc={((p > .5) == y).mean():.3f}  "
          f"auc={roc_auc_score(y, p):.3f}")


def elo(g, k, home=0.0, league_init=True):
    """Walk-forward game-level Elo. Returns pre-game blue win prob per row."""
    rating, league_sum, league_n = {}, {}, {}
    out = np.empty(len(g))
    for i, row in enumerate(g.itertuples(index=False)):
        for tid, lg in ((row.team_id_b, row.league_b_src), (row.team_id_r, row.league_r_src)):
            if tid not in rating:
                # new teams start at their league's running mean, so a fresh
                # minor-region team isn't rated equal to a fresh LCK team
                rating[tid] = league_sum[lg] / league_n[lg] if league_init and league_n.get(lg) else 1500.0
        rb, rr = rating[row.team_id_b], rating[row.team_id_r]
        p = 1 / (1 + 10 ** ((rr - rb - home) / 400))
        out[i] = p
        d = k * (row.y - p)
        rating[row.team_id_b] += d
        rating[row.team_id_r] -= d
        if league_init:
            for tid, lg in ((row.team_id_b, row.league_b_src), (row.team_id_r, row.league_r_src)):
                league_sum[lg] = league_sum.get(lg, 0) + rating[tid]
                league_n[lg] = league_n.get(lg, 0) + 1
    return out


def main():
    t = load_teams()
    g = to_games(t)
    g["league_b_src"] = g["league"]
    g["league_r_src"] = g["league_r"]
    print(f"games: {len(g)}  span {g.date.min().date()} .. {g.date.max().date()}")
    print(f"blue side win rate (all): {g.y.mean():.3f}")

    # ---- 1. Pre-game Elo ------------------------------------------------
    print("\n[1] Pre-game Elo (walk-forward; K tuned on 2023-24, tested on 2025-26)")
    val = (g.date.dt.year.isin([2023, 2024])).values
    test = (g.date.dt.year >= 2025).values
    best = None
    for k in (8, 16, 24, 32, 48):
        for home in (0, 15, 30):
            p = elo(g, k, home)
            ll = log_loss(g.y[val], p[val])
            if best is None or ll < best[0]:
                best = (ll, k, home, p)
    _, k, home, p = best
    print(f"  chosen K={k} blue-side bonus={home}")
    intl = test & g.league.isin(INTL).values
    report("constant blue-rate (2025-26)", g.y[test], np.full(test.sum(), g.y[~test].mean()))
    report("Elo, all 2025-26 games", g.y[test], p[test])
    report("Elo, international 2025-26 games", g.y[intl], p[intl])
    g["p_elo"] = p

    # ---- 2. In-game snapshots at 10 and 15 min ---------------------------
    print("\n[2] In-game snapshot models (train <=2024, test 2025-26)")
    g["kd10"] = g.killsat10_b - g.deathsat10_b
    g["kd15"] = g.killsat15_b - g.deathsat15_b
    tr = (~test) & (g.date.dt.year >= 2019).values
    sets = {
        "@10 gold only": ["golddiffat10_b"],
        "@10 gold+xp+cs+kills": ["golddiffat10_b", "xpdiffat10_b", "csdiffat10_b", "kd10"],
        "@15 gold only": ["golddiffat15_b"],
        "@15 gold+xp+cs+kills": ["golddiffat15_b", "xpdiffat15_b", "csdiffat15_b", "kd15"],
        "@15 state + pre-game Elo logit": ["golddiffat15_b", "xpdiffat15_b", "csdiffat15_b", "kd15", "elo_logit"],
    }
    g["elo_logit"] = np.log(g.p_elo / (1 - g.p_elo))
    for name, cols in sets.items():
        m = g[cols].notna().all(axis=1).values
        clf = LogisticRegression(max_iter=1000).fit(g.loc[tr & m, cols], g.y[tr & m])
        report(name, g.y[test & m], clf.predict_proba(g.loc[test & m, cols])[:, 1])
    print("  (end-of-game totals like dragons/towers/barons are NOT used: they leak the result)")

    # ---- 3. Draft-only model ---------------------------------------------
    print("\n[3] Draft-only champion model (train 2024-25, test 2026)")
    picks_b = g[[f"pick{i}_b" for i in range(1, 6)]].values
    picks_r = g[[f"pick{i}_r" for i in range(1, 6)]].values
    champs = sorted(set(pd.unique(np.concatenate([picks_b.ravel(), picks_r.ravel()]))) - {np.nan}, key=str)
    idx = {c: i for i, c in enumerate(champs)}
    X = np.zeros((len(g), len(champs)), dtype=np.float32)
    for i in range(len(g)):
        for c in picks_b[i]:
            if c in idx:
                X[i, idx[c]] += 1
        for c in picks_r[i]:
            if c in idx:
                X[i, idx[c]] -= 1
    yr = g.date.dt.year.values
    tr3, te3 = np.isin(yr, [2024, 2025]), yr == 2026
    clf = LogisticRegression(C=0.05, max_iter=2000).fit(X[tr3], g.y[tr3])
    pd_ = clf.predict_proba(X[te3])[:, 1]
    report("champions only", g.y[te3], pd_)
    both = np.column_stack([X, g.elo_logit.values])
    clf2 = LogisticRegression(C=0.05, max_iter=2000).fit(both[tr3], g.y[tr3])
    report("Elo only (same rows)", g.y[te3], g.p_elo.values[te3])
    report("champions + Elo", g.y[te3], clf2.predict_proba(both[te3])[:, 1])

    # ---- 4. Fearless enforcement in series data --------------------------
    print("\n[4] Fearless check: share of multi-game series with a repeated champion (GPTilt)")
    gp = pd.read_parquet(GP / "games.parquet")
    gp["year"] = gp.datetime_utc.str[:4]
    gp = gp[gp.year.isin(["2024", "2025", "2026"])]
    gp["champs"] = gp.picks_blue.apply(list) + gp.picks_red.apply(list)
    ser = gp.groupby("match_id").agg(year=("year", "first"), n=("game_id", "size"),
                                     champs=("champs", lambda s: sum(s, [])))
    ser = ser[ser.n >= 2]
    ser["repeat"] = ser.champs.apply(lambda c: len(c) != len(set(c)))
    print(ser.groupby("year").repeat.agg(["mean", "size"]).to_string())


if __name__ == "__main__":
    main()
