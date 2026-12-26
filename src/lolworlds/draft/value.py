"""Win probability of a completed draft, on top of the pre-game rating gap.

Features are differences (first-pick team minus second-pick team), so the
model is symmetric up to the side/first-pick terms. All of them come from
the walk-forward FeatureStore, i.e. only from games before this one.
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from ..data import ROOT, games as load_games
from ..ratings import Params, RegionElo
from .features import FeatureStore, _days, replay
from .predict import MAJORS, MODELS, SPLITS
from .sequence import ROLES

BASE_VALUE_FEATURES = ["prof", "share", "fit", "champ_wr", "synergy", "team_comfort", "lane", "counter"]
VALUE_FEATURES = list(BASE_VALUE_FEATURES)


def team_draft_features(store: FeatureStore, picks: list[int], players: dict, team: str, now: float):
    rp = store.role_p(now)
    roles, _ = store.role_dist(picks, now)
    picks = picks[:5]
    prof = share = fit = 0.0
    if picks:
        fit = float(np.sum(np.where(roles > 0, roles * np.log(np.maximum(rp[picks], 1e-30)), 0.0)))
        for r, role in enumerate(ROLES):
            name = players.get(role)
            if name:
                cnt = store.player_champ.get(name, now)[picks]
                w = roles[:, r]
                prof += float(w @ np.log1p(cnt))
                share += float(w @ cnt / (store.player_games.get(name, now) + 1.0))
    gp = store.g_pick_long.get(0, now)
    wr = ((store.g_win.get(0, now) + 2.5) / (gp + 5.0))[picks]
    champ_wr = float(np.sum(np.log(wr / (1 - wr))))
    co = store.co.get(0, now)
    ggl = store.g_games_long.get(0, now) + 1.0
    n = gp + 1.0
    pmi = [np.log((co[a, b] + 0.5) * ggl * 2 / ((n[a] + 0.5) * (n[b] + 0.5)))
           for i, a in enumerate(picks) for b in picks[i + 1:]]
    synergy = float(np.mean(pmi)) if pmi else 0.0
    comfort = float(np.sum(store._rate(store.team_pick, store.team_games, team, now)[picks]))
    return np.array([prof, share, fit, champ_wr, synergy, comfort]), roles


def draft_diff(store, first_picks, second_picks, first_players, second_players, first, second, now,
               *, feature_names=None, actions=None):
    fa, fr = team_draft_features(store, first_picks, first_players, first, now)
    sa, sr = team_draft_features(store, second_picks, second_players, second, now)
    # antisymmetric matchup terms, from the first-pick team's side
    lane_m = store.matchup_logit(True, now)
    fp, sp = first_picks[:5], second_picks[:5]
    lane = float(np.sum(fr * (lane_m[np.ix_(fp, sp)] @ sr))) if fp and sp else 0.0
    vs = store.matchup_logit(False, now)
    counter = float(vs[np.ix_(first_picks, second_picks)].mean()) if first_picks and second_picks else 0.0
    base = np.concatenate([fa - sa, [lane, counter]])
    feature_names = VALUE_FEATURES if feature_names is None else feature_names
    if feature_names == BASE_VALUE_FEATURES:
        return base
    from .strategy_features import STRATEGY_VALUE_FEATURES, value_strategy_diff
    extra = value_strategy_diff(store, fp, sp, first, second, first_players, second_players, now, actions)
    values = dict(zip(BASE_VALUE_FEATURES + STRATEGY_VALUE_FEATURES, np.r_[base, extra]))
    return np.array([values[f] for f in feature_names])


def elo_by_game(snap):
    """Walk-forward pre-game rating gap (logit, blue perspective) for every game id."""
    bt = json.loads((ROOT / "reports" / f"backtest_{snap.name}.json").read_text())
    g = load_games(snap)
    m = RegionElo(Params(**bt["params"]))
    p = m.run(g)
    return dict(zip(g.game_id, np.log(p / (1 - p)))), m


class DraftValue:
    def __init__(self, coef, intercept, mu, sd, features=None):
        self.coef, self.intercept, self.mu, self.sd = np.asarray(coef), intercept, np.asarray(mu), np.asarray(sd)
        self.features = list(VALUE_FEATURES if features is None else features)

    def p_first(self, diff, elo_logit_first: float, first_is_blue: bool) -> float:
        x = np.concatenate([diff, [elo_logit_first, float(first_is_blue)]])
        z = self.intercept + ((x - self.mu) / self.sd) @ self.coef
        return float(1 / (1 + np.exp(-z)))


def value_row(g, store, elo, *, feature_names=None):
    """Read a completed draft's features before updating its historical store."""
    if g.game_id not in elo:
        return None
    now = _days(g.date)
    fp = [store.idx[c] for t, k, c in g.actions if t == g.first and k == "pick" and c in store.idx]
    sp = [store.idx[c] for t, k, c in g.actions if t == g.second and k == "pick" and c in store.idx]
    if len(fp) < 5 or len(sp) < 5:
        return None
    d = draft_diff(store, fp, sp, g.players.get(g.first, {}), g.players.get(g.second, {}),
                   g.first, g.second, now, feature_names=feature_names,
                   actions=[store.idx.get(c) for _, _, c in g.actions])
    e = elo[g.game_id] * (1 if g.blue == g.first else -1)
    return [g.game_id, g.date, g.league, *d, e, float(g.blue == g.first), g.y_first]


def value_frame(rows, *, feature_names=None):
    return pd.DataFrame(rows, columns=["game_id", "date", "league", *(VALUE_FEATURES if feature_names is None else feature_names),
                                       "elo", "first_blue", "y"])


def build_value_dataset(drafts, champs, elo):
    """Standalone value replay; train_all collects the same rows during pick replay."""
    store = FeatureStore(champs)
    rows = []
    t0 = pd.Timestamp(SPLITS["train_from"])
    seen = set()
    for g, i, s, chosen in replay(drafts, store, emit=lambda g: g.league in MAJORS and g.date >= t0):
        if g.game_id in seen or g.game_id not in elo:
            continue
        seen.add(g.game_id)
        row = value_row(g, store, elo)
        if row is not None:
            rows.append(row)
    return value_frame(rows)


def train_value(snap, drafts, champs, *, dataset=None):
    from sklearn.linear_model import LogisticRegression
    if dataset is None:
        elo, _ = elo_by_game(snap)
        dataset = build_value_dataset(drafts, champs, elo)
    df = dataset
    tr = df.date < pd.Timestamp(SPLITS["test_from"])
    te = ~tr
    cols_full = VALUE_FEATURES + ["elo", "first_blue"]
    out = {}
    fitted = {}
    for name, cols in {"elo_only": ["elo", "first_blue"], "draft_only": VALUE_FEATURES + ["first_blue"],
                       "draft+elo": cols_full}.items():
        mu, sd = df.loc[tr, cols].mean().values, df.loc[tr, cols].std().values + 1e-9
        lr = LogisticRegression(C=1.0).fit((df.loc[tr, cols] - mu) / sd, df.y[tr])
        p = lr.predict_proba((df.loc[te, cols] - mu) / sd)[:, 1]
        yt = df.y[te].values
        out[name] = {"n_test": int(te.sum()),
                     "logloss": float(-np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))),
                     "acc": float(((p > .5) == yt).mean()),
                     "coef": dict(zip(cols, np.round(lr.coef_[0], 3)))}
        fitted[name] = (lr, mu, sd)
    lr, mu, sd = fitted["draft+elo"]
    dv = DraftValue(lr.coef_[0], float(lr.intercept_[0]), mu, sd)
    with open(MODELS / "draft_value.pkl", "wb") as f:
        pickle.dump(dv, f)
    return out, df
