"""Next-action (pick/ban) prediction.

A LightGBM binary model scores every legal champion at a draft step. Scores
are turned into a distribution with a softmax over legal champions, using a
temperature fitted on the validation period. Training uses the chosen
champion plus sampled negatives; evaluation always scores the full legal set.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data import ROOT, load_team_rows
from .features import FEATURES, FeatureStore, replay
from .sequence import build_drafts

MAJORS = {"LCK", "LPL", "LEC", "LCS", "LCP", "CBLOL", "WLDs", "MSI", "FST", "EWC"}
MODELS = ROOT / "data" / "models"
SPLITS = {"train_from": "2025-01-01", "valid_from": "2026-05-01", "test_from": "2026-08-01"}


def load_drafts(snap: Path, since_year: int = 2024):
    teams = load_team_rows(snap, since_year)
    players = pd.concat([pd.read_csv(f, low_memory=False)
                         for f in sorted((snap / "chaincc").glob("players-*.csv.gz"))
                         if int(f.stem.split("-")[1][:4]) >= since_year], ignore_index=True)
    players = players[players.game_id.isin(teams.game_id)]
    drafts = build_drafts(teams, players)
    champs = sorted({c for g in drafts for _, _, c in g.actions if c})
    return drafts, champs


def build_dataset(drafts, champs, negatives: int = 30, seed: int = 0, *, on_game=None, features=None):
    """Build pick rows; optionally read each emitted game's pre-update store once."""
    rng = np.random.default_rng(seed)
    store = FeatureStore(champs)
    t0 = pd.Timestamp(SPLITS["train_from"])
    tv, tt = pd.Timestamp(SPLITS["valid_from"]), pd.Timestamp(SPLITS["test_from"])
    X, y, grp, meta = [], [], [], []
    seen = set()
    gid = 0
    for g, i, s, chosen in replay(drafts, store, emit=lambda g: g.league in MAJORS and g.date >= t0):
        if on_game is not None and g.game_id not in seen:
            seen.add(g.game_id)
            on_game(g, store)
        split = "train" if g.date < tv else ("valid" if g.date < tt else "test")
        F = store.step_features(s, feature_names=features)
        # Fearless masking as in live use (2025+ majors play Fearless); the rare
        # legal repeat or debut pick is kept so every step has its true answer
        avail = store.available(s, fearless=True)
        avail[chosen] = True
        cand = np.flatnonzero(avail)
        if split == "train":
            neg = cand[cand != chosen]
            cand = np.concatenate([[chosen], rng.choice(neg, min(negatives, len(neg)), replace=False)])
        X.append(F[cand])
        y.append((cand == chosen).astype(np.int8))
        grp.append(np.full(len(cand), gid, np.int32))
        meta.append((gid, split, g.game_id, g.date, g.league, i, s.kind, len(cand)))
        gid += 1
    meta = pd.DataFrame(meta, columns=["group", "split", "game_id", "date", "league", "step", "kind", "n_cand"])
    return np.concatenate(X), np.concatenate(y), np.concatenate(grp), meta, store


def group_softmax(z, grp, T=1.0):
    z = z / T
    zmax = pd.Series(z).groupby(grp).transform("max").values
    e = np.exp(z - zmax)
    return e / pd.Series(e).groupby(grp).transform("sum").values


def evaluate(p, y, grp, meta, split):
    """Top-k and log-loss of the chosen champion, by action kind."""
    df = pd.DataFrame({"p": p, "y": y, "group": grp})
    df["rank"] = df.groupby("group").p.rank(ascending=False, method="first")
    hit = df[df.y == 1].merge(meta[["group", "kind", "split"]], on="group")
    hit = hit[hit.split == split]
    rows = {}
    for kind, h in [("all", hit), *hit.groupby("kind")]:
        rows[kind] = {"n": len(h), "top1": (h["rank"] <= 1).mean(), "top5": (h["rank"] <= 5).mean(),
                      "top10": (h["rank"] <= 10).mean(), "logloss": -np.log(np.clip(h.p, 1e-9, 1)).mean()}
    return pd.DataFrame(rows).T


def train(snap: Path, out: Path = MODELS, drafts=None, champs=None, *, on_game=None, dataset=None):
    if drafts is None:
        drafts, champs = load_drafts(snap)
    print(f"drafts: {len(drafts)}  champions: {len(champs)}")
    X, y, grp, meta, store = (build_dataset(drafts, champs, on_game=on_game) if dataset is None else dataset)
    split = meta.set_index("group").split.reindex(grp).values
    tr, va, te = split == "train", split == "valid", split == "test"
    print(f"rows train {tr.sum():,} valid {va.sum():,} test {te.sum():,}")

    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63,
              "min_data_in_leaf": 200, "feature_fraction": 0.8, "verbose": -1,
              "num_threads": 4}
    dtr = lgb.Dataset(X[tr], y[tr], feature_name=FEATURES)
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    model = lgb.train(params, dtr, 2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])

    z = np.zeros(len(y))
    z[va | te] = model.predict(X[va | te], raw_score=True, num_threads=4)
    temps = np.linspace(0.6, 2.0, 15)
    T = min(temps, key=lambda T: -np.log(group_softmax(z[va], grp[va], T)[y[va] == 1]).mean())
    p_model = np.zeros(len(z))
    p_model[va | te] = group_softmax(z[va | te], grp[va | te], T)

    # baseline: rank by recent global presence (pick rate for picks, pick+ban for bans)
    fi = {f: j for j, f in enumerate(FEATURES)}
    pres = X[:, fi["g_pick"]] + X[:, fi["is_ban"]] * X[:, fi["g_ban"]]
    p_pop = np.zeros(len(z))
    p_pop[va | te] = group_softmax(np.log(pres[va | te] + 1e-3), grp[va | te], 1.0)

    res = {"temperature": float(T), "best_iteration": model.best_iteration,
           "model_test": evaluate(p_model, y, grp, meta, "test"),
           "popularity_test": evaluate(p_pop, y, grp, meta, "test")}
    worlds = meta[(meta.league == "WLDs") & (meta.split == "test")].group
    wm = np.isin(grp, worlds)
    if wm.any():
        res["model_worlds2026"] = evaluate(p_model[wm], y[wm], grp[wm], meta, "test")
        res["popularity_worlds2026"] = evaluate(p_pop[wm], y[wm], grp[wm], meta, "test")
    imp = pd.Series(model.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)

    # the store now holds every game in the snapshot: that's the live state
    out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out / "draft_pick.lgb"))
    with open(out / "draft_store.pkl", "wb") as f:
        pickle.dump(store, f)
    (out / "draft_pick.json").write_text(json.dumps({"temperature": float(T), "snapshot": snap.name,
                                                     "features": FEATURES, "splits": SPLITS}))
    return res, imp, drafts, store
