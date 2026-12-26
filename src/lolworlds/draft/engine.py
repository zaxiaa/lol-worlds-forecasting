"""Live draft engine: next-action prediction, draft win probability, recommendations.

Win probability for a partial draft = mean over Monte Carlo completions, where
both teams' remaining actions are sampled from the pick-prediction model, of
the draft-value model's p(win). Recommendations evaluate the acting team's
most likely actions the same way (one ply of choice + rollouts).
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import DraftState, FeatureStore
from .predict import MODELS
from .sequence import ORDER
from .value import BASE_VALUE_FEATURES, DraftValue, draft_diff

LN10_400 = np.log(10) / 400


@dataclass
class LiveGame:
    first: str                      # team_id with first pick
    second: str
    blue: str                       # team_id on blue side
    players: dict[str, dict[str, str]]       # team_id -> role -> player
    game_in_series: int = 1
    series_used: list[str] = field(default_factory=list)  # champions picked in earlier games
    fearless: bool = True
    actions: list[str | None] = field(default_factory=list)  # champions in ORDER; None = skipped ban

    def next_turn(self):
        if len(self.actions) >= len(ORDER):
            return None
        actor, kind, _ = ORDER[len(self.actions)]
        return (self.first if actor == "F" else self.second), kind


class DraftEngine:
    def __init__(self, models: Path = MODELS):
        pick = "draft_pick_deploy" if (models / "draft_pick_deploy.lgb").exists() else "draft_pick"
        self.model = lgb.Booster(model_file=str(models / f"{pick}.lgb"))
        meta = json.loads((models / f"{pick}.json").read_text())
        self.T = meta["temperature"]
        self.feature_names = meta.get("features", self.model.feature_name())
        store = "draft_store_deploy.pkl" if pick.endswith("deploy") else "draft_store.pkl"
        context = "draft_context_deploy.json" if pick.endswith("deploy") else "draft_context.json"
        with open(models / store, "rb") as f:
            self.store: FeatureStore = pickle.load(f)
        value = "draft_value_deploy.pkl" if (models / "draft_value_deploy.pkl").exists() else "draft_value.pkl"
        with open(models / value, "rb") as f:
            self.value: DraftValue = pickle.load(f)
        self.ctx = json.loads((models / context).read_text(encoding="utf-8"))
        self.champions = self.store.champions
        self.idx = self.store.idx

    # ---------- helpers ----------
    def team_name(self, tid):
        return self.ctx["names"].get(tid, tid)

    def elo_logit_first(self, g: LiveGame) -> float:
        s = self.ctx["strength"]
        side = self.ctx["side"] * (1 if g.blue == g.first else -1)
        return (s.get(g.first, 0.0) - s.get(g.second, 0.0) + side) * LN10_400

    def _state(self, g: LiveGame, actions: list) -> DraftState:
        team, kind = LiveGame.next_turn(_with(g, actions))
        opp = g.second if team == g.first else g.first
        picks = {g.first: [], g.second: []}
        for (actor, k, _), c in zip(ORDER, actions):
            if k == "pick" and c is not None:
                picks[g.first if actor == "F" else g.second].append(self.idx[c])
        return DraftState(team, opp, kind, len(actions), team == g.first, g.game_in_series,
                          picks[team], picks[opp], {self.idx[c] for c in actions if c is not None},
                          {self.idx[c] for c in g.series_used if c in self.idx},
                          g.players.get(team, {}), g.players.get(opp, {}))

    def _dist(self, states: list[DraftState], fearless: bool) -> np.ndarray:
        """(n_states, C) next-action probabilities over legal champions."""
        C = self.store.C
        # Early rollouts often have identical picks and differ only in banned
        # champions. Score each feature-equivalent state once, then apply each
        # rollout's own legal mask. Protective future-pool bans also depend on
        # unavailable champions, so retain that distinction when needed.
        unique, inverse, keys = [], [], {}
        pool_bans = "ban_protect_likely" in self.feature_names
        for s in states:
            key = (s.acting, s.opponent, s.kind, s.step, s.is_first, s.game_in_series,
                   tuple(s.own_picks), tuple(s.opp_picks), frozenset(s.series_used),
                   tuple(sorted(s.own_players.items())), tuple(sorted(s.opp_players.items())),
                   frozenset(s.unavailable) if pool_bans else None)
            if key not in keys:
                keys[key] = len(unique)
                unique.append(s)
            inverse.append(keys[key])
        X = np.concatenate([self.store.step_features(s, feature_names=self.feature_names) for s in unique])
        raw = self.model.predict(X, raw_score=True, num_threads=4).reshape(len(unique), C)
        z = raw[inverse] / self.T
        mask = np.stack([self.store.available(s, fearless) for s in states])
        z = np.where(mask, z, -np.inf)
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(1, keepdims=True)

    def _p_first(self, g: LiveGame, actions: list) -> float:
        picks = {g.first: [], g.second: []}
        for (actor, k, _), c in zip(ORDER, actions):
            if k == "pick" and c is not None:
                picks[g.first if actor == "F" else g.second].append(self.idx[c])
        d = draft_diff(self.store, picks[g.first], picks[g.second], g.players.get(g.first, {}),
                       g.players.get(g.second, {}), g.first, g.second, self.store.now,
                       feature_names=getattr(self.value, "features", BASE_VALUE_FEATURES),
                       actions=[self.idx.get(c) for c in actions])
        return self.value.p_first(d, self.elo_logit_first(g), g.blue == g.first)

    def _rollouts(self, g: LiveGame, starts: list[list], rng) -> np.ndarray:
        """Complete each partial action list by sampling; return p(first team wins) for each."""
        runs = [list(a) for a in starts]
        while len(runs[0]) < len(ORDER):
            states = [self._state(g, a) for a in runs]
            P = self._dist(states, g.fearless)
            for a, p in zip(runs, P):
                a.append(self.champions[rng.choice(len(p), p=p)])
        return np.array([self._p_first(g, a) for a in runs])

    # ---------- public ----------
    def next_action(self, g: LiveGame, top: int = 15) -> pd.DataFrame:
        p = self._dist([self._state(g, g.actions)], g.fearless)[0]
        o = np.argsort(-p)[:top]
        return pd.DataFrame({"champion": [self.champions[i] for i in o], "p": p[o]})

    def win_prob(self, g: LiveGame, n: int = 64, seed: int = 0) -> dict:
        """p(first-pick team wins) now, with a Monte Carlo standard error."""
        if len(g.actions) == len(ORDER):
            p = self._p_first(g, g.actions)
            return {"p_first": p, "se": 0.0}
        ps = self._rollouts(g, [g.actions] * n, np.random.default_rng(seed))
        return {"p_first": float(ps.mean()), "se": float(ps.std() / np.sqrt(n))}

    def elo_only(self, g: LiveGame) -> float:
        """Draft-neutral baseline from the same value model (draft differences = 0),
        so 'win prob - elo_only' isolates the draft rather than calibration."""
        n_draft = len(self.value.coef) - 2
        return self.value.p_first(np.zeros(n_draft), self.elo_logit_first(g), g.blue == g.first)

    def recommend(self, g: LiveGame, k: int = 8, n: int = 24, seed: int = 0) -> pd.DataFrame:
        """Acting team's top-k likely actions, each scored by expected win prob after rollouts."""
        turn = g.next_turn()
        if turn is None:
            return pd.DataFrame()
        team, kind = turn
        cand = self.next_action(g, top=k)
        starts = [g.actions + [c] for c in cand.champion for _ in range(n)]
        ps = self._rollouts(g, starts, np.random.default_rng(seed)).reshape(k, n)
        if team != g.first:
            ps = 1 - ps
        cand["win_prob"] = ps.mean(1)
        cand["se"] = ps.std(1) / np.sqrt(n)
        cand["kind"] = kind
        return cand.sort_values("win_prob", ascending=False).reset_index(drop=True)


def _with(g: LiveGame, actions):
    return LiveGame(g.first, g.second, g.blue, g.players, g.game_in_series, g.series_used, g.fearless, actions)
