"""Walk-forward draft features.

FeatureStore keeps exponentially decayed counters (global meta, per team,
per player, champion roles, co-picks). `step_features` turns the current
draft state into a (n_champions, n_features) matrix, scoring every champion
at once. `update` is only called after a game is over, so features for a
game see strictly earlier games: earlier games in the same series count,
which is also what a live user would know.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sequence import ROLES, role_assignment_probs

BASE_FEATURES = [
    "step", "is_ban", "is_first", "game_in_series", "n_own", "n_opp",
    "g_pick", "g_ban", "g_pick_long", "g_win",
    "team_pick", "team_ban", "opp_pick", "opp_banned_against", "team_banned_against",
    "own_fit", "own_prof", "own_prof_any", "opp_fit", "opp_prof",
    "flex", "synergy", "used_in_series",
    "own_share", "opp_share", "counter_vs_opp", "counter_vs_own", "lane_vs_opp",
]

FEATURE_GROUPS = {
    "duos": ["bot_sup_lift", "bot_sup_win", "jng_mid_lift", "jng_mid_win"],
    "timing": ["lane_last_role", "lane_final_pick", "opp_lane_revealed", "opp_revealed_count"],
    "safety": ["lane_downside", "lane_variance", "blind_safety_early"],
    "ban_intent": ["ban_protect_picked", "ban_protect_likely", "opp_first_priority"],
    "flex": ["flex_early", "role_ambiguous_after"],
}
ALL_FEATURES = BASE_FEATURES + [f for fs in FEATURE_GROUPS.values() for f in fs]
# Changed only after the validation selection and held-out adoption gate pass.
FEATURES = list(BASE_FEATURES)

HL = {"g": 21.0, "g_long": 90.0, "team": 60.0, "player": 120.0, "role": 90.0, "co": 120.0,
      "vs": 180.0}
SHRINK = 10.0  # pseudo-games at 50% for matchup win rates


def _days(ts) -> float:
    return ts.value / 86_400e9


class Decayed:
    """Lazily decayed accumulators keyed by anything."""

    def __init__(self, half_life: float, shape):
        self.hl, self.shape, self.v, self.t = half_life, shape, {}, {}

    def get(self, key, now: float):
        if key not in self.v:
            return np.zeros(self.shape)
        # live drafting asks for the same (key, now) thousands of times during rollouts
        cache = self.__dict__.setdefault("_cache", {})
        hit = cache.get(key)
        if hit is not None and hit[0] == now:
            return hit[1]
        val = self.v[key] * 0.5 ** ((now - self.t[key]) / self.hl)
        cache[key] = (now, val)
        return val

    def add(self, key, now: float, x):
        self.v[key] = self.get(key, now) + x
        self.t[key] = now
        self.__dict__.get("_cache", {}).pop(key, None)


@dataclass
class DraftState:
    acting: str
    opponent: str
    kind: str                       # "ban" | "pick"
    step: int
    is_first: bool
    game_in_series: int
    own_picks: list[int] = field(default_factory=list)
    opp_picks: list[int] = field(default_factory=list)
    unavailable: set[int] = field(default_factory=set)   # banned or picked in this game
    series_used: set[int] = field(default_factory=set)   # Fearless: picked earlier in series
    own_players: dict[str, str] = field(default_factory=dict)  # role -> player
    opp_players: dict[str, str] = field(default_factory=dict)


class FeatureStore:
    def __init__(self, champions: list[str]):
        self.champions = list(champions)
        self.idx = {c: i for i, c in enumerate(self.champions)}
        C = len(champions)
        self.C = C
        self.g_games = Decayed(HL["g"], ())
        self.g_games_long = Decayed(HL["g_long"], ())
        self.g_pick = Decayed(HL["g"], C)
        self.g_ban = Decayed(HL["g"], C)
        self.g_pick_long = Decayed(HL["g_long"], C)
        self.g_win = Decayed(HL["g_long"], C)
        self.team_games = Decayed(HL["team"], ())
        self.team_pick = Decayed(HL["team"], C)
        self.team_ban = Decayed(HL["team"], C)
        self.banned_against = Decayed(HL["team"], C)
        self.player_games = Decayed(HL["player"], ())
        self.player_champ = Decayed(HL["player"], C)
        self.role = Decayed(HL["role"], (C, 5))
        self.co = Decayed(HL["co"], (C, C))
        # [a, b]: games / wins of champion a against champion b, same lane or anywhere
        self.lane_n = Decayed(HL["vs"], (C, C))
        self.lane_w = Decayed(HL["vs"], (C, C))
        self.vs_n = Decayed(HL["vs"], (C, C))
        self.vs_w = Decayed(HL["vs"], (C, C))
        self.duo_n = Decayed(HL["co"], (2, C, C))
        self.duo_w = Decayed(HL["co"], (2, C, C))
        self.first_priority = Decayed(21.0, C)
        self.first_opportunities = Decayed(21.0, ())
        # champions that have appeared in any draft so far: unreleased ones aren't candidates
        self.seen = np.zeros(C, bool)
        self.now = 0.0

    # ---------- reading ----------
    def role_p(self, now) -> np.ndarray:
        r = self.role.get(0, now) + 0.05  # small prior so unseen champions aren't zero everywhere
        return r / r.sum(1, keepdims=True)

    def role_dist(self, picks: list[int] | tuple[int, ...], now: float) -> tuple[np.ndarray, np.ndarray]:
        """Marginal (assign_p, open_p) for `picks` at `now`, cached per (picks tuple, now)."""
        key = tuple(picks[:5])
        cache = self.__dict__.setdefault("_role_cache", {})
        hit = cache.get(key)
        if hit is not None and hit[0] == now:
            return hit[1]
        val = role_assignment_probs(key, self.role_p(now))
        cache[key] = (now, val)
        return val

    def matchup_logit(self, lane: bool, now) -> np.ndarray:
        """(C, C) shrunk log-odds that champion a beats champion b."""
        n, w = (self.lane_n, self.lane_w) if lane else (self.vs_n, self.vs_w)
        wr = (w.get(0, now) + SHRINK / 2) / (n.get(0, now) + SHRINK)
        return np.log(wr / (1 - wr))

    def _rate(self, num: Decayed, den: Decayed, key, now):
        return num.get(key, now) / (den.get(key, now) + 1.0)

    def _prof(self, players: dict[str, str], open_p: np.ndarray, rp, now):
        """(fit, prof, prof_any, share) over a team's open roles.

        prof: log games on the champion; share: fraction of the player's games
        on it, which separates "signature champion" from "plays a lot".
        """
        C = self.C
        w = rp * open_p
        fit = w.sum(1)
        prof, any_, share = np.zeros(C), np.zeros(C), np.zeros(C)
        for r in range(5):
            name = players.get(ROLES[r])
            if name:
                cnt = self.player_champ.get(name, now)
                prof += w[:, r] * np.log1p(cnt)
                share += w[:, r] * cnt / (self.player_games.get(name, now) + 1.0)
        for name in players.values():
            any_ = np.maximum(any_, np.log1p(self.player_champ.get(name, now)))
        return fit, prof, any_, share

    def step_features(self, s: DraftState, now: float | None = None, *, feature_names=None) -> np.ndarray:
        feature_names = FEATURES if feature_names is None else feature_names
        now = self.now if now is None else now
        C = self.C
        rp = self.role_p(now)
        gg = self.g_games.get(0, now) + 1.0
        ggl = self.g_games_long.get(0, now) + 1.0
        _, own_open = self.role_dist(s.own_picks, now)
        opp_roles, opp_open = self.role_dist(s.opp_picks, now)
        own_fit, own_prof, own_any, own_share = self._prof(s.own_players, own_open, rp, now)
        opp_fit, opp_prof, _, opp_share = self._prof(s.opp_players, opp_open, rp, now)
        vs = self.matchup_logit(False, now)
        counter_opp = vs[:, s.opp_picks].mean(1) if s.opp_picks else np.zeros(C)
        # for bans: how well each champion does against what we've already picked
        counter_own = vs[:, s.own_picks].mean(1) if s.own_picks else np.zeros(C)
        lane = self.matchup_logit(True, now)
        if s.opp_picks:
            lane_opp = ((rp * own_open) * (lane[:, s.opp_picks[:5]] @ opp_roles)).sum(1)
        else:
            lane_opp = np.zeros(C)
        if s.own_picks:
            co = self.co.get(0, now)
            n = self.g_pick_long.get(0, now) + 1.0
            pmi = np.log((co[:, s.own_picks] + 0.5) * ggl * 2 / ((n[:, None] + 0.5) * (n[s.own_picks][None, :] + 0.5)))
            synergy = pmi.mean(1)
        else:
            synergy = np.zeros(C)
        gp_long = self.g_pick_long.get(0, now)
        used = np.zeros(C)
        used[list(s.series_used)] = 1
        cols = [
            np.full(C, s.step), np.full(C, s.kind == "ban"), np.full(C, s.is_first),
            np.full(C, s.game_in_series), np.full(C, len(s.own_picks)), np.full(C, len(s.opp_picks)),
            self.g_pick.get(0, now) / gg, self.g_ban.get(0, now) / gg, gp_long / ggl,
            (self.g_win.get(0, now) + 2.5) / (gp_long + 5.0),
            self._rate(self.team_pick, self.team_games, s.acting, now),
            self._rate(self.team_ban, self.team_games, s.acting, now),
            self._rate(self.team_pick, self.team_games, s.opponent, now),
            self._rate(self.banned_against, self.team_games, s.opponent, now),
            self._rate(self.banned_against, self.team_games, s.acting, now),
            own_fit, own_prof, own_any, opp_fit, opp_prof,
            -(rp * np.log(rp)).sum(1),  # role entropy: high = flex pick
            synergy, used,
            own_share, opp_share, counter_opp, counter_own, lane_opp,
        ]
        if feature_names == BASE_FEATURES:
            return np.column_stack(cols).astype(np.float32)
        from .strategy_features import strategy_columns
        values = dict(zip(BASE_FEATURES, cols))
        values.update(strategy_columns(self, s, now, set(feature_names) - set(BASE_FEATURES)))
        return np.column_stack([values[f] for f in feature_names]).astype(np.float32)

    def available(self, s: DraftState, fearless: bool = True) -> np.ndarray:
        m = self.__dict__.get("seen", np.ones(self.C, bool)).copy()
        m[list(s.unavailable)] = False
        if fearless:
            m[list(s.series_used)] = False
        return m

    # ---------- writing ----------
    def update(self, g) -> None:
        """Add a finished GameDraft."""
        now = _days(g.date)
        self.now = now
        self.g_games.add(0, now, 1.0)
        self.g_games_long.add(0, now, 1.0)
        C = self.C
        for team, opp in ((g.first, g.second), (g.second, g.first)):
            picks = [self.idx[c] for t, k, c in g.actions if t == team and k == "pick" and c in self.idx]
            bans = [self.idx[c] for t, k, c in g.actions if t == team and k == "ban" and c in self.idx]
            pv, bv = np.zeros(C), np.zeros(C)
            pv[picks], bv[bans] = 1, 1
            self.seen[picks] = True
            self.seen[bans] = True
            won = (g.y_first == 1) == (team == g.first)
            self.g_pick.add(0, now, pv)
            self.g_pick_long.add(0, now, pv)
            self.g_ban.add(0, now, bv)
            if won:
                self.g_win.add(0, now, pv)
            self.team_games.add(team, now, 1.0)
            self.team_pick.add(team, now, pv)
            self.team_ban.add(team, now, bv)
            self.banned_against.add(opp, now, bv)
            co = np.zeros((C, C))
            co[np.ix_(picks, picks)] = 1
            np.fill_diagonal(co, 0)
            self.co.add(0, now, co)
            rv = np.zeros((C, 5))
            for champ, role in g.roles.get(team, {}).items():
                if champ in self.idx and role in ROLES:
                    rv[self.idx[champ], ROLES.index(role)] = 1
            self.role.add(0, now, rv)
            champ_of = {role: c for c, role in g.roles.get(team, {}).items()}
            dn, dw = np.zeros((2, C, C)), np.zeros((2, C, C))
            for j, (a, b) in enumerate((("bot", "sup"), ("jng", "mid"))):
                if champ_of.get(a) in self.idx and champ_of.get(b) in self.idx:
                    ca, cb = self.idx[champ_of[a]], self.idx[champ_of[b]]
                    dn[j, ca, cb], dw[j, ca, cb] = 1, float(won)
            self.duo_n.add(0, now, dn)
            self.duo_w.add(0, now, dw)
            if picks:
                priority = np.zeros(C)
                priority[picks[0]] = 1
                self.first_priority.add(team, now, priority)
                self.first_opportunities.add(team, now, 1.)
            for role, name in g.players.get(team, {}).items():
                c = champ_of.get(role)
                if c in self.idx:
                    v = np.zeros(C)
                    v[self.idx[c]] = 1
                    self.player_champ.add(name, now, v)
                    self.player_games.add(name, now, 1.0)
        self.__dict__.get("_role_cache", {}).clear()
        self._update_matchups(g, now)
        self.__dict__.get("_strategy_cache", {}).clear()

    def __setstate__(self, state):
        """Old serving stores remain loadable without fabricating historical duos."""
        self.__dict__.update(state)
        for name, hl, shape in (("duo_n", HL["co"], (2, self.C, self.C)),
                                ("duo_w", HL["co"], (2, self.C, self.C)),
                                ("first_priority", 21., self.C), ("first_opportunities", 21., ())):
            if name not in state:
                setattr(self, name, Decayed(hl, shape))

    def _update_matchups(self, g, now):
        C = self.C
        lane_of = {t: {role: self.idx[c] for c, role in g.roles.get(t, {}).items() if c in self.idx}
                   for t in (g.first, g.second)}
        fa, sa = lane_of[g.first], lane_of[g.second]
        if not fa or not sa:
            return
        w = float(g.y_first)
        ln, lw, vn, vw = (np.zeros((C, C)) for _ in range(4))
        for r in ROLES:
            if r in fa and r in sa:
                a, b = fa[r], sa[r]
                ln[a, b] += 1; ln[b, a] += 1
                lw[a, b] += w; lw[b, a] += 1 - w
        A, B = list(fa.values()), list(sa.values())
        vn[np.ix_(A, B)] += 1; vn[np.ix_(B, A)] += 1
        vw[np.ix_(A, B)] += w; vw[np.ix_(B, A)] += 1 - w
        self.lane_n.add(0, now, ln); self.lane_w.add(0, now, lw)
        self.vs_n.add(0, now, vn); self.vs_w.add(0, now, vw)


def replay(drafts, store: FeatureStore, emit=None):
    """Walk games in order, yielding (game, step_index, DraftState) for games where
    emit(game) is true, then updating the store with each finished game."""
    for g in drafts:
        if emit is None or emit(g):
            yield from states_for_game(g, store)
        store.update(g)


def states_for_game(g, store: FeatureStore):
    picks = {g.first: [], g.second: []}
    unavailable: set[int] = set()
    used = {store.idx[c] for c in g.series_used if c in store.idx}
    store.now = _days(g.date)
    for i, (team, kind, champ) in enumerate(g.actions):
        opp = g.second if team == g.first else g.first
        if champ is not None and champ in store.idx:
            s = DraftState(team, opp, kind, i, team == g.first, g.game_in_series,
                           list(picks[team]), list(picks[opp]), set(unavailable), used,
                           g.players.get(team, {}), g.players.get(opp, {}))
            yield g, i, s, store.idx[champ]
            unavailable.add(store.idx[champ])
            if kind == "pick":
                picks[team].append(store.idx[champ])
