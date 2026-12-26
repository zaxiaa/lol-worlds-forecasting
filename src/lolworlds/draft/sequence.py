"""Pro draft order and turning ChainCC rows into ordered draft actions.

The order is defined by first-pick team (F) and second-pick team (S), not
by side: since 2026 the team picking first isn't always on blue.

    bans 1:  F S F S F S
    picks 1: F S S F F S
    bans 2:  S F S F
    picks 2: S F F S
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np
import pandas as pd

# (actor, kind, per-team slot) where slot indexes that team's ban1..5 / pick1..5
ORDER: list[tuple[str, str, int]] = [
    ("F", "ban", 1), ("S", "ban", 1), ("F", "ban", 2), ("S", "ban", 2), ("F", "ban", 3), ("S", "ban", 3),
    ("F", "pick", 1), ("S", "pick", 1), ("S", "pick", 2), ("F", "pick", 2), ("F", "pick", 3), ("S", "pick", 3),
    ("S", "ban", 4), ("F", "ban", 4), ("S", "ban", 5), ("F", "ban", 5),
    ("S", "pick", 4), ("F", "pick", 4), ("F", "pick", 5), ("S", "pick", 5),
]
ROLES = ["top", "jng", "mid", "bot", "sup"]


@dataclass
class GameDraft:
    game_id: str
    date: pd.Timestamp
    league: str
    patch: str
    first: str                # team_id picking first
    second: str
    blue: str                 # team_id on blue side
    y_first: int              # 1 if the first-pick team won
    actions: list[tuple[str, str, str | None]]  # (team_id, kind, champion or None for a skipped ban)
    players: dict[str, dict[str, str]]         # team_id -> role -> player name
    roles: dict[str, dict[str, str]]           # team_id -> champion -> role actually played
    series_key: tuple = ()
    game_in_series: int = 1
    series_used: set[str] = field(default_factory=set)  # champions picked earlier in the series


def build_drafts(teams: pd.DataFrame, players: pd.DataFrame, gap_hours: float = 8.0) -> list[GameDraft]:
    """teams/players: ChainCC rows (any years), already loaded."""
    t = teams.copy()
    t["fp"] = t.first_pick.astype(str).str.upper().isin(["TRUE", "1", "1.0"])
    n_fp = t.groupby("game_id").fp.transform("sum")
    # before 2026 blue always picked first, but ChainCC often leaves the flag unset
    t.loc[(n_fp == 0) & (t.year < 2026), "fp"] = t.side.eq("Blue")
    t = t[t.groupby("game_id").fp.transform("sum") == 1]  # drop games still ambiguous
    p = players.merge(t[["game_id", "side", "team_id"]], on=["game_id", "side"])
    lineup = p.pivot_table(index=["game_id", "team_id"], columns="position", values="playername", aggfunc="first")
    lineup = {key: {role: name for role, name in zip(lineup.columns, row) if pd.notna(name)}
              for key, row in zip(lineup.index, lineup.itertuples(index=False, name=None))}
    champ_role = {}
    for gid, tid, champ, role in p[["game_id", "team_id", "champion", "position"]].itertuples(index=False, name=None):
        if pd.notna(gid) and pd.notna(tid):  # match groupby's default dropna
            champ_role.setdefault((gid, tid), {})[champ] = role

    f = t[t.fp].set_index("game_id")
    s = t[~t.fp].set_index("game_id")
    blue = t[t.side == "Blue"].set_index("game_id").team_id
    games = f.join(s, lsuffix="_f", rsuffix="_s", how="inner")
    games = games.assign(blue=blue).sort_values(["date_f", "game_number_f"], kind="mergesort")

    out: list[GameDraft] = []
    last: dict[frozenset, tuple] = {}  # pair -> (end time, series_key, games so far, used champs, game_number)
    for r in games.itertuples():
        gid = r.Index
        F, S = r.team_id_f, r.team_id_s
        if pd.isna(F) or pd.isna(S) or F == S:  # unidentifiable team: can't track tendencies
            continue
        acts = []
        for actor, kind, slot in ORDER:
            sfx = "_f" if actor == "F" else "_s"
            champ = getattr(r, f"{kind}{slot}{sfx}")
            acts.append((F if actor == "F" else S, kind, None if pd.isna(champ) else champ))
        pair = frozenset((F, S))
        prev = last.get(pair)
        # same series only if close in time AND game_number keeps increasing
        if (prev and (r.date_f - prev[0]) <= pd.Timedelta(hours=gap_hours)
                and not (r.game_number_f <= prev[4])):
            key, n, used = prev[1], prev[2] + 1, set(prev[3])
        else:
            key, n, used = (gid,), 1, set()
        picks = {c for tid, k, c in acts if k == "pick" and c}
        last[pair] = (r.date_f, key, n, used | picks, r.game_number_f)
        lu = {tid: lineup.get((gid, tid), {}).copy() for tid in (F, S)}
        cr = {tid: (champ_role.get((gid, tid), {})) for tid in (F, S)}
        out.append(GameDraft(gid, r.date_f, r.league_f, str(r.patch_f), F, S, r.blue,
                             int(str(r.result_f).upper() in ("TRUE", "1")), acts, lu, cr, key, n, used))
    return out


_PERMS = {k: np.array(list(permutations(range(5), k)), dtype=np.intp) for k in range(1, 6)}
_PERM_IND = {k: (_PERMS[k][:, :, None] == np.arange(5)).astype(np.float64) for k in range(1, 6)}


def role_assignment_probs(champs: list[int] | tuple[int, ...], role_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Marginal (assign_p, open_p) over injective champion->role assignments.

    assign_p: (k, 5) array with P(champs[i] plays role r).
    open_p:   (5,) array with P(role r is still open).
    """
    champs = list(champs[:5])
    k = len(champs)
    if k == 0:
        return np.zeros((0, 5)), np.ones(5)
    p = np.asarray(role_p[champs], dtype=np.float64)
    perms = _PERMS[k]
    w = p[np.arange(k), perms].prod(axis=1)
    tot = w.sum()
    w = w / tot if tot > 0 else np.full(len(w), 1.0 / len(w))
    assign_p = (w @ _PERM_IND[k].reshape(len(w), -1)).reshape(k, 5)
    open_p = np.clip(1.0 - assign_p.sum(axis=0), 0.0, 1.0)
    return assign_p, open_p


def best_role_assignment(champs: list[int], role_p: np.ndarray) -> dict[int, int]:
    """Most likely champion->role assignment for a team's picks so far.

    Used instead of the roles actually played, because in a live draft the
    role of a flex pick isn't known until the game starts.
    """
    champs = champs[:5]
    if not champs:
        return {}
    logp = np.log(role_p[champs] + 1e-4)  # (n, 5)
    best, best_s = None, -np.inf
    for perm in permutations(range(5), len(champs)):
        s = logp[np.arange(len(champs)), perm].sum()
        if s > best_s:
            best, best_s = perm, s
    return dict(zip(champs, best))
