"""Monte Carlo of the Worlds Swiss stage + single-elimination knockout.

Rules (Worlds 2026):
  * 16 teams, 5 Swiss rounds, opponents drawn from teams with the same record.
  * 3 wins advance, 3 losses eliminate. Bo3 when a team can advance or be
    eliminated (2 wins or 2 losses), Bo1 otherwise.
  * Same-region matchups are barred only in round 1 (rounds 2+ of 2026 have
    had LCK-vs-LCK series). No rematches.
  * 8-team Bo5 knockout. ASSUMPTION (configurable via `knockout_draw`): the
    two 3-0 teams are in opposite halves and face 3-2 teams; the remaining 3-2
    team faces a 3-1 team and the other two 3-1 teams face each other.

Uncertainty: each simulation draws a fresh strength perturbation per team and
per league before playing anything. Shared league noise is what keeps
"LPL is stronger than we think" correlated across all LPL teams in a sim,
instead of averaging away over independent games.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .ratings import RegionElo
from .series import sample_series

if TYPE_CHECKING:
    from .ratings_bt import DynamicBT


@dataclass
class Team:
    name: str
    team_id: str
    region: str


@dataclass
class SeriesResult:
    a: str
    b: str
    a_wins: int
    b_wins: int


def swiss_records(teams: list[str], results: list[SeriesResult]):
    rec = {t: [0, 0] for t in teams}
    met = set()
    for r in results:
        w, l = (r.a, r.b) if r.a_wins > r.b_wins else (r.b, r.a)
        rec[w][0] += 1
        rec[l][1] += 1
        met.add(frozenset((r.a, r.b)))
    return rec, met


def validate_tournament_scale(value) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 1:
        raise ValueError("tournament_scale must be finite and >= 1")
    return value


class Simulator:
    """Scale Elo's per-tournament noise; posterior=True keeps DynamicBT's joint draw."""

    def __init__(self, model: RegionElo | DynamicBT, teams: list[Team], team_sd: float = 0, league_sd: float = 0,
                 seed: int = 0, *, posterior: bool = False, tournament_scale: float = 1.0):
        self.model, self.teams = model, teams
        self.names = [t.name for t in teams]
        self.idx = {t.name: i for i, t in enumerate(teams)}
        self.region = {t.name: t.region for t in teams}
        self.base = np.array([model.strength(t.team_id) for t in teams])
        self.leagues = sorted({model.team_league.get(t.team_id) for t in teams}, key=str)
        self.team_lg = np.array([self.leagues.index(model.team_league.get(t.team_id)) for t in teams])
        self.tournament_scale = validate_tournament_scale(tournament_scale)
        self.team_sd = team_sd * self.tournament_scale
        self.league_sd = league_sd * self.tournament_scale
        self.rng = np.random.default_rng(seed)
        self.posterior_factor = None
        if posterior:
            # This joint draw is equivalent to drawing correlated league effects
            # once, then conditional team deviations. Factorize only once per run.
            self.base, cov = model.posterior([t.team_id for t in teams])
            eigenvalues, eigenvectors = np.linalg.eigh(cov)
            if eigenvalues.min() < -1e-9:
                raise ValueError("strength posterior covariance is not positive semidefinite")
            self.posterior_factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))

    def _p_matrix(self) -> np.ndarray:
        if self.posterior_factor is not None:
            s = self.base + self.posterior_factor @ self.rng.normal(size=len(self.base))
            return self.model.conditional_neutral(s[:, None] - s[None, :])
        s = (self.base + self.rng.normal(0, self.team_sd, len(self.base))
             + self.rng.normal(0, self.league_sd, len(self.leagues))[self.team_lg])
        a, b = self.model.calib
        side = self.model.params.side
        d = (s[:, None] - s[None, :]) / 400 * np.log(10)
        k = side / 400 * np.log(10)
        sig = lambda z: 1 / (1 + np.exp(-(a + b * z)))
        # neutral side: average of playing blue and playing red
        return 0.5 * (sig(d + k) + 1 - sig(-d + k))

    def _pair(self, pool: list[str], met: set, round_no: int) -> list[tuple[str, str]] | None:
        """Random pairing of `pool` avoiding rematches (and same region in round 1)."""
        for _ in range(200):
            order = list(self.rng.permutation(pool))
            pairs = self._match(order, met, round_no)
            if pairs is not None:
                return pairs
        return None

    def _match(self, order, met, round_no):
        if not order:
            return []
        first, rest = order[0], order[1:]
        for j, other in enumerate(rest):
            if frozenset((first, other)) in met:
                continue
            if round_no == 1 and self.region[first] == self.region[other]:
                continue
            sub = self._match(rest[:j] + rest[j + 1:], met, round_no)
            if sub is not None:
                return [(first, other)] + sub
        return None

    def run(self, played: list[SeriesResult], n: int = 20000,
            knockout_draw: list[tuple[str, str]] | None = None,
            pending: list[tuple] | None = None,
            knockout_played: list[SeriesResult] | None = None) -> pd.DataFrame:
        """`played`: Swiss series only. `knockout_played`: finished knockout
        series, applied as fixed results inside the bracket. `pending`: announced
        Swiss pairings, (a, b) or (a, b, a_wins, b_wins) for a series in progress."""
        starts = {(p[0], p[1]): (int(p[2]), int(p[3])) for p in (pending or []) if len(p) == 4}
        pending = [(p[0], p[1]) for p in (pending or [])]
        ko_fixed = {frozenset((r.a, r.b)): (r.a if r.a_wins > r.b_wins else r.b)
                    for r in (knockout_played or [])}
        counts = {k: Counter() for k in ("knockouts", "semis", "final", "champion")}
        rec_counts = Counter()
        for _ in range(n):
            P = self._p_matrix()
            rec, met = swiss_records(self.names, played)
            rec = {t: list(v) for t, v in rec.items()}
            met = set(met)
            todo = list(pending or [])
            while True:
                active = [t for t in self.names if rec[t][0] < 3 and rec[t][1] < 3]
                if not active:
                    break
                rnd = min(sum(rec[t]) for t in active)
                waiting = [t for t in active if sum(rec[t]) == rnd]
                pairs = []
                # pairings already announced for this round go first
                for a, b in list(todo):
                    if a in waiting and b in waiting:
                        pairs.append((a, b))
                        waiting.remove(a), waiting.remove(b), todo.remove((a, b))
                groups = {}
                for t in waiting:
                    groups.setdefault(tuple(rec[t]), []).append(t)
                carry: list[str] = []
                for key in sorted(groups, key=lambda r: (-r[0], r[1])):
                    pool = carry + groups[key]
                    # an odd pool (only when rounds are out of sync) passes one team down
                    carry = [pool.pop()] if len(pool) % 2 else []
                    if not pool:
                        continue
                    got = self._pair(pool, met, rnd + 1)
                    if got is None:  # no valid draw: relax the rematch rule
                        got = self._pair(pool, set(), rnd + 1)
                    if got is None:  # still none (round-1 region deadlock): relax region too
                        got = self._pair(pool, set(), 2)
                    pairs += got
                if carry and not pairs:
                    raise ValueError(f"inconsistent Swiss state: {carry[0]} has nobody left to play")
                for a, b in pairs:
                    bo = 3 if (max(rec[a][0], rec[b][0]) == 2 or max(rec[a][1], rec[b][1]) == 2) else 1
                    wa, wb = sample_series(self.rng, P[self.idx[a], self.idx[b]], bo, starts.get((a, b), (0, 0)))
                    w, l = (a, b) if wa > wb else (b, a)
                    rec[w][0] += 1
                    rec[l][1] += 1
                    met.add(frozenset((a, b)))
            qualified = [t for t in self.names if rec[t][0] == 3]
            for t in qualified:
                counts["knockouts"][t] += 1
            for t in self.names:
                rec_counts[(t, f"{rec[t][0]}-{rec[t][1]}")] += 1
            bracket = knockout_draw or self._draw_bracket(rec, qualified)
            alive = [t for pair in bracket for t in pair]
            for stage in ("semis", "final", "champion"):
                nxt = []
                for a, b in zip(alive[::2], alive[1::2]):
                    fixed = ko_fixed.get(frozenset((a, b)))
                    if fixed:
                        nxt.append(fixed)
                        continue
                    wa, wb = sample_series(self.rng, P[self.idx[a], self.idx[b]], 5)
                    nxt.append(a if wa > wb else b)
                for t in nxt:
                    counts[stage][t] += 1
                alive = nxt
        out = pd.DataFrame({k: {t: counts[k][t] / n for t in self.names} for k in counts})
        out["swiss_3-0"] = [rec_counts[(t, "3-0")] / n for t in out.index]
        return out.sort_values(["champion", "knockouts"], ascending=False)

    def _draw_bracket(self, rec, qualified):
        by = {r: [t for t in qualified if rec[t][1] == r] for r in (0, 1, 2)}
        if [len(by[r]) for r in (0, 1, 2)] != [2, 3, 3]:  # non-standard Swiss: random bracket
            q = list(self.rng.permutation(qualified))
            return list(zip(q[::2], q[1::2]))
        z, o, t2 = (list(self.rng.permutation(by[r])) for r in (0, 1, 2))
        qf = [(z[0], t2[0]), (o[0], o[1]), (z[1], t2[1]), (t2[2], o[2])]
        # randomise which QF sits beside each 3-0 team's QF, keeping the 3-0 teams apart
        if self.rng.random() < 0.5:
            qf = [qf[0], qf[3], qf[2], qf[1]]
        return qf


@dataclass(frozen=True)
class BracketMatch:
    """A series with explicit (team|winner|loser, name) feeder slots."""

    name: str
    a: tuple[str, str]
    b: tuple[str, str]
    best_of: int


class DoubleEliminationBracket:
    """General winner/loser DAG, including byes and a no-reset grand final.

    Slots are consumed once, so a defeated team can enter the lower bracket
    but cannot simultaneously occupy two live slots. This also supports GSL
    qualifying groups and single elimination as subgraphs. Grand finals here
    have no reset, matching the reconstructed international formats.
    Existing Worlds Simulator behavior and random draws are independent of this.
    """

    def __init__(self, teams: list[str], matches: list[BracketMatch]):
        self.teams, self.matches = list(teams), list(matches)
        if not teams or len(set(teams)) != len(teams):
            raise ValueError("Bracket needs distinct teams")
        available = {("team", t) for t in teams}
        seen = set()
        for match in matches:
            if match.name in seen or match.best_of not in (1, 3, 5):
                raise ValueError("Duplicate bracket node or unsupported best-of")
            if match.a == match.b or match.a not in available or match.b not in available:
                raise ValueError(f"Unavailable, reused or forward feeder in {match.name}")
            available.difference_update((match.a, match.b))
            available.update((("winner", match.name), ("loser", match.name)))
            seen.add(match.name)
        self.terminal_slots = available

    def play(self, probabilities: np.ndarray, rng: np.random.Generator, *, fixed=None):
        """Play batches of draws; return slot -> integer team-index arrays.

        probabilities is (draw, team, team); fixed maps nodes to observed winner
        names and is used only for a checkpoint's completed qualifying matches.
        """
        from .series import p_series

        p = np.asarray(probabilities)
        if (p.ndim != 3 or not len(p) or p.shape[1:] != (len(self.teams), len(self.teams))
                or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
            raise ValueError("Invalid bracket game probabilities")
        n = len(p)
        slots = {("team", t): np.full(n, i, dtype=int) for i, t in enumerate(self.teams)}
        indices = np.arange(n)
        fixed = fixed or {}
        if set(fixed) - {m.name for m in self.matches}:
            raise ValueError("Unknown fixed bracket node")
        for match in self.matches:
            a, b = slots[match.a], slots[match.b]
            if (a == b).any():
                raise ValueError(f"Team faces itself at {match.name}")
            if match.name in fixed:
                winner = self.teams.index(fixed[match.name])
                if not ((a == winner) | (b == winner)).all():
                    raise ValueError(f"Fixed winner does not occupy {match.name}")
                won = a == winner
            else:
                won = rng.random(n) < p_series(p[indices, a, b], match.best_of)
            slots["winner", match.name] = np.where(won, a, b)
            slots["loser", match.name] = np.where(won, b, a)
        return slots
