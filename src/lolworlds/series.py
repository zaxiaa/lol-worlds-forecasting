"""Game win probability -> best-of-N series probability."""
from __future__ import annotations

from math import comb

import numpy as np


def p_series(p: float | np.ndarray, best_of: int) -> float | np.ndarray:
    """P(win a best-of-N) if games are independent with win prob p.

    Independence is an approximation: in Fearless series, later games depend
    on how deep each team's champion pool is. The draft model will replace
    this once it exists.
    """
    need = best_of // 2 + 1
    p = np.asarray(p, dtype=float)
    # win the series in exactly need + k games: the last game is a win, k losses before it
    return sum(comb(need - 1 + k, k) * p**need * (1 - p) ** k for k in range(need))


def sample_series(rng: np.random.Generator, p: float, best_of: int, start: tuple[int, int] = (0, 0)) -> tuple[int, int]:
    """Final score of a best-of-N; `start` is the score so far (a series in progress)."""
    need = best_of // 2 + 1
    a, b = start
    while a < need and b < need:
        if rng.random() < p:
            a += 1
        else:
            b += 1
    return a, b


def p_series_state(p_future: float, a_wins: int, b_wins: int, best_of: int,
                   p_current: float | None = None) -> float:
    """P(team A wins a best-of-N) from a live series state.

    a_wins/b_wins: games already won. p_current: A's win probability in the
    game being played now (from the draft or the in-game model); later games
    use p_future. Games are treated as independent: the Fearless pool-depth
    study found no measurable late-series effect beyond ratings.
    """
    need = best_of // 2 + 1
    if a_wins >= need:
        return 1.0
    if b_wins >= need:
        return 0.0
    p_now = p_future if p_current is None else p_current
    return (p_now * p_series_state(p_future, a_wins + 1, b_wins, best_of)
            + (1 - p_now) * p_series_state(p_future, a_wins, b_wins + 1, best_of))
