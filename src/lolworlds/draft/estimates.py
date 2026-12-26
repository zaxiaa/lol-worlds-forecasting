"""Nonblocking, state-keyed presentation caches. The model computations are unchanged."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock

import streamlit as st

from .engine import LiveGame


def game_key(g: LiveGame) -> tuple:
    return (g.first, g.second, g.blue,
            tuple((t, tuple(sorted(p.items()))) for t, p in sorted(g.players.items())),
            g.game_in_series, tuple(sorted(g.series_used)), g.fearless)


def game_from_key(setup: tuple, actions: tuple) -> LiveGame:
    first, second, blue, players, number, used, fearless = setup
    return LiveGame(first, second, blue, {t: dict(p) for t, p in players},
                    number, list(used), fearless, list(actions))


def rollout_count(step: int, maximum: int) -> int:
    """Spend simulation effort on the revealed picks, rather than early bans."""
    return max(8, maximum // 4) if step < 6 else max(16, maximum // 2) if step < 16 else maximum


@st.cache_data(show_spinner=False, max_entries=2048)
def cached_win_prob(model_key: str, setup: tuple, actions: tuple, n: int, _engine):
    return _engine.win_prob(game_from_key(setup, actions), n=n)


@st.cache_data(show_spinner=False, max_entries=2048)
def cached_recommend(model_key: str, setup: tuple, actions: tuple, k: int, n: int, _engine):
    return _engine.recommend(game_from_key(setup, actions), k=k, n=n)


@dataclass
class Estimate:
    wp: object
    rec: object = None
    owners: set = field(default_factory=set)


class EstimateJobs:
    """One worker per cached engine; no Streamlit UI calls or session mutations here.

    Futures deduplicate requests while cache_data preserves completed states. Queued
    obsolete work is cancelled, so a fast draft cannot build a 20-state backlog.
    The short lock only protects the registry, never model execution.
    """

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="draft-estimates")
        self.jobs = {}
        self.lock = Lock()

    def request(self, model_key, setup, actions, n, engine, owner):
        key = (model_key, setup, actions, n)
        with self.lock:
            for old, job in list(self.jobs.items()):
                if old != key:
                    job.owners.discard(owner)
                    if not job.owners:
                        job.wp.cancel()
                        if job.rec is not None:
                            job.rec.cancel()
            if key not in self.jobs:
                self.jobs[key] = Estimate(None)
            job = self.jobs[key]
            job.owners.add(owner)
            if job.wp is None or job.wp.cancelled():
                job.wp = self.pool.submit(cached_win_prob, model_key, setup, actions, n, engine)
            if len(actions) < 20 and (job.rec is None or job.rec.cancelled()):
                job.rec = self.pool.submit(cached_recommend, model_key, setup, actions, 8, max(8, n // 3), engine)
            # Keep a bound on the in-memory future registry too. cache_data owns reuse.
            if len(self.jobs) > 256:
                for old, previous in list(self.jobs.items()):
                    if old != key and previous.wp.done() and (previous.rec is None or previous.rec.done()):
                        del self.jobs[old]
            return job

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
