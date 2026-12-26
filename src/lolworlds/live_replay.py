"""Offline, wall-clock replay of RecordingClient JSONL sessions.

Only responses already recorded at ``clock`` are visible. A missing window is
empty; missing required metadata is a FeedError, never a network request.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import math
from bisect import bisect_right
from pathlib import Path

from . import ingame, livestats
from .live import FeedError, LiveClient, LiveTracker, load_context


def request_key(url, params):
    return url, json.dumps(params or {}, sort_keys=True, separators=(",", ":"))


class ReplayClient(LiveClient):
    """LiveClient backed by a recording; advance the aware datetime ``clock``.

    Window fallback searches available responses within 10 seconds of the
    requested aligned time, preferring the earlier time on an equal-distance
    tie. Recorded errors participate in exactly the same lookup as successes.
    ``used_entries`` records source line indices for fixture extraction.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.entries = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
        if not self.entries:
            raise ValueError("Recording is empty")
        self._responses = {}
        for index, entry in enumerate(self.entries):
            key = request_key(entry["url"], entry.get("params"))
            self._responses.setdefault(key, []).append((livestats._parse_ts(entry["t"]), index))
        for responses in self._responses.values():
            responses.sort()
        times = [livestats._parse_ts(e["t"]) for e in self.entries]
        self.start, self.end = min(times), max(times)
        self.clock = self.start
        self.used_entries = set()

    def _available(self, url, params):
        responses = self._responses.get(request_key(url, params), [])
        pos = bisect_right(responses, (self.clock, math.inf)) - 1
        return responses[pos][1] if pos >= 0 else None

    def _request(self, url, params=None, key=True, empty=False):
        index = self._available(url, params)
        if index is None and "/window/" in url and (params or {}).get("startingTime"):
            requested = livestats._parse_ts(params["startingTime"])
            for offset in (-10, 10):
                alternative = dict(params, startingTime=livestats._iso(requested + dt.timedelta(seconds=offset)))
                index = self._available(url, alternative)
                if index is not None:
                    break
        if index is None:
            if empty:
                return {"frames": []}
            raise FeedError(f"No recorded response as of {self.clock.isoformat()}: {url}")
        self.used_entries.add(index)
        entry = self.entries[index]
        if "error" in entry:
            raise FeedError(entry["error"])
        result = entry.get("result")
        if not isinstance(result, dict):
            raise FeedError("Unexpected recorded response format")
        return copy.deepcopy(result)


def _timeline(client, tracker, step_s):
    if not math.isfinite(step_s) or step_s <= 0:
        raise ValueError("step_s must be finite and positive")
    # Poll on the next ten-second boundary, after the initial discovery/details
    # request pair has been recorded. Request timestamps within a poll differ.
    now = min(livestats._align(client.start) + dt.timedelta(seconds=10), client.end)
    timeline = []
    while True:
        client.clock = now
        tracker.poll(now=now)
        match, pipeline = tracker.match, tracker.pipeline
        history = pipeline.history if pipeline is not None else None
        row = history.iloc[-1] if history is not None and not history.empty else None
        timeline.append({
            "t": now.isoformat(), "match_label": match.label if match else None,
            "match_id": match.match_id if match else None,
            "game_id": match.game_id if match else None,
            "game_number": match.number if match else None,
            "status": tracker.status, "error": tracker.error,
            "minute": float(row.minute) if row is not None else None,
            "p_blue": pipeline.probability if pipeline is not None else None,
            "series_score": (match.blue_wins, match.red_wins) if match else None,
            "blue": match.blue if match else None, "red": match.red if match else None,
            "blue_id": match.blue_id if match else None, "red_id": match.red_id if match else None,
            "latest_ts": tracker.latest_ts.isoformat() if tracker.latest_ts else None,
            "frame_ts": str(row.ts) if row is not None else None,
            "first_frame_ts": str(history.iloc[0].ts) if row is not None else None,
            "gold_diff": float(row.b_gold - row.r_gold) if row is not None else None,
            "prior_logit": tracker.prior.logit if tracker.prior else None,
            "caught_up": tracker.caught_up,
        })
        if now >= client.end:
            return timeline
        now = min(now + dt.timedelta(seconds=step_s), client.end)


def replay_session(path, step_s=10, *, model=None, metadata=None, context=None,
                   league="worlds", delay=60):
    """Return one dictionary per simulated poll, using local serving artifacts.

    Optional serving arguments allow callers to supply their existing model and
    ratings context. No downloads, sleeps, training, or wall-clock reads occur.
    Scores and names are blue/red oriented at each step; absent values are None.
    """
    client = ReplayClient(path)
    if model is None:
        model, metadata = ingame.load_model()
    if context is None:
        context = load_context()
    tracker = LiveTracker(model, metadata, context, client=client, league=league, delay=delay)
    return _timeline(client, tracker, step_s)
