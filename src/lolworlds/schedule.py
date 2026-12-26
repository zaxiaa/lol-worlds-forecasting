"""Worlds results and pairings straight from the lolesports schedule.

ChainCC publishes games about a day late, so during the event the forecast
would miss the latest Swiss results. The schedule has series scores within
minutes. Only series-level results are taken from it (no game rows), so the
ratings still come from ChainCC alone.
"""
from __future__ import annotations

import pandas as pd

from . import livestats
from .odds import same_team


def worlds_events(league: str = "worlds") -> list[dict]:
    lg = next((x for x in livestats.leagues() if x.get("slug") == league), None)
    if lg is None:
        return []
    body = livestats._get(f"{livestats.GW}/getSchedule", {"hl": "en-US", "leagueId": lg["id"]}) or {}
    return body.get("data", {}).get("schedule", {}).get("events", [])


def _name(feed_name: str, names: list[str]) -> str | None:
    hits = [n for n in names if same_team(feed_name, n)]
    return hits[0] if len(hits) == 1 else None


def feed_series(names: list[str], since: str, events=None):
    """(completed, pending) for the field `names` since `since`.

    completed: [(start, team_a, team_b, a_wins, b_wins)], only series marked completed.
    pending:   [(team_a, team_b, a_wins, b_wins)] for unstarted or in-progress Swiss series with
               both teams known; the wins are the series score so far (0, 0 if unstarted).
               Knockout pairings are not pending Swiss series: see `feed_bracket`.
    """
    events = worlds_events() if events is None else events
    completed, pending = [], []
    for e in events:
        if e.get("type", "match") != "match" or e.get("startTime", "") < since:
            continue
        teams = (e.get("match") or {}).get("teams") or []
        if len(teams) != 2:
            continue
        a, b = (_name(t.get("name", ""), names) for t in teams)
        if not a or not b or a == b:
            continue
        start = pd.Timestamp(e["startTime"]).tz_convert(None)
        if e.get("state") == "completed":
            wins = [(t.get("result") or {}).get("gameWins") for t in teams]
            if None not in wins and wins[0] != wins[1]:
                completed.append((start, a, b, int(wins[0]), int(wins[1])))
        elif e.get("state") in ("unstarted", "inProgress") and e.get("blockName", "Swiss") == "Swiss":
            wins = [(t.get("result") or {}).get("gameWins") or 0 for t in teams]
            pending.append((a, b, int(wins[0]), int(wins[1])) if e["state"] == "inProgress" else (a, b, 0, 0))
    return completed, pending


def merge_results(chaincc: list[tuple], feed: list[tuple], tolerance=pd.Timedelta(hours=12)) -> list[tuple]:
    """Feed series that ChainCC doesn't have yet: same pair within `tolerance` = already there.

    Both lists hold (start, team_a, team_b, ...). Returns only the feed series to add.
    """
    have = [(t, frozenset((a, b))) for t, a, b, *_ in chaincc]
    return [s for s in feed
            if not any(pair == frozenset(s[1:3]) and abs(t - s[0]) <= tolerance for t, pair in have)]


def feed_bracket(names: list[str], since: str, events=None, block: str = "Quarterfinals") -> list[tuple[str, str]] | None:
    """The quarterfinal pairings in schedule order (QF1..QF4), once all four are known.

    The simulator pairs QF1/QF2 winners and QF3/QF4 winners in the semifinals; Worlds
    brackets follow schedule order, which `check_bracket` sanity-checks.
    """
    events = worlds_events() if events is None else events
    qfs = []
    # the schedule also lists earlier years' events: only this event's (from `since`)
    this = (e for e in events if e.get("blockName") == block and e.get("startTime", "") >= since)
    for e in sorted(this, key=lambda e: e.get("startTime", "")):
        teams = (e.get("match") or {}).get("teams") or []
        pair = tuple(_name(t.get("name", ""), names) for t in teams)
        if len(pair) != 2 or None in pair:
            return None  # a TBD slot: the draw is not complete
        qfs.append(pair)
    return qfs if len(qfs) == 4 else None


def check_bracket(bracket: list[tuple[str, str]], three_oh: list[str]) -> bool:
    """Both 3-0 teams must sit in opposite halves (QF1-2 vs QF3-4), as the format requires."""
    halves = [{t for p in bracket[:2] for t in p}, {t for p in bracket[2:] for t in p}]
    return len(three_oh) != 2 or all(sum(t in h for t in three_oh) == 1 for h in halves)
