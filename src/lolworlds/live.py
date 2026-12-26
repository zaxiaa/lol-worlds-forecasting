"""Live tracking and offline replay. No network work occurs on import.

The feed has no reliable game clock. Live history uses the collector's clock:
one minute per in_game sample, omitting paused samples. Intermediate live
frames interpolate from the last sample. Never use a finished outcome as a
model input. Replay preserves the saved minutes exactly.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
from scipy.special import expit

from . import data, ingame, livestats
from .series import p_series_state

UTC = dt.timezone.utc
POLL_SECONDS = 10


class FeedError(RuntimeError):
    pass


class LiveClient:
    """Single bounded attempts; LiveTracker schedules nonblocking backoff."""

    def _request(self, url, params=None, key=True, empty=False):
        try:
            result = livestats._get(url, params, key=key, retries=1, timeout=5)
        except (OSError, ValueError) as exc:
            raise FeedError(str(exc)) from exc
        if result is None:
            if empty:
                return {"frames": []}
            raise FeedError("Feed unavailable or not published yet")
        if not isinstance(result, dict):
            raise FeedError("Unexpected response format")
        return result

    def live_events(self, league=None):
        body = self._request(f"{livestats.GW}/getLive", {"hl": "en-US"})["data"]
        events = body.get("schedule", body).get("events", [])
        return [e for e in events if e.get("type", "match") == "match"
                and e.get("state") == "inProgress"
                and (not league or league.casefold() in {
                    str(e.get("league", {}).get(k, "")).casefold() for k in ("slug", "name", "id")})]

    def event_details(self, match_id):
        return self._request(f"{livestats.GW}/getEventDetails",
                             {"hl": "en-US", "id": match_id})["data"]["event"]

    def window(self, game_id, starting_time):
        return self._request(f"{livestats.FEED}/window/{game_id}",
                             {"startingTime": livestats._iso(livestats._align(starting_time))}, key=False, empty=True)


class RecordingClient(LiveClient):
    """LiveClient that appends every request and response, with wall-clock time, to a
    JSON-lines file, so a real live session can be replayed in tests."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _request(self, url, params=None, key=True, empty=False):
        entry = {"t": dt.datetime.now(UTC).isoformat(), "url": url, "params": params or {}, "empty": empty}
        try:
            result = super()._request(url, params, key=key, empty=empty)
            entry["result"] = result
            return result
        except FeedError as exc:
            entry["error"] = str(exc)
            raise
        finally:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")


def record(league="worlds", hours=6.0, out=None, delay=60, echo=print):
    """Run the tracker headless, recording the feed, until `hours` pass."""
    from .live_app import serving
    out = Path(out) if out else data.ROOT / "data/feed_recordings" / f"{league}-{dt.datetime.now(UTC):%Y%m%d-%H%M}.jsonl"
    model, metadata, context = serving()
    tracker = LiveTracker(model, metadata, context, client=RecordingClient(out), league=league, delay=delay)
    end = dt.datetime.now(UTC) + dt.timedelta(hours=hours)
    echo(f"recording to {out}")
    last = None
    while dt.datetime.now(UTC) < end:
        tracker.poll()
        h = tracker.pipeline.history if tracker.pipeline is not None else None
        state = (tracker.match.label if tracker.match else None, tracker.status, tracker.error,
                 None if h is None or h.empty else round(float(h.p_blue.iloc[-1]), 3))
        if state != last:
            echo(f"{dt.datetime.now(UTC):%H:%M:%S} {state}")
            last = state
        import time as _t
        _t.sleep(5)
    return out


def load_context():
    path = data.ROOT / "data/models/draft_context_deploy.json"
    if not path.exists():
        path = data.ROOT / "data/models/draft_context.json"
    return json.loads(path.read_text(encoding="utf-8"))


def match_team(name, context):
    """Reuse training's normalization/substring matching; reject ambiguous hits."""
    normalized = ingame._norm(name)
    names = {tid: ingame._norm(n) for tid, n in context["names"].items()
             if tid in context["strength"]}
    exact = [tid for tid, n in names.items() if n == normalized and normalized]
    hits = exact or [tid for tid, n in names.items() if ingame._same_name(normalized, n)]
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class RatingPrior:
    logit: float
    future: float
    warning: str | None = None


def rating_prior(blue, red, context):
    b, r = match_team(blue, context), match_team(red, context)
    if b is None or r is None or b == r:
        missing = ", ".join(n for n, tid in ((blue, b), (red, r)) if tid is None) or "ambiguous pair"
        return RatingPrior(0., .5, f"Unmatched ratings team: {missing}. Using prior_logit = 0 (neutral).")
    # Same blue-oriented logit as DraftEngine.elo_logit_first, without loading
    # unrelated draft models. Future games average over the two possible sides.
    gap = context["strength"][b] - context["strength"][r]
    side = context["side"]
    unit = math.log(10) / 400
    return RatingPrior((gap + side) * unit,
                       float((expit((gap + side) * unit) + expit((gap - side) * unit)) / 2))


@dataclass
class Match:
    match_id: str
    league: str
    blue: str
    red: str
    game_id: str | None
    number: int
    best_of: int | None
    blue_wins: int | None
    red_wins: int | None
    state: str
    start: dt.datetime | None
    active: bool
    blue_id: str | None = None
    red_id: str | None = None

    def oriented(self, window) -> "Match":
        """Sides from the livestats window's team ids, which are authoritative; the
        schedule's sides are often just team order (wrong for ~60% of saved games)."""
        meta = (window or {}).get("gameMetadata") or {}
        wb = str((meta.get("blueTeamMetadata") or {}).get("esportsTeamId") or "")
        wr = str((meta.get("redTeamMetadata") or {}).get("esportsTeamId") or "")
        if self.blue_id and self.red_id and (wb, wr) == (self.red_id, self.blue_id):
            return replace(self, blue=self.red, red=self.blue, blue_id=self.red_id, red_id=self.blue_id,
                           blue_wins=self.red_wins, red_wins=self.blue_wins)
        return self

    @property
    def label(self):
        return f"{self.league}: {self.blue} vs {self.red} · game {self.number}"


def current_or_next_match(league="worlds", client=None):
    """(team1, team2, "live" | "next") for the league's live match, else its next scheduled
    match whose teams are known; None if neither (or the feed is unreachable)."""
    client = client or LiveClient()
    for e in client.live_events(league):
        teams = [t.get("name") for t in e.get("match", {}).get("teams", [])]
        if len(teams) == 2 and all(teams):
            return teams[0], teams[1], "live"
    lg = next((x for x in livestats.leagues() if league.casefold() in (x.get("slug", "").casefold(),
                                                                       x.get("name", "").casefold())), None)
    if lg is None:
        return None
    events = livestats._get(f"{livestats.GW}/getSchedule", {"hl": "en-US", "leagueId": lg["id"]})
    for e in sorted((events or {}).get("data", {}).get("schedule", {}).get("events", []), key=lambda e: e["startTime"]):
        teams = [t.get("name") for t in e.get("match", {}).get("teams", [])]
        if e.get("state") == "unstarted" and len(teams) == 2 and all(t and t != "TBD" for t in teams):
            return teams[0], teams[1], "next"
    return None


def merge_event(event, details):
    """Live-event summary plus event details. Details omit `match.id`, so the match
    objects are merged rather than replaced (a shallow merge dropped the id)."""
    return {**event, **details, "match": {**event.get("match", {}), **details.get("match", {})}}


def parse_event(event):
    match = event["match"]
    teams = {str(t["id"]): t for t in match["teams"]}
    games = sorted(match.get("games", []), key=lambda g: g.get("number", 0))
    active = next((g for g in games if g.get("state") == "inProgress"), None)
    completed = [g for g in games if g.get("state") == "completed"]
    game = active or (completed[-1] if completed else (games[0] if games else {}))
    sides = {t["side"]: str(t["id"]) for t in game.get("teams", []) if t.get("side")}
    ids = list(teams)
    b, r = sides.get("blue", ids[0]), sides.get("red", ids[1])
    # A newly scheduled game may not have sides yet. Do not silently assign them.
    if active and set(sides) != {"blue", "red"}:
        raise FeedError("Current game sides have not been published yet")
    wins = [teams[t].get("result", {}).get("gameWins") for t in (b, r)]
    bo = match.get("strategy", {}).get("count")
    if bo is not None:
        bo = int(bo)
        if bo < 1 or bo > 9 or bo % 2 == 0:
            bo = None
    state = event.get("state", "inProgress")
    # Details omit event.state, and getLive can retain inProgress after the
    # clinching score is published. No further game is expected in this series.
    if active is None and bo and any(w is not None and int(w) > bo // 2 for w in wins):
        state = "completed"
    hint = game.get("startTime") or event.get("startTime")
    return Match(str(match["id"]), event.get("league", {}).get("name", ""),
                 teams[b]["name"], teams[r]["name"], str(game["id"]) if game else None,
                 int(game.get("number", 1)), bo,
                 *(int(w) if w is not None else None for w in wins),
                 state, livestats._parse_ts(hint) if hint else None,
                 active is not None, b, r)


def model_rows(frames, prior_logit):
    rows = ingame._frame_rows(frames.reset_index(drop=True), "pro_frames", "esports_game_id")
    rows["prior_logit"], rows["domain_pro"] = float(prior_logit), 1
    return rows


class FramePipeline:
    """The shared live/replay serving boundary, including terminal-state handling."""

    def __init__(self, model, metadata, prior):
        self.model, self.metadata, self.prior = model, metadata, prior
        self.history = pd.DataFrame()
        self.state = "waiting"
        self.last_ts = None

    def predict_table(self, frames):
        return ingame.predict(self.model, model_rows(frames, self.prior.logit), self.metadata)

    def ingest(self, row, *, update_state=True):
        state = row.get("state", "in_game")
        if update_state and self.state == "finished":
            return False
        if update_state and self.state != "finished":
            self.state = state
        if state != "in_game":
            return False
        ts = livestats._parse_ts(str(row["ts"]))
        if self.last_ts is not None and ts <= self.last_ts:
            return False
        frame = pd.DataFrame([row])
        history = pd.concat([self.history.drop(columns=["p_blue"], errors="ignore"), frame], ignore_index=True)
        p = float(self.predict_table(history)[-1])
        self.history = pd.concat([self.history, frame.assign(p_blue=p)], ignore_index=True)
        self.last_ts = ts
        return True

    @property
    def probability(self):
        return float(self.history.p_blue.iloc[-1]) if not self.history.empty else None

    @property
    def delta(self):
        return float(self.history.p_blue.diff().iloc[-1]) if len(self.history) > 1 else 0.


def series_probability(match, prior, pipeline):
    if match.best_of is None or match.blue_wins is None or match.red_wins is None:
        return None
    if match.active:
        # The window can finish before event details update the official score.
        if pipeline.state == "finished" or pipeline.probability is None:
            return None
        current = pipeline.probability
    else:
        current = None  # official score already includes the completed game
    return p_series_state(prior.future, match.blue_wins, match.red_wins, match.best_of, current)


def replay_team_names(frames: pd.DataFrame, start, games=None) -> tuple[str, str] | None:
    """(blue, red) names of the frames' teams, from the ChainCC game with the same draft.

    The feed's schedule sides are unreliable for finished matches (training
    distrusts them too, see ingame.pro_frame_outcomes), so identify the game by
    its champions (+-1 day) and read the sides from ChainCC.
    """
    try:
        g = data.games(data.latest_snapshot()) if games is None else games
    except (OSError, ValueError):
        return None
    day = pd.Timestamp(start)
    day = day.tz_localize(None) if day.tzinfo is None else day.tz_convert(None)
    near = g[(g.date - day).abs() <= pd.Timedelta(days=1)]
    fb = {ingame._champ(frames[f"b_{r}_champ"].iloc[0]) for r in ROLES if f"b_{r}_champ" in frames}
    fr = {ingame._champ(frames[f"r_{r}_champ"].iloc[0]) for r in ROLES if f"r_{r}_champ" in frames}
    best, names = 0, None
    for row in near.itertuples(index=False):
        cb = {ingame._champ(getattr(row, f"pick{i}_b")) for i in range(1, 6)}
        cr = {ingame._champ(getattr(row, f"pick{i}_r")) for i in range(1, 6)}
        direct, flipped = len(fb & cb) + len(fr & cr), len(fb & cr) + len(fr & cb)
        if max(direct, flipped) >= 8 and direct != flipped and max(direct, flipped) > best:
            best = max(direct, flipped)
            names = ((row.team_name_b, row.team_name_r) if direct > flipped
                     else (row.team_name_r, row.team_name_b))
    return names


ROLES = ("top", "jungle", "mid", "bottom", "support")


class Replay:
    """Read-only local replay. Saved files omit outcome frames and series scores."""

    def __init__(self, game_id, model, metadata, context, root=None):
        root = Path(root) if root is not None else data.ROOT / "data/frames/pro"
        if not str(game_id).isdigit():
            raise ValueError("Replay expects a numeric esports game id")
        self.frames = pd.read_parquet(root / f"{game_id}.parquet").reset_index(drop=True)
        if self.frames.empty:
            raise ValueError("Replay file has no frames")
        self.blue, self.red = "Unknown blue team", "Unknown red team"
        self.number = 1
        if (root / "index.csv").exists():
            index = pd.read_csv(root / "index.csv", dtype={"esports_game_id": str})
            hit = index[index.esports_game_id == str(game_id)]
            if len(hit) == 1:
                self.blue, self.red = str(hit.iloc[0].blue), str(hit.iloc[0].red)
                self.number = int(hit.iloc[0].number)
                start = hit.iloc[0].get("start")
                names = replay_team_names(self.frames, start) if pd.notna(start) else None
                if names and {ingame._norm(n) for n in names} == {ingame._norm(self.blue), ingame._norm(self.red)}:
                    if ingame._norm(names[0]) != ingame._norm(self.blue):  # schedule sides were swapped
                        self.blue, self.red = self.red, self.blue
        self.prior = rating_prior(self.blue, self.red, context)
        self.pipeline = FramePipeline(model, metadata, self.prior)
        self.position = 0
        self.complete = False
        self.game_id = str(game_id)

    def advance(self, minute):
        while self.position < len(self.frames) and float(self.frames.iloc[self.position].minute) <= minute:
            self.pipeline.ingest(self.frames.iloc[self.position].to_dict())
            self.position += 1
        self.complete = self.position == len(self.frames)
        # Recompute the visible prefix in one batch, exactly like offline serving.
        # This also avoids row/batch BLAS roundoff differences in replay checks.
        if not self.pipeline.history.empty:
            self.pipeline.history["p_blue"] = self.pipeline.predict_table(self.pipeline.history)
        return self.pipeline.history


class LiveTracker:
    """Session-local state; failures retain the last frame and schedule a retry.

    Latest-state polling is independent of bounded, minute-sampled backfill so
    a finished/paused latest frame is marked immediately, even during catch-up.
    """

    def __init__(self, model, metadata, context, client=None, league=None, delay=60):
        self.model, self.metadata, self.context = model, metadata, context
        self.client, self.league, self.delay = client or LiveClient(), league, delay
        self.matches = []
        self.match = self.pipeline = self.prior = None
        self.cursor = self.sample_ts = None
        self.samples = 0
        self.caught_up = False
        self.latest_ts = None
        self.error = None
        self.failures = 0
        self.next_poll = None
        self.status = "waiting"
        self.start_checked = False

    def poll(self, now=None, match_id=None):
        now = now or dt.datetime.now(UTC)
        if self.next_poll is not None and now < self.next_poll:
            return
        try:
            events = self.client.live_events(self.league)
            self.matches = [parse_event(merge_event(e, self.client.event_details(str(e["match"]["id"]))))
                            for e in events]
            # Prefer an actual inProgress game over a match between games.
            self.matches.sort(key=lambda m: not m.active)
            wanted = match_id or (self.match.match_id if self.match else None)
            selected = next((m for m in self.matches if m.match_id == wanted), None)
            if selected is None and wanted and self.match and self.match.match_id == wanted:
                # The followed series left the live list (it ended). Move on to a live match
                # unless the user explicitly asked for this one; otherwise keep its final state.
                if match_id is not None or not self.matches:
                    selected = parse_event(merge_event({"match": {"id": wanted}}, self.client.event_details(wanted)))
            if selected is None and match_id is None:
                active = [m for m in self.matches if m.active]
                if len(active) == 1:
                    selected = active[0]
                elif len(self.matches) == 1:
                    selected = self.matches[0]
            if selected is None:
                self.status = "select_match" if self.matches else "waiting"
            else:
                self._follow(selected, now)
            self.failures, self.error = 0, None
            self.next_poll = livestats._align(now) + dt.timedelta(seconds=POLL_SECONDS)
        except (FeedError, OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            self.failures += 1
            seconds = min(60, POLL_SECONDS * 2 ** min(self.failures - 1, 3))
            self.error = f"Feed error: {exc}. Retrying in {seconds} s; showing the last received state."
            self.next_poll = now + dt.timedelta(seconds=seconds)

    def _game_start(self, game_id, latest_ts, span=dt.timedelta(minutes=90)):
        """Earliest 10 s-aligned time with frames, by bisection back from `latest_ts`:
        windows before a game starts are empty. About nine requests, once per game."""
        lo, hi = livestats._align(latest_ts - span), livestats._align(latest_ts)
        if self.client.window(game_id, lo).get("frames"):
            return None  # a game longer than `span`: refuse rather than guess the clock
        while hi - lo > dt.timedelta(seconds=10):
            mid = livestats._align(lo + (hi - lo) / 2)
            if mid <= lo:
                break
            if self.client.window(game_id, mid).get("frames"):
                hi = mid
            else:
                lo = mid
        return hi

    def _follow(self, match, now):
        window = None
        if match.active:
            window = self.client.window(match.game_id, now - dt.timedelta(seconds=self.delay))
            match = match.oriented(window)
        changed = self.match is None or self.match.game_id != match.game_id or self.match.match_id != match.match_id
        sides_changed = self.match is not None and (self.match.blue_id, self.match.red_id) != (match.blue_id, match.red_id)
        self.match = match
        if changed:
            self.status = "waiting"
            self.prior = rating_prior(match.blue, match.red, self.context)
            self.pipeline = FramePipeline(self.model, self.metadata, self.prior)
            self.cursor = livestats._align(match.start) if match.start else None
            self.samples, self.sample_ts, self.latest_ts = 0, None, None
            self.caught_up = False
            self.start_checked = False
        elif sides_changed:
            # A series can be discovered in champion select before its actual
            # sides are published. Keep the rating prior aligned with the names
            # and the authoritative window, including already displayed frames.
            self.prior = rating_prior(match.blue, match.red, self.context)
            self.pipeline.prior = self.prior
            if not self.pipeline.history.empty:
                self.pipeline.history["p_blue"] = self.pipeline.predict_table(self.pipeline.history)
        if not match.active:
            self.status = "series_finished" if match.state == "completed" else "between_games"
            self.pipeline.state = "finished" if match.game_id else "waiting"
            return
        frames = window.get("frames", [])
        if not frames:
            # Champion select (or the minutes before the first frame): a normal state, not a feed error.
            # Once play has begun, an unpublished latest window is a temporary
            # gap. Retain the last known state instead of returning to selection.
            self.status = self.pipeline.state if self.latest_ts is not None else "game_starting"
            return
        latest = max(frames, key=lambda f: livestats._parse_ts(f["rfc460Timestamp"]))
        self.latest_ts = livestats._parse_ts(latest["rfc460Timestamp"])
        if self.pipeline.state != "finished":
            self.pipeline.state = latest["gameState"]
        self.status = self.pipeline.state
        if not self.start_checked:
            # The schedule's start is the event's, not this game's: in a series, later games
            # start hours after it, and the feed's event time can even be after the game began.
            self.cursor = self._game_start(match.game_id, self.latest_ts)
            self.start_checked = True
        if self.cursor is None:
            raise FeedError("Game start time unavailable; cannot reconstruct the model's minute clock")
        # Twelve bounded requests per refresh; the UI explicitly marks catch-up.
        for _ in range(12):
            if self.cursor > self.latest_ts:
                self.caught_up = True
                break
            win = self.client.window(match.game_id, self.cursor)
            history = sorted(win.get("frames", []), key=lambda f: livestats._parse_ts(f["rfc460Timestamp"]))
            if not history:
                self.cursor += dt.timedelta(minutes=1)
                continue  # scheduled start may precede the actual game
            f = history[0]
            ts = livestats._parse_ts(f["rfc460Timestamp"])
            if ts > self.latest_ts:
                raise FeedError("Historical feed is ahead of the latest window")
            if self.sample_ts is not None and ts <= self.sample_ts:
                raise FeedError("Historical window repeated; waiting before advancing the game clock")
            if self.sample_ts is None or ts > self.sample_ts:
                if f["gameState"] == "in_game":
                    row = livestats.frame_row(f) | {"minute": float(self.samples), "esports_game_id": match.game_id}
                    self.pipeline.ingest(row, update_state=False)
                    self.samples += 1
                self.sample_ts = ts
            # Some feeds return the same old window for later queries. Do not
            # loop or count repeated timestamps as additional game minutes.
            self.cursor = max(self.cursor + dt.timedelta(minutes=1), ts + dt.timedelta(minutes=1))
        if self.cursor > self.latest_ts:
            self.caught_up = True
        if self.caught_up and self.samples and latest["gameState"] == "in_game" and self.pipeline.state != "finished":
            minute = self.samples - 1 + max(0., (self.latest_ts - self.sample_ts).total_seconds()) / 60
            if not self.pipeline.history.empty:
                minute = max(minute, float(self.pipeline.history.minute.iloc[-1]))
            self.pipeline.ingest(livestats.frame_row(latest) | {"minute": minute, "esports_game_id": match.game_id})

    def warnings(self, now=None):
        now = now or dt.datetime.now(UTC)
        result = [self.prior.warning] if self.prior and self.prior.warning else []
        if self.error:
            result.append(self.error)
        if self.latest_ts:
            age = max(0., (now - self.latest_ts).total_seconds())
            result.append(f"Feed timestamp is {age:.0f} s behind wall clock; broadcast delay may differ.")
            if age > self.delay + 30:
                result.append("Feed is lagging or stalled. The displayed estimate is stale.")
        if self.match and self.match.active and not self.caught_up:
            result.append("Loading game history; the displayed estimate has not caught up to the latest frame.")
        return result
