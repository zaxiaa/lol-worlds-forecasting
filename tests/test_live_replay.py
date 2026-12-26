"""Offline feed replay regression coverage using a synthetic local sample fixture."""
import datetime as dt
import json
import math
from pathlib import Path

import pytest

from lolworlds import ingame, live, live_replay, livestats
from lolworlds.live_replay import ReplayClient, replay_session

FIXTURE = Path(__file__).parent / "fixtures/feed/sample-series.jsonl"
SERIES_1 = "900001"
SERIES_2 = "900002"
GAME = "9000013"

SAMPLE_CONTEXT = {
    "names": {"t1": "T1", "geng": "Gen.G", "g2": "G2", "blg": "BLG"},
    "strength": {"t1": 1620.0, "geng": 1680.0, "g2": 1520.0, "blg": 1590.0},
    "side": 25.0,
}


@pytest.fixture(scope="module", autouse=True)
def sample_context():
    mp = pytest.MonkeyPatch()
    mp.setattr(live, "load_context", lambda: SAMPLE_CONTEXT)
    mp.setattr(live_replay, "load_context", lambda: SAMPLE_CONTEXT)
    yield SAMPLE_CONTEXT
    mp.undo()


@pytest.fixture(scope="module")
def entries():
    return [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def timeline():
    return replay_session(FIXTURE)


def game_start(entries):
    # Independent oracle: scan the recording, not tracker._game_start, cursor,
    # samples, schedule startTime, or VOD timestamps. This game has no pauses.
    return min(livestats._parse_ts(f["rfc460Timestamp"])
               for e in entries if e["url"].endswith(f"/window/{GAME}")
               for f in e.get("result", {}).get("frames", []))


def test_replay_identifies_every_in_progress_match(timeline, entries):
    discoveries = [e for e in entries if e["url"].endswith("getLive")]
    for row in timeline:
        now = livestats._parse_ts(row["t"])
        latest = max((e for e in discoveries if livestats._parse_ts(e["t"]) <= now),
                     key=lambda e: livestats._parse_ts(e["t"]))
        events = latest["result"]["data"]["schedule"]["events"]
        active = [e for e in events if e.get("type", "match") == "match" and e.get("state") == "inProgress"]
        if active:
            assert row["match_id"] == active[0]["match"]["id"], row
            assert row["match_label"] and row["status"] not in {"waiting", "select_match"}, row


def test_replay_sides_match_window_team_ids(timeline, entries):
    windows = [e["result"] for e in entries if e["url"].endswith(f"/window/{GAME}")
               and e.get("result", {}).get("frames")]
    ids = {(w["gameMetadata"]["blueTeamMetadata"]["esportsTeamId"],
            w["gameMetadata"]["redTeamMetadata"]["esportsTeamId"]) for w in windows}
    assert len(ids) == 1
    playing = [r for r in timeline if r["status"] == "in_game"]
    assert playing
    assert {(r["blue_id"], r["red_id"]) for r in playing} == ids
    assert {(r["blue"], r["red"]) for r in playing} == {("T1", "Gen.G")}


def test_replay_window_sides_override_stale_recorded_schedule(entries):
    # In this session the schedule corrects itself before frames arrive. Hold
    # its earlier REAL response stale, while replaying windows at their actual
    # availability times, to exercise the disagreement that caused the bug.
    class StaleSchedule(ReplayClient):
        def _request(self, url, params=None, key=True, empty=False):
            now = self.clock
            if "/window/" not in url:
                self.clock = min(now, livestats._parse_ts("2099-01-01T12:00:30Z"))
            try:
                return super()._request(url, params, key, empty)
            finally:
                self.clock = now

    client = StaleSchedule(FIXTURE)
    model, metadata = ingame.load_model()
    context = live.load_context()
    tracker = live.LiveTracker(model, metadata, context, client=client, league="worlds")
    client.clock = livestats._parse_ts("2099-01-01T12:03:10Z")
    assert live.parse_event(live.merge_event(client.live_events()[0], client.event_details(SERIES_1))).blue == "Gen.G"
    tracker.poll(now=client.clock)
    assert tracker.error is None
    assert tracker.status == "in_game" and not tracker.pipeline.history.empty
    assert (tracker.match.blue, tracker.match.red) == ("T1", "Gen.G")
    assert tracker.prior == live.rating_prior("T1", "Gen.G", context)


def test_replay_minute_clock_uses_real_game_start(timeline, entries):
    start = game_start(entries)
    playing = [r for r in timeline if r["status"] == "in_game" and r["caught_up"]]
    assert len(playing) >= 50
    for row in playing:
        elapsed = (livestats._parse_ts(row["latest_ts"]) - start).total_seconds() / 60
        assert abs(row["minute"] - elapsed) < 1.5, row
    assert max(r["minute"] for r in playing) >= 10


def test_replay_backfill_includes_first_recorded_window(timeline, entries):
    start = game_start(entries)
    rows = [r for r in timeline if r["game_id"] == GAME and r["first_frame_ts"]]
    assert rows
    assert all(abs((livestats._parse_ts(r["first_frame_ts"]) - start).total_seconds()) < 10 for r in rows)


def test_replay_progression_and_series_scores(timeline):
    states = []
    for row in timeline:
        key = row["match_id"], row["game_number"], row["status"], row["series_score"]
        if not states or states[-1] != key:
            states.append(key)
    assert (SERIES_1, 3, "game_starting", (1, 1)) in states
    assert (SERIES_1, 3, "in_game", (1, 1)) in states
    assert (SERIES_1, 3, "finished", (1, 1)) in states
    assert (SERIES_1, 3, "series_finished", (2, 1)) in states
    assert (SERIES_2, 1, "game_starting", (0, 0)) in states
    assert (SERIES_2, 2, "game_starting", (0, 1)) in states
    assert states[-1] == (SERIES_2, 2, "series_finished", (0, 2))
    assert [s[2] for s in states[:4]] == ["game_starting", "in_game", "finished", "series_finished"]


def test_replay_never_returns_to_champion_select_mid_game(timeline):
    started = False
    for row in timeline:
        if row["game_id"] != GAME:
            continue
        started |= row["status"] == "in_game"
        if started:
            assert row["status"] != "game_starting", row


def test_replay_updates_rating_prior_when_sides_are_corrected(timeline):
    context = live.load_context()
    rows = [r for r in timeline if r["game_id"] == GAME]
    assert {r["blue"] for r in rows} == {"T1", "Gen.G"}
    for row in rows:
        assert row["prior_logit"] == pytest.approx(live.rating_prior(row["blue"], row["red"], context).logit)


def test_replay_probability_is_finite_and_moves_with_gold(timeline):
    # Use real predictions and real gold changes, deduplicating stale frames.
    playing = {r["frame_ts"]: r for r in timeline if r["status"] == "in_game"}
    assert len(playing) >= 50
    rows = list(playing.values())
    assert all(math.isfinite(r["p_blue"]) and 0 < r["p_blue"] < 1 for r in rows)
    ahead = [r["p_blue"] for r in rows if r["gold_diff"] > 1500]
    behind = [r["p_blue"] for r in rows if r["gold_diff"] < -500]
    assert len(ahead) > 5 and len(behind) > 5
    assert sum(ahead) / len(ahead) > sum(behind) / len(behind) + .1
    assert max(r["p_blue"] for r in rows) - min(r["p_blue"] for r in rows) > .2


def test_replay_normal_operation_has_no_feed_errors(timeline):
    assert all(r["error"] is None for r in timeline)


def test_fixture_is_compact_and_preserves_real_payload_quirks(entries):
    assert FIXTURE.stat().st_size < 2_000_000
    details = [e["result"]["data"]["event"] for e in entries if e["url"].endswith("getEventDetails")]
    assert details and all("id" not in e["match"] for e in details)
    assert all("state" not in e for e in details)
    frames = [f for e in entries for f in e.get("result", {}).get("frames", [])]
    assert frames
    for f in frames:
        assert set(f) == {"rfc460Timestamp", "gameState", "blueTeam", "redTeam"}
        livestats.frame_row(f)  # compact payload still satisfies the serving boundary
        assert all(set(p) == {"creepScore", "level"} for side in ("blueTeam", "redTeam")
                   for p in f[side]["participants"])


def lookup_record(t, url, params, *, result=None, error=None):
    row = {"t": t, "url": url, "params": params, "empty": "/window/" in url}
    row["error" if error is not None else "result"] = error if error is not None else result
    return row


def write_recording(tmp_path, rows):
    path = tmp_path / "feed.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_client_uses_latest_identical_request_as_of_clock(tmp_path):
    url = f"{livestats.GW}/getEventDetails"
    params = {"hl": "en-US", "id": "one"}
    rows = [lookup_record("2026-10-31T20:00:00Z", url, params, result={"version": 1}),
            lookup_record("2026-10-31T20:00:20Z", url, params, error="recorded outage"),
            lookup_record("2026-10-31T20:00:30Z", url, params, result={"version": 3})]
    client = ReplayClient(write_recording(tmp_path, rows[::-1]))  # input order need not be sorted
    client.clock = livestats._parse_ts("2026-10-31T20:00:19Z")
    assert client._request(url, dict(reversed(list(params.items())))) == {"version": 1}
    client.clock += dt.timedelta(seconds=1)
    with pytest.raises(live.FeedError, match="recorded outage"):
        client._request(url, params)
    client.clock += dt.timedelta(seconds=10)
    assert client._request(url, params) == {"version": 3}
    with pytest.raises(live.FeedError, match="No recorded response"):
        client.event_details("different-id")


def test_client_window_alignment_nearest_fallback_and_no_future_data(tmp_path):
    url = f"{livestats.FEED}/window/one"
    at = livestats._parse_ts("2026-10-31T20:00:00Z")
    rows = [lookup_record("2026-10-31T21:00:00Z", url,
                          {"startingTime": livestats._iso(at + dt.timedelta(seconds=s))},
                          result={"frames": [{"offset": s}]}) for s in (0, 20)]
    rows.append(lookup_record("2026-10-31T21:00:10Z", url,
                              {"startingTime": livestats._iso(at + dt.timedelta(seconds=10))},
                              error="window unavailable"))
    client = ReplayClient(write_recording(tmp_path, rows))
    client.clock -= dt.timedelta(microseconds=1)
    assert client.window("one", at) == {"frames": []}
    client.clock += dt.timedelta(microseconds=1)
    assert client.window("one", at + dt.timedelta(seconds=19))["frames"] == [{"offset": 0}]
    assert client.window("one", at + dt.timedelta(seconds=30))["frames"] == [{"offset": 20}]
    assert client.window("one", at + dt.timedelta(seconds=40)) == {"frames": []}
    assert client.window("other-game", at) == {"frames": []}
    # Returned objects cannot corrupt subsequent requests.
    client.window("one", at)["frames"].clear()
    assert client.window("one", at)["frames"]
    client.clock += dt.timedelta(seconds=10)
    with pytest.raises(live.FeedError, match="window unavailable"):
        client.window("one", at + dt.timedelta(seconds=10))


@pytest.mark.parametrize("step", [0, -1, float("inf"), float("nan")])
def test_replay_rejects_invalid_step(step):
    with pytest.raises(ValueError, match="step_s"):
        replay_session(FIXTURE, step_s=step)
