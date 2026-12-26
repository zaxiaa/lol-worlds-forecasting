"""Live responses are mocks; serving/replay checks use local saved artifacts."""
import copy
import datetime as dt
import shutil
import socket
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lolworlds import data, ingame, live, livestats
from lolworlds.series import p_series_state

T0 = dt.datetime(2026, 10, 28, 20, tzinfo=live.UTC)
CONTEXT = {"names": {"b": "Blue Esports", "r": "Red Gaming"},
           "strength": {"b": 100., "r": 0.}, "side": 30.}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Network is forbidden in live tests")
    monkeypatch.setattr(socket, "create_connection", fail)
    monkeypatch.setattr(livestats.urllib.request, "urlopen", fail)


@pytest.fixture
def work_dir():
    base = Path(__file__).resolve().parents[1] / ".tmp-test"
    base.mkdir(exist_ok=True)
    path = base / f"live-test-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == base.resolve()
        shutil.rmtree(path)


@pytest.fixture
def serving():
    return ingame.load_model()


def team(gold):
    return {"totalGold": gold, "totalKills": 2, "towers": 1, "inhibitors": 0,
            "barons": 0, "dragons": ["ocean"],
            "participants": [{"creepScore": 30, "level": 5} for _ in range(5)]}


def frame(seconds, state="in_game"):
    return {"rfc460Timestamp": livestats._iso(T0 + dt.timedelta(seconds=seconds)),
            "gameState": state, "blueTeam": team(2500 + seconds * 2), "redTeam": team(2500)}


def event(match_id="m", league="worlds", active=True):
    return {"type": "match", "state": "inProgress", "startTime": livestats._iso(T0),
            "league": {"slug": league, "name": league, "id": league},
            "match": {"id": match_id, "strategy": {"type": "bestOf", "count": 5},
                      "teams": [{"id": "1", "name": "Blue Esports", "result": {"gameWins": 1}},
                                {"id": "2", "name": "Red Gaming", "result": {"gameWins": 0}}],
                      "games": [{"id": "123", "number": 2, "state": "inProgress" if active else "completed",
                                 "teams": [{"id": "1", "side": "blue"}, {"id": "2", "side": "red"}]}]}}


def install_feed(monkeypatch, events, current, state="in_game"):
    calls = []
    def get(url, params=None, key=True, **kwargs):
        calls.append((url, params, key))
        if url.endswith("/getLive"):
            return {"data": {"schedule": {"events": events}}}
        if url.endswith("/getEventDetails"):
            return {"data": {"event": next(e for e in events if e["match"]["id"] == params["id"])}}
        assert "/window/" in url and not key
        t = livestats._parse_ts(params["startingTime"])
        assert t.second % 10 == 0 and t.microsecond == 0
        seconds = min(int((t - T0).total_seconds()), current)
        if seconds < 0:
            return None  # no window before the actual start
        return {"frames": [frame(seconds, state if seconds == current else "in_game")]}
    monkeypatch.setattr(livestats, "_get", get)
    return calls


def test_discovery_latest_alignment_and_training_schema(monkeypatch, serving):
    calls = install_feed(monkeypatch, [event()], 130)
    tracker = live.LiveTracker(*serving, CONTEXT, delay=60)
    tracker.poll(T0 + dt.timedelta(seconds=193))
    assert not tracker.error and tracker.status == "in_game" and tracker.caught_up
    assert tracker.match.game_id == "123" and tracker.match.blue_wins == 1
    assert tracker.latest_ts == T0 + dt.timedelta(seconds=130)
    assert tracker.pipeline.history.minute.tolist() == [0., 1., 2., 130 / 60]
    latest = tracker.pipeline.history.iloc[-1]
    assert latest.b_gold == 2760 and latest.b_cs == 150 and latest.b_levels == 25
    rows = live.model_rows(tracker.pipeline.history, tracker.prior.logit)
    assert (rows.domain_pro == 1).all() and (rows.domain == "pro_frames").all()
    assert rows.gold_diff.iloc[-1] == 260
    expected = ingame.predict(serving[0], rows, serving[1])
    np.testing.assert_allclose(tracker.pipeline.history.p_blue, expected, atol=1e-15, rtol=0)
    assert tracker.prior.logit == pytest.approx(130 * np.log(10) / 400)
    assert live.series_probability(tracker.match, tracker.prior, tracker.pipeline) == pytest.approx(
        p_series_state(tracker.prior.future, 1, 0, 5, tracker.pipeline.probability))
    n = len(calls)
    tracker.poll(T0 + dt.timedelta(seconds=195))
    assert len(calls) == n  # throttle repeated Streamlit reruns


def test_league_filter_selector_and_active_game_preferred(monkeypatch, serving):
    events = [event("gap", active=False), event("one"), event("two", "lck")]
    install_feed(monkeypatch, events, 120)
    client = live.LiveClient()
    assert [e["match"]["id"] for e in client.live_events("LCK")] == ["two"]
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0 + dt.timedelta(seconds=180))
    assert tracker.status == "select_match" and tracker.pipeline is None
    assert tracker.matches[0].active
    tracker.next_poll = None
    tracker.poll(T0 + dt.timedelta(seconds=180), "two")
    assert tracker.match.match_id == "two"


def test_pause_finished_and_score_update_without_double_count(monkeypatch, serving):
    e = event()
    install_feed(monkeypatch, [e], 120, "paused")
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0 + dt.timedelta(seconds=180))
    assert tracker.status == tracker.pipeline.state == "paused"
    assert len(tracker.pipeline.history) == 2  # paused sample never predicted
    before = tracker.pipeline.probability
    install_feed(monkeypatch, [e], 120, "finished")
    tracker.poll(T0 + dt.timedelta(seconds=190))
    assert tracker.status == tracker.pipeline.state == "finished"
    assert tracker.pipeline.probability == before
    assert live.series_probability(tracker.match, tracker.prior, tracker.pipeline) is None
    e["match"]["games"][0]["state"] = "completed"
    e["match"]["teams"][0]["result"]["gameWins"] = 2
    tracker.poll(T0 + dt.timedelta(seconds=200))
    assert tracker.status == "between_games"
    assert live.series_probability(tracker.match, tracker.prior, tracker.pipeline) == pytest.approx(
        p_series_state(tracker.prior.future, 2, 0, 5))
    # The next game swaps sides. Reset the trajectory and orient score/prior.
    g = copy.deepcopy(e["match"]["games"][0])
    g.update(id="124", number=3, state="inProgress", startTime=livestats._iso(T0 + dt.timedelta(seconds=200)))
    g["teams"] = [{"id": "2", "side": "blue"}, {"id": "1", "side": "red"}]
    e["match"]["games"].append(g)
    install_feed(monkeypatch, [e], 210)
    tracker.poll(T0 + dt.timedelta(seconds=270))
    assert tracker.match.blue == "Red Gaming" and tracker.match.red_wins == 2
    assert tracker.pipeline.history.minute.iloc[0] == 0
    assert tracker.prior.logit < 0


def test_finished_detected_before_history_catches_up(monkeypatch, serving):
    install_feed(monkeypatch, [event()], 1800, "finished")
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0 + dt.timedelta(seconds=1860))
    assert tracker.status == tracker.pipeline.state == "finished"
    assert not tracker.caught_up
    assert "finished" not in tracker.pipeline.history.state.tolist()


def test_unique_active_game_selected_over_series_gap(monkeypatch, serving):
    install_feed(monkeypatch, [event("gap", active=False), event("active")], 120)
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0 + dt.timedelta(seconds=180))
    assert tracker.match.match_id == "active" and not tracker.error


def test_start_hint_from_discovery_and_empty_pre_game_windows(monkeypatch, serving):
    e = event()
    e["startTime"] = livestats._iso(T0 - dt.timedelta(minutes=2))
    install_feed(monkeypatch, [e], 120)
    client = live.LiveClient()
    original = client.event_details
    def details(match_id):
        result = copy.deepcopy(original(match_id))
        result.pop("startTime")
        return result
    monkeypatch.setattr(client, "event_details", details)
    tracker = live.LiveTracker(*serving, CONTEXT, client=client)
    tracker.poll(T0 + dt.timedelta(seconds=180))
    assert not tracker.error and tracker.caught_up
    assert tracker.pipeline.history.minute.tolist() == [0., 1., 2.]


def test_missing_score_and_repeated_history_are_explicit(monkeypatch, serving):
    e = event()
    e["match"]["teams"][0].pop("result")
    install_feed(monkeypatch, [e], 120)
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0 + dt.timedelta(seconds=180))
    assert live.series_probability(tracker.match, tracker.prior, tracker.pipeline) is None
    sample_count = tracker.samples
    monkeypatch.setattr(tracker.client, "window", lambda *args: {"frames": [frame(120)]})
    # Force a repeated old historical response while the latest window advances.
    tracker.cursor = T0 + dt.timedelta(seconds=120)
    tracker.poll(T0 + dt.timedelta(seconds=190))
    assert "repeated" in tracker.error and tracker.samples == sample_count


def test_no_live_events_is_a_waiting_state(monkeypatch, serving):
    install_feed(monkeypatch, [], 0)
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0)
    assert tracker.status == "waiting" and tracker.error is None and tracker.pipeline is None


def test_network_backoff_retains_frame_and_marks_lag(monkeypatch, serving):
    install_feed(monkeypatch, [event()], 120)
    tracker = live.LiveTracker(*serving, CONTEXT)
    tracker.poll(T0 + dt.timedelta(seconds=180))
    before = tracker.pipeline.history.copy()
    calls = []
    def broken(*args, **kwargs):
        calls.append(1)
        raise OSError("offline")
    monkeypatch.setattr(livestats, "_get", broken)
    for second, expected in [(190, 200), (200, 220), (220, 260), (260, 320)]:
        tracker.poll(T0 + dt.timedelta(seconds=second))
        assert tracker.next_poll == T0 + dt.timedelta(seconds=expected)
    tracker.poll(T0 + dt.timedelta(seconds=270))
    assert len(calls) == 4 and "offline" in tracker.error
    pd.testing.assert_frame_equal(before, tracker.pipeline.history)
    assert any("stale" in w for w in tracker.warnings(T0 + dt.timedelta(seconds=400)))
    install_feed(monkeypatch, [event()], 270)
    tracker.poll(T0 + dt.timedelta(seconds=330))
    assert tracker.error is None and tracker.failures == 0


def test_unmatched_and_ambiguous_team_neutral_fallback(serving):
    assert live.match_team("BLUE esports", CONTEXT) == "b"
    assert live.match_team("Red", CONTEXT) == "r"
    prior = live.rating_prior("Unknown Team", "Red Gaming", CONTEXT)
    assert prior.logit == 0 and prior.future == .5 and "Unknown Team" in prior.warning
    context = copy.deepcopy(CONTEXT)
    context["names"]["other"] = "Blue Academy"
    context["strength"]["other"] = 50
    assert live.match_team("Blue", context) is None
    pipeline = live.FramePipeline(*serving, prior)
    pipeline.ingest(livestats.frame_row(frame(0)) | {"minute": 0, "esports_game_id": "123"})
    assert np.isfinite(pipeline.probability)


def test_saved_game_replay_is_exactly_offline_serving(serving):
    game_id = "115660540726095014"
    replay = live.Replay(game_id, *serving, live.load_context())
    # Exercise successive partial-prefix updates, then the complete saved file.
    for minute in (0., 5., 10., 20., float("inf")):
        history = replay.advance(minute)
        expected = ingame.predict(serving[0], live.model_rows(history, replay.prior.logit), serving[1])
        np.testing.assert_array_equal(history.p_blue.to_numpy(), expected)
    saved = pd.read_parquet(data.ROOT / f"data/frames/pro/{game_id}.parquet")
    assert replay.complete and len(history) == len(saved)
    np.testing.assert_array_equal(history.minute, saved.minute)
    np.testing.assert_array_equal(history.p_blue, ingame.predict(
        serving[0], live.model_rows(saved, replay.prior.logit), serving[1]))
    assert replay.pipeline.state == "in_game"  # EOF is explicitly replay complete, never live


def test_replay_pause_and_finish(work_dir, serving):
    rows = [livestats.frame_row(frame(t, state)) | {"minute": i, "esports_game_id": "123"}
            for i, (t, state) in enumerate([(0, "in_game"), (60, "paused"), (120, "in_game"), (180, "finished")])]
    pd.DataFrame(rows).to_parquet(work_dir / "123.parquet")
    replay = live.Replay("123", *serving, CONTEXT, root=work_dir)
    replay.advance(1)
    assert replay.pipeline.state == "paused" and len(replay.pipeline.history) == 1
    replay.advance(3)
    assert replay.complete and replay.pipeline.state == "finished"
    assert replay.pipeline.history.minute.tolist() == [0, 2]


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_replay_page_renders_offline(work_dir, monkeypatch, mode):
    import tempfile
    def workspace_temp(*args, **kwargs):
        path = work_dir / f"streamlit-{uuid.uuid4().hex}"
        path.mkdir()
        return str(path)
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "mkdtemp", workspace_temp)
        from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("LOLWORLDS_THEME", mode)
    monkeypatch.setattr("sys.argv", ["live_app.py", "--replay", "115660540726095014", "--speed", "3600"])
    app = AppTest.from_file(str(Path(live.__file__).with_name("live_app.py"))).run(timeout=30)
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 1
    assert len(app.dataframe) == 2
    assert len(app.metric) == 4


@pytest.mark.parametrize("state,message", [("paused", "Paused"), ("finished", "Game over"),
                                           ("between_games", "Between games")])
def test_live_page_marks_game_state(work_dir, monkeypatch, state, message):
    import tempfile
    def workspace_temp(*args, **kwargs):
        path = work_dir / f"streamlit-{uuid.uuid4().hex}"
        path.mkdir()
        return str(path)
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "mkdtemp", workspace_temp)
        from streamlit.testing.v1 import AppTest
    install_feed(monkeypatch, [event(active=state != "between_games")], 120,
                 "finished" if state == "between_games" else state)
    original = live.LiveTracker.poll
    monkeypatch.setattr(live.LiveTracker, "poll", lambda self, now=None, match_id=None:
                        original(self, T0 + dt.timedelta(seconds=180), match_id))
    monkeypatch.setattr("sys.argv", ["live_app.py"])
    app = AppTest.from_file(str(Path(live.__file__).with_name("live_app.py"))).run(timeout=30)
    assert not app.exception
    assert any(message in element.value for element in app.info)
    assert not any("Live Â· game in progress" in element.value for element in app.info)


def test_cli_launches_live_and_replay_without_network(monkeypatch):
    import subprocess
    import sys
    from lolworlds import cli
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(sys, "argv", ["lolworlds", "live", "--league", "worlds"])
    cli.main()
    assert "--league" in calls[-1] and "worlds" in calls[-1]
    monkeypatch.setattr(sys, "argv", ["lolworlds", "live", "--replay", "123", "--speed", "120"])
    cli.main()
    assert calls[-1][0] == sys.executable and "live_app.py" in calls[-1][4]
    assert calls[-1][-2:] == ["--replay", "123"]



def test_window_team_ids_override_schedule_sides():
    from lolworlds.live import Match
    m = Match("1", "Worlds", "T1", "KT", "9", 5, 5, 2, 2, "inProgress", None, True, "t1", "kt")
    win = {"gameMetadata": {"blueTeamMetadata": {"esportsTeamId": "kt"}, "redTeamMetadata": {"esportsTeamId": "t1"}}}
    o = m.oriented(win)
    assert (o.blue, o.red, o.blue_id, o.red_id) == ("KT", "T1", "kt", "t1")
    assert m.oriented({"gameMetadata": {}}) is m  # no evidence: keep the schedule
    assert m.oriented({"gameMetadata": {"blueTeamMetadata": {"esportsTeamId": "t1"},
                                        "redTeamMetadata": {"esportsTeamId": "kt"}}}) is m


def test_event_details_without_match_id_still_parse():
    # shape of the real 2026-10-31 Worlds payloads: details' match has no "id"
    from lolworlds.live import merge_event, parse_event
    event = {"id": "e1", "state": "inProgress", "startTime": "2026-10-31T20:00:00Z", "league": {"name": "Worlds"},
             "match": {"id": "m1", "teams": [{"id": "a", "name": "LYON"}, {"id": "b", "name": "LOS"}],
                       "strategy": {"count": 3}}}
    details = {"id": "e1", "league": {"name": "Worlds"},
               "match": {"strategy": {"count": 3},
                         "teams": [{"id": "a", "name": "LYON", "result": {"gameWins": 0}},
                                   {"id": "b", "name": "LOS", "result": {"gameWins": 1}}],
                         "games": [{"number": 1, "id": "g1", "state": "completed",
                                    "teams": [{"id": "a", "side": "blue"}, {"id": "b", "side": "red"}]},
                                   {"number": 2, "id": "g2", "state": "inProgress",
                                    "teams": [{"id": "b", "side": "blue"}, {"id": "a", "side": "red"}]}]}}
    m = parse_event(merge_event(event, details))
    assert (m.match_id, m.game_id, m.active, m.blue, m.red, m.blue_wins, m.red_wins) == ("m1", "g2", True, "LOS", "LYON", 1, 0)


def test_current_or_next_match_prefers_live():
    from lolworlds.live import current_or_next_match

    class C:
        def live_events(self, league):
            return [{"match": {"teams": [{"name": "LYON"}, {"name": "LOS"}]}}]
    assert current_or_next_match("worlds", client=C()) == ("LYON", "LOS", "live")


def test_champion_select_is_a_state_not_an_error():
    import datetime as dt
    from lolworlds.live import LiveTracker, RatingPrior

    class C:
        def live_events(self, league):
            return [{"state": "inProgress", "startTime": "2026-10-31T20:00:00Z", "league": {"name": "Worlds"},
                     "match": {"id": "m1", "teams": [{"id": "a", "name": "LYON"}, {"id": "b", "name": "LOS"}],
                               "strategy": {"count": 3}}}]
        def event_details(self, match_id):
            return {"match": {"teams": [{"id": "a", "name": "LYON", "result": {"gameWins": 1}},
                                        {"id": "b", "name": "LOS", "result": {"gameWins": 1}}],
                              "games": [{"number": 3, "id": "g3", "state": "inProgress",
                                         "teams": [{"id": "a", "side": "blue"}, {"id": "b", "side": "red"}]}]}}
        def window(self, game_id, t):
            return {"frames": []}

    import lolworlds.live as live
    orig = live.rating_prior
    live.rating_prior = lambda *a, **k: RatingPrior(0.0, 0.5)
    try:
        t = LiveTracker(None, None, None, client=C(), league="worlds")
        t.poll(now=dt.datetime(2026, 10, 31, 21, 0, tzinfo=dt.timezone.utc))
    finally:
        live.rating_prior = orig
    assert t.status == "game_starting" and t.error is None and t.match.number == 3


def test_series_header():
    from lolworlds.live import Match
    from lolworlds.live_app import series_header
    m = Match("m", "Worlds", "LYON", "LÃ˜S", "g3", 3, 3, 1, 1, "inProgress", None, True)
    assert series_header(m, m.blue, m.red) == "Game 3 of a Bo3 Â· LYON 1â€“1 LÃ˜S"
    m2 = Match("m", "Worlds", "A", "B", "g1", 1, None, None, None, "inProgress", None, True)
    assert series_header(m2, "A", "B") == "Game 1"


def test_tracker_moves_on_when_the_followed_series_ends():
    import datetime as dt
    import lolworlds.live as live
    from lolworlds.live import LiveTracker, RatingPrior

    def event(mid, a, b):
        return {"state": "inProgress", "startTime": "2026-10-31T20:00:00Z", "league": {"name": "Worlds"},
                "match": {"id": mid, "teams": [{"id": a, "name": a}, {"id": b, "name": b}], "strategy": {"count": 3}}}

    def details(a, b, state):
        return {"match": {"teams": [{"id": a, "name": a, "result": {"gameWins": 0}},
                                    {"id": b, "name": b, "result": {"gameWins": 0}}],
                          "games": [{"number": 1, "id": f"g-{a}", "state": state,
                                     "teams": [{"id": a, "side": "blue"}, {"id": b, "side": "red"}]}]}}

    class C:
        live = [event("m1", "LYON", "LOS")]
        def live_events(self, league):
            return self.live
        def event_details(self, mid):
            return details("LYON", "LOS", "completed") if mid == "m1" else details("HLE", "BLG", "inProgress")
        def window(self, game_id, t):
            return {"frames": []}

    orig = live.rating_prior
    live.rating_prior = lambda *a, **k: RatingPrior(0.0, 0.5)
    try:
        c = C()
        t = LiveTracker(None, None, None, client=c, league="worlds")
        t.poll(now=dt.datetime(2026, 10, 31, 21, 0, tzinfo=dt.timezone.utc))
        assert t.match.match_id == "m1"
        c.live = []  # series over, next one not started: keep showing the final state
        t.next_poll = None; t.poll(now=dt.datetime(2026, 10, 31, 22, 0, tzinfo=dt.timezone.utc))
        assert t.match.match_id == "m1"
        c.live = [event("m2", "HLE", "BLG")]  # the next series goes live
        t.next_poll = None; t.poll(now=dt.datetime(2026, 10, 31, 23, 0, tzinfo=dt.timezone.utc))
        assert t.match.match_id == "m2"
    finally:
        live.rating_prior = orig
