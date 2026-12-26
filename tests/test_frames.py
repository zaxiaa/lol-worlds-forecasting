"""The frame fetchers can't be run in CI (API key / unofficial feed), so these
tests feed them responses shaped like the documented APIs and check the
output lands in the schema `ingame` trains on."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from lolworlds import ingame, livestats, soloq


@pytest.mark.parametrize("endpoint,call", [
    ("getLeagues", lambda: livestats.leagues()),
    ("getSchedule", lambda: livestats.completed_matches("lck", "2026-01-01")),
    ("getEventDetails", lambda: livestats.match_games("match")),
])
def test_required_feed_metadata_reports_unavailable_endpoint(monkeypatch, endpoint, call):
    monkeypatch.setattr(livestats, "_get", lambda *args: None)
    with pytest.raises(RuntimeError, match=f"Required feed metadata unavailable: .*{endpoint}"):
        call()


def test_required_feed_metadata_preserves_successful_response(monkeypatch):
    body = {"data": {"leagues": [{"id": "lck"}]}}
    monkeypatch.setattr(livestats, "_get", lambda *args: body)
    assert livestats._required("unused", {}) is body
    assert livestats.leagues() == body["data"]["leagues"]


def _participant_frames(gold_b, gold_r):
    return {str(i): {"totalGold": gold_b if i <= 5 else gold_r, "minionsKilled": 10,
                     "jungleMinionsKilled": 2, "level": 3} for i in range(1, 11)}


def test_soloq_timeline_parsing(monkeypatch):
    match = {"info": {"gameDuration": 1500, "gameVersion": "16.21.123.4567",
                      "participants": [{"participantId": i, "teamId": 100 if i <= 5 else 200} for i in range(1, 11)],
                      "teams": [{"teamId": 100, "win": True}, {"teamId": 200, "win": False}]}}
    frames = [
        {"participantFrames": _participant_frames(500, 500), "events": []},
        {"participantFrames": _participant_frames(900, 800), "events": [
            {"type": "CHAMPION_KILL", "killerId": 2},
            {"type": "BUILDING_KILL", "teamId": 200, "buildingType": "TOWER_BUILDING"},  # red lost a tower
            {"type": "ELITE_MONSTER_KILL", "killerTeamId": 200, "monsterType": "DRAGON"},
        ]},
    ]
    monkeypatch.setattr(soloq, "_get", lambda url: {"info": {"frames": frames}} if url.endswith("/timeline") else match)
    df = soloq.timeline_frame_table("asia", "KR_1")
    last = df.iloc[-1]
    assert (last.b_kills, last.b_towers, last.r_towers, last.r_dragons) == (1, 1, 0, 1)
    assert last.b_gold - last.r_gold == 500 and df.patch.iloc[0] == "16.21" and df.blue_win.iloc[0] == 1
    rows = ingame._frame_rows(df, "soloq", "match_id")
    assert rows.iloc[-1].tower_diff == 1 and rows.iloc[-1].dragon_diff == -1


def test_livestats_window_parsing(monkeypatch):
    t0 = dt.datetime(2026, 10, 28, 20, 0, 3, tzinfo=dt.timezone.utc)

    def team(gold, towers, state_dragons):
        return {"totalGold": gold, "totalKills": 1, "towers": towers, "inhibitors": 0, "barons": 0,
                "dragons": state_dragons,
                "participants": [{"participantId": i, "level": 5, "creepScore": 30} for i in range(5)]}

    def frame(t, gold_b, state="in_game"):
        return {"rfc460Timestamp": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "gameState": state,
                "blueTeam": team(gold_b, 1, ["ocean"]), "redTeam": team(2500, 0, [])}

    meta = {"patchVersion": "16.21", "blueTeamMetadata": {"participantMetadata": [
        {"participantId": i, "championId": f"C{i}", "role": r} for i, r in enumerate(["top", "jungle", "mid", "bottom", "support"])]},
        "redTeamMetadata": {"participantMetadata": [
            {"participantId": i + 5, "championId": f"D{i}", "role": r} for i, r in enumerate(["top", "jungle", "mid", "bottom", "support"])]}}
    calls = []

    def fake_get(url, params=None, key=True):
        calls.append(params)
        if not params:  # parameterless window: a finished game returns its END
            return {"gameMetadata": meta, "frames": [frame(t0 + dt.timedelta(minutes=30), 9999, "finished")]}
        t = dt.datetime.strptime(params["startingTime"], "%Y-%m-%dT%H:%M:%S.000Z").replace(tzinfo=dt.timezone.utc)
        minute = int((t - t0).total_seconds() // 60)
        if minute < 2:
            return {"frames": [frame(t, 2500, "paused")]}  # lobby before the game starts
        if minute == 4:
            return {"frames": [frame(t, 2500, "paused")]}  # tactical pause mid-game
        state = "finished" if minute >= 10 else "in_game"
        return {"gameMetadata": meta, "frames": [frame(t, 2500 + 100 * minute, state)]}

    monkeypatch.setattr(livestats, "_get", fake_get)
    monkeypatch.setattr(livestats.time, "sleep", lambda s: None)
    # without a start hint the end-of-game window must be rejected, not used as t0
    assert livestats.game_frames("123") is None
    df = livestats.game_frames("123", start_hint=t0)
    assert calls[-1]["startingTime"].endswith(":00.000Z")  # 10 s aligned
    # minutes 2..9 are in game, minute 4 paused, minute 10 finished: 7 frames, no outcome frame
    assert len(df) == 7 and (df.state == "in_game").all()
    assert np.allclose(df.minute.diff().dropna(), 1.0)
    rows = ingame._frame_rows(df, "pro_frames", "esports_game_id")
    assert rows.gold_diff.tolist() == [100 * m for m in (2, 3, 5, 6, 7, 8, 9)]
    assert (rows.dragon_diff == 1).all()
