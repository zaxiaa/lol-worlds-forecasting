"""Schedule results: field mapping, completed vs pending, no double counting."""
import pandas as pd

from lolworlds import schedule

EVENTS = [
    {"type": "match", "startTime": "2026-10-30T23:00:00Z", "state": "completed",
     "match": {"teams": [{"name": "G2 Esports", "result": {"gameWins": 0}}, {"name": "Hanwha Life Esports", "result": {"gameWins": 2}}]}},
    {"type": "match", "startTime": "2026-10-30T20:00:00Z", "state": "completed",
     "match": {"teams": [{"name": "LOS", "result": {"gameWins": 2}}, {"name": "Team Liquid Alienware", "result": {"gameWins": 1}}]}},
    {"type": "match", "startTime": "2026-10-31T23:00:00Z", "state": "unstarted",
     "match": {"teams": [{"name": "Hanwha Life Esports", "result": {"gameWins": 0}}, {"name": "BILIBILI GAMING", "result": {"gameWins": 0}}]}},
    {"type": "match", "startTime": "2026-11-03T22:00:00Z", "state": "unstarted",
     "match": {"teams": [{"name": "TBD"}, {"name": "TBD"}]}},
]
FIELD = ["G2 Esports", "Hanwha Life Esports", "LØS", "Team Liquid", "Bilibili Gaming"]


def test_feed_series_maps_names_and_splits_states():
    done, pending = schedule.feed_series(FIELD, "2026-10-23", events=EVENTS)
    assert (pd.Timestamp("2026-10-30 23:00"), "G2 Esports", "Hanwha Life Esports", 0, 2) in done
    assert any(d[1:3] == ("LØS", "Team Liquid") for d in done)
    assert pending == [("Hanwha Life Esports", "Bilibili Gaming", 0, 0)]


def test_merge_skips_series_chaincc_already_has():
    done, _ = schedule.feed_series(FIELD, "2026-10-23", events=EVENTS)
    chaincc = [(pd.Timestamp("2026-10-30 20:11"), "Team Liquid", "LØS")]
    new = schedule.merge_results(chaincc, done)
    assert [s[1:3] for s in new] == [("G2 Esports", "Hanwha Life Esports")]


def test_in_progress_score_is_kept():
    ev = [{"type": "match", "startTime": "2026-10-31T20:00:00Z", "state": "inProgress",
           "match": {"teams": [{"name": "LYON", "result": {"gameWins": 1}}, {"name": "LOS", "result": {"gameWins": 1}}]}}]
    _, pending = schedule.feed_series(["LYON", "LØS"], "2026-10-23", events=ev)
    assert pending == [("LYON", "LØS", 1, 1)]


def test_sample_series_from_a_score():
    import numpy as np
    from lolworlds.series import sample_series
    rng = np.random.default_rng(0)
    assert all(sample_series(rng, 0.0, 3, (2, 0)) == (2, 0) for _ in range(5))  # already won
    assert all(sample_series(rng, 1.0, 3, (1, 1)) == (2, 1) for _ in range(5))


QF = [{"type": "match", "blockName": "Quarterfinals", "startTime": f"2026-11-0{3 + i}T22:00:00Z", "state": "unstarted",
       "match": {"teams": [{"name": a}, {"name": b}]}}
      for i, (a, b) in enumerate([("TOP ESPORTS", "Invictus Gaming"), ("Gen.G Esports", "LYON"),
                                  ("Dplus KIA", "BILIBILI GAMING"), ("T1", "Karmine Corp")])]
OLD_QF = [{"type": "match", "blockName": "Quarterfinals", "startTime": "2025-10-28T07:00:00Z", "state": "completed",
           "match": {"teams": [{"name": "kt Rolster"}, {"name": "Gen.G Esports"}]}}]
QF_FIELD = ["Top Esports", "Invictus Gaming", "Gen.G", "LYON", "Dplus Kia", "Bilibili Gaming", "T1", "Karmine Corp"]


def test_feed_bracket_uses_this_events_quarterfinals_in_schedule_order():
    b = schedule.feed_bracket(QF_FIELD, "2026-10-23", events=OLD_QF + QF)
    assert b == [("Top Esports", "Invictus Gaming"), ("Gen.G", "LYON"), ("Dplus Kia", "Bilibili Gaming"), ("T1", "Karmine Corp")]
    assert schedule.check_bracket(b, ["Gen.G", "Dplus Kia"])
    assert not schedule.check_bracket(b, ["Gen.G", "LYON"])  # both 3-0 teams in one half


def test_feed_bracket_incomplete_draw_is_none():
    tbd = QF[:3] + [{**QF[3], "match": {"teams": [{"name": "TBD"}, {"name": "TBD"}]}}]
    assert schedule.feed_bracket(QF_FIELD, "2026-10-23", events=tbd) is None


def test_quarterfinals_are_not_pending_swiss_series():
    _, pending = schedule.feed_series(QF_FIELD, "2026-10-23", events=QF)
    assert pending == []
