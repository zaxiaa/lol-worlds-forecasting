"""Offline forecast interactions, provenance, cache versions and feed injection."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import uuid
from unittest.mock import patch

import pandas as pd
import pytest
import streamlit as st


def _streamlit_temp(*args, **kwargs):
    path = Path(__file__).resolve().parents[1] / ".tmp-test" / f"forecast-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return str(path)


with patch("tempfile.mkdtemp", _streamlit_temp):
    from streamlit.testing.v1 import AppTest

from lolworlds import data, forecast, forecast_ui as ui, schedule
from lolworlds.chart_theme import TOKENS
from lolworlds.ratings import Params, RegionElo
from lolworlds.tournament import SeriesResult, Team


@pytest.fixture
def state():
    teams = [Team(f"Team {i}", str(i), f"R{i % 4}") for i in range(16)]
    model = RegionElo(Params(), team={t.team_id: i * 10. for i, t in enumerate(teams)},
                      team_league={t.team_id: t.region for t in teams}, calib=(0., 1.))
    # Eight qualified teams and eight eliminated teams; no Swiss games remain.
    played = [SeriesResult(teams[i].name, teams[8 + (i + j) % 8].name, 2, 0)
              for i in range(8) for j in range(3)]
    return forecast.State(Path("synthetic"), model, {"extra_sd": 100}, teams,
                          {t.name: t.team_id for t in teams}, played, [], [],
                          [(teams[i].name, teams[i + 1].name) for i in range(0, 8, 2)],
                          pd.Timestamp("2026-11-03"), 1., bracket_source="config")


@pytest.fixture(autouse=True)
def clear_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def event(a="Team 0", b="Team 1", *, state="unstarted", aw=0, bw=0):
    return {"type": "match", "startTime": "2026-11-03T18:00:00Z", "state": state,
            "blockName": "Quarterfinals", "match": {"teams": [
                {"name": a, "result": {"gameWins": aw}}, {"name": b, "result": {"gameWins": bw}}]}}


@pytest.fixture
def page_env(monkeypatch, state):
    events = [event()]
    calls = {"feed": [], "prepare": [], "simulate": []}
    original_simulate = forecast.simulate

    def feed():
        calls["feed"].append(1)
        return deepcopy(events)

    def prepare(snapshot, **kwargs):
        calls["prepare"].append((snapshot, kwargs))
        return replace(state, snap=snapshot)

    def simulate(state, n, seed, what_if=None):
        calls["simulate"].append((n, seed, what_if))
        return original_simulate(state, n=256, seed=seed, what_if=what_if)

    monkeypatch.setattr(data, "latest_snapshot", lambda: state.snap)
    monkeypatch.setattr(schedule, "worlds_events", feed)
    monkeypatch.setattr(forecast, "prepare", prepare)
    monkeypatch.setattr(forecast, "simulate", simulate)
    return events, calls


def page():
    return AppTest.from_string("from lolworlds.dashboard import forecast_page\nforecast_page()", default_timeout=20).run()


def bracket(at):
    return next(e.proto.body for e in at.get("html") if "fc-bracket" in e.proto.body)


def odds(at):
    return at.dataframe[0].value.set_index("team").sort_index()


def test_page_renders_live_odds_and_bracket(page_env):
    at = page()
    assert not at.exception
    assert len(at.radio) == 4
    assert len(at.dataframe) == 3  # comparison, existing bar table and stage table
    table = odds(at)
    assert 0 < len(table) <= 16 and (table[["Title odds (%)", "Unconditional (%)"]].max(axis=1) > 0).all()  # teams with no chance in either forecast are omitted
    assert all(odds(at)["Change (pp)"] == 0)
    html = bracket(at)
    assert all(text in html for text in ("Quarterfinals", "Semifinals", "Final", "QF1", "SF1", "Team 7"))
    captions = " ".join(c.value for c in at.caption)
    assert "computed at" in captions and "UTC" in captions and "Â±0.7" in captions
    assert "Every number on this page comes from held-out" not in captions
    assert page_env[1]["simulate"] == [(20_000, 2026, None)]


def test_what_if_changes_odds_and_bracket_and_reset_restores_them(page_env):
    at = page()
    unconditional, original_bracket = odds(at).copy(), bracket(at)
    at.radio[0].set_value("Team 0 wins").run()
    assert not at.exception
    hypothetical = odds(at)
    assert hypothetical.loc["Team 1", "Title odds (%)"] == 0
    assert hypothetical.loc["Team 1", "Change (pp)"] < 0
    assert not hypothetical.equals(unconditional)
    assert bracket(at) != original_bracket
    assert "Team 0 Â· Hypothetical winner" in bracket(at)
    assert any("Hypothetical forecast:" in info.value for info in at.info)
    assert page_env[1]["simulate"][-1][2] == {frozenset(("Team 0", "Team 1")): "Team 0"}
    # Reusing a scenario must not run simulate again.
    at.run()
    assert len(page_env[1]["simulate"]) == 2
    next(b for b in at.button if b.label == "Reset what-if").click().run()
    assert not at.exception
    assert all(r.value == "Model" for r in at.radio)
    pd.testing.assert_frame_equal(odds(at), unconditional)
    assert bracket(at) == original_bracket
    assert len(page_env[1]["simulate"]) == 2  # reset uses cached unconditional odds


def test_hypothetical_semifinal_unlocks_and_obsolete_choice_is_dropped(page_env):
    at = page()
    at.radio[0].set_value("Team 0 wins").run()
    at.radio[1].set_value("Team 2 wins").run()
    semifinal = next(r for r in at.radio if r.label.startswith("Semifinal"))
    semifinal.set_value("Team 0 wins").run()
    assert not at.exception
    assert len(page_env[1]["simulate"][-1][2]) == 3
    at.radio[0].set_value("Team 1 wins").run()
    choices = page_env[1]["simulate"][-1][2]
    assert frozenset(("Team 0", "Team 2")) not in choices
    semifinal = next(r for r in at.radio if r.label.startswith("Semifinal"))
    assert "Team 1 vs Team 2" in semifinal.label and semifinal.value == "Model"
    next(b for b in at.button if b.label == "Reset what-if").click().run()
    assert not at.exception
    assert len(at.radio) == 4
    assert all(odds(at)["Change (pp)"] == 0)


def test_feed_and_snapshot_versions_invalidate_prepare_and_simulate(page_env, monkeypatch):
    events, calls = page_env
    at = page()
    at.run()
    assert [len(calls[k]) for k in calls] == [1, 1, 1]
    ui.schedule_results.clear()  # expiry of the ten-minute cache, same results
    at.run()
    assert [len(calls[k]) for k in calls] == [2, 1, 1]
    events[0]["match"]["teams"][0]["image"] = "new-logo"
    ui.schedule_results.clear()
    at.run()
    assert [len(calls[k]) for k in calls] == [3, 1, 1]
    events[0].update(state="completed")
    events[0]["match"]["teams"][0]["result"]["gameWins"] = 3
    ui.schedule_results.clear()
    at.run()
    assert [len(calls[k]) for k in calls] == [4, 2, 2]
    assert calls["prepare"][-1][1]["schedule_events"][0]["state"] == "completed"
    monkeypatch.setattr(data, "latest_snapshot", lambda: Path("new-snapshot"))
    at.run()
    assert [len(calls[k]) for k in calls] == [4, 3, 3]
    assert not at.exception


@pytest.mark.parametrize("missing_snapshot", [False, True])
def test_csv_fallback_when_prepare_or_snapshot_fails(monkeypatch, state, tmp_path, missing_snapshot):
    reports = tmp_path / "reports"
    reports.mkdir()
    expected = forecast.simulate(state, n=32, seed=ui.SEED)
    path = reports / "worlds2026_forecast_2026-10-31.csv"
    expected.to_csv(path)
    monkeypatch.setattr(data, "ROOT", tmp_path)

    def fail(*args, **kwargs):
        raise FileNotFoundError("No snapshot") if missing_snapshot else OSError("offline model")

    monkeypatch.setattr(data, "latest_snapshot", fail if missing_snapshot else lambda: state.snap)
    monkeypatch.setattr(forecast, "prepare", fail)
    monkeypatch.setattr(schedule, "worlds_events", lambda: [])
    at = page()
    assert not at.exception
    assert not at.radio
    assert any("committed CSV" in w.value and path.name in w.value for w in at.warning)
    assert len(at.dataframe) == 2  # bar and heatmap still work
    assert set(at.dataframe[1].value.team) <= {t.name for t in state.teams}  # eliminated teams may be trimmed
    assert not any("computed at" in c.value for c in at.caption)


def test_missing_snapshot_and_csv_degrade_gracefully(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "ROOT", tmp_path)

    def missing():
        raise FileNotFoundError("No snapshot")

    monkeypatch.setattr(data, "latest_snapshot", missing)
    at = page()
    assert not at.exception
    assert any("No committed forecast CSV" in i.value for i in at.info)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_bracket_scores_feeders_and_theme(state, mode):
    # Reverse score orientation to catch assigning the score to the wrong team.
    state.ko_played = [SeriesResult("Team 1", "Team 0", 1, 3), SeriesResult("Team 2", "Team 3", 3, 2)]
    result = forecast.simulate(state, n=32, seed=ui.SEED).rename_axis("team").reset_index()
    html = ui.bracket_html(state, result, {}, TOKENS[mode])
    assert "Team 0 Â· Winner" in html and "QF1 Â· Completed" in html
    assert "<span class='fc-score'>3</span>" in html and "<span class='fc-score'>1</span>" in html
    assert TOKENS[mode]["surface"] in html and TOKENS[mode]["ink"] in html
    rounds = ui.bracket_rounds(state, {})
    assert rounds[1][0].entrants == ["Team 0", "Team 2"]
    assert rounds[1][0].feeders == ("QF1", "QF2")
    assert rounds[1][1].feeders == ("QF3", "QF4")
    assert rounds[2][0].feeders == ("SF1", "SF2")


def test_completed_series_are_not_controls_and_feed_results_are_named(page_env, state):
    state.ko_played = [SeriesResult("Team 0", "Team 1", 3, 1), SeriesResult("Team 2", "Team 3", 3, 2)]
    state.from_feed = [(pd.Timestamp("2026-11-03"), "Team 0", "Team 1", 3, 1)]
    state.pending = [("Team 0", "Team 8")]  # stale config pairing already completed in Swiss
    at = page()
    assert not at.exception
    assert len(at.radio) == 3  # two QFs and the known SF
    assert not any("Swiss" in r.label for r in at.radio)
    assert any("Semifinal SF1" in r.label for r in at.radio)
    assert any("Team 0 3â€“1 Team 1" in c.value and "feed" in c.value for c in at.caption)
    assert "Team 0 Â· Winner" in bracket(at)


def test_schedule_failure_is_cached_and_disclosed(page_env, monkeypatch):
    calls = []

    def fail():
        calls.append(1)
        raise OSError("schedule offline")

    monkeypatch.setattr(schedule, "worlds_events", fail)
    at = page()
    at.run()
    assert not at.exception
    assert calls == [1]
    assert any("schedule offline" in w.value for w in at.warning)
    assert page_env[1]["prepare"][0][1]["schedule_events"] == []


def test_cached_simulation_is_identical_to_library_for_same_seed(state):
    expected = forecast.simulate(state, n=ui.N_SIMULATIONS, seed=ui.SEED).rename_axis("team").reset_index()
    actual, _ = ui.simulated("unchanged", (), state)
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)


def test_supplied_schedule_preserves_prepare_and_simulation(monkeypatch, state, tmp_path):
    """The additive events argument uses precisely the library's original feed path."""
    import yaml
    from lolworlds import cli

    config = {"league": "WLDs", "main_event_start": "2026-10-23", "knockout_start": "2026-11-03",
              "teams": [{"name": t.name, "region": t.region} for t in state.teams]}
    (tmp_path / "worlds.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr(forecast, "ROOT", tmp_path)
    # Full Swiss records come from the snapshot; two knockout results from feed.
    games = pd.DataFrame({"league": ["WLDs"], "date": [pd.Timestamp("2026-10-24")],
                          "team_id_b": ["0"], "team_id_r": ["8"]})
    series = pd.DataFrame([{"start": pd.Timestamp("2026-10-24"), "team_a": state.ids[r.a],
                            "team_b": state.ids[r.b], "a_wins": r.a_wins, "b_wins": r.b_wins}
                           for r in state.played])
    monkeypatch.setattr(cli, "fit_model", lambda *a, **k: (state.model, games, state.rep, None))
    monkeypatch.setattr(data, "team_names", lambda g: {v: k for k, v in state.ids.items()})
    monkeypatch.setattr(data, "series_from_games", lambda g: series)
    events = [event(a, b, state="completed" if i < 2 else "unstarted", aw=3 if i < 2 else 0, bw=1 if i < 2 else 0)
              for i, (a, b) in enumerate(state.ko_draw)]
    # Distinct schedule times establish QF order.
    for i, e in enumerate(events):
        e["startTime"] = f"2026-11-0{3 + i}T18:00:00Z"
    # Numeric synthetic names (Team 1 / Team 10) are ambiguous to the real
    # fuzzy-name matcher. This test concerns feed injection, not team aliases.
    monkeypatch.setattr(schedule, "_name", lambda name, names: name if name in names else None)
    monkeypatch.setattr(schedule, "worlds_events", lambda: deepcopy(events))
    usual = forecast.prepare(state.snap, config="worlds.yaml")
    supplied = forecast.prepare(state.snap, config="worlds.yaml", schedule_events=events)
    assert usual.from_feed == supplied.from_feed and len(supplied.from_feed) == 2
    assert usual.ko_draw == supplied.ko_draw == state.ko_draw
    assert usual.bracket_source == supplied.bracket_source == "lolesports schedule"
    pd.testing.assert_frame_equal(forecast.simulate(usual, n=128, seed=51),
                                  forecast.simulate(supplied, n=128, seed=51), check_exact=True)

    def forbidden():
        raise AssertionError("Supplied events must never fetch the feed")

    monkeypatch.setattr(schedule, "worlds_events", forbidden)
    offline = forecast.prepare(state.snap, config="worlds.yaml", schedule_events=[])
    assert not offline.from_feed and offline.feed_error is None
