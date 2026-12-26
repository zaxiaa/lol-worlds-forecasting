"""Streamlit AppTest smoke tests for the unified app and individual pages."""
from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace
import uuid
from unittest.mock import patch

import pandas as pd
import pytest

def _streamlit_temp(*args, **kwargs):
    # TemporaryDirectory's Windows mode=0700 excludes the sandbox SID.
    path = Path(__file__).resolve().parents[1] / ".tmp-test" / f"streamlit-{uuid.uuid4().hex}"
    path.mkdir(parents=True)
    return str(path)


with patch("tempfile.mkdtemp", _streamlit_temp):
    from streamlit.testing.v1 import AppTest

from lolworlds import cli, data, live, livestats, prereg

ROOT = Path(__file__).resolve().parents[1]
APP_PY = ROOT / "src" / "lolworlds" / "app.py"
DASHBOARD_PY = ROOT / "src" / "lolworlds" / "dashboard.py"
DRAFT_APP_PY = ROOT / "src" / "lolworlds" / "draft" / "app.py"
LIVE_APP_PY = ROOT / "src" / "lolworlds" / "live_app.py"


SAMPLE_MARKETS = pd.DataFrame([
    {
        "source": "polymarket",
        "team1": "Bilibili Gaming",
        "team2": "Hanwha Life Esports",
        "start": pd.Timestamp("2026-11-03 12:00:00"),
        "best_of": 3,
        "p1": 0.445,
        "volume": 120000.0,
    },
    {
        "source": "kalshi",
        "team1": "Bilibili Gaming",
        "team2": "Hanwha Life Esports",
        "start": pd.Timestamp("2026-11-03 12:00:00"),
        "best_of": None,
        "p1": 0.405,
        "volume": 50000.0,
    },
    {
        "source": "polymarket",
        "team1": "Karmine Corp",
        "team2": "Movistar KOI",
        "start": pd.Timestamp("2026-11-03 16:00:00"),
        "best_of": 3,
        "p1": 0.565,
        "volume": 60000.0,
    },
    {
        "source": "polymarket",
        "team1": "Team Liquid Alienware",
        "team2": "Dignitas",
        "start": pd.Timestamp("2026-11-03 18:00:00"),
        "best_of": 3,
        "p1": 0.650,
        "volume": 75000.0,
    },
    {
        "source": "kalshi",
        "team1": "Team Liquid Alienware",
        "team2": "Dignitas",
        "start": pd.Timestamp("2026-11-03 18:00:00"),
        "best_of": None,
        "p1": 0.620,
        "volume": 30000.0,
    },
])


@pytest.fixture(autouse=True)
def offline_markets(monkeypatch):
    """Ensure all market requests use offline sample data by default and never touch network."""
    import streamlit as st
    st.cache_data.clear()
    st.cache_resource.clear()
    monkeypatch.setattr("sys.argv", ["app.py"])
    monkeypatch.setattr(prereg, "current_markets", lambda *a, **k: SAMPLE_MARKETS.copy())
    monkeypatch.setattr(live, "current_or_next_match", lambda *a, **k: None)
    monkeypatch.setattr(livestats, "_get", lambda *a, **k: {"data": {"schedule": {"events": []}}})
    upcoming = prereg.upcoming
    monkeypatch.setattr(prereg, "upcoming", lambda **kwargs: upcoming(
        now=dt.datetime(2026, 10, 31, tzinfo=dt.timezone.utc), **kwargs))


@pytest.fixture(autouse=True)
def fitted_market_model(monkeypatch):
    """Exercise upcoming's real probability calculation without fitting historical data."""
    names = ["Bilibili Gaming", "Hanwha Life Esports", "Karmine Corp", "Movistar KOI"]
    games = pd.DataFrame([
        {"date": pd.Timestamp("2026-10-01"), "team_id_b": a, "team_name_b": a,
         "team_id_r": b, "team_name_r": b} for a, b in zip(names[::2], names[1::2])
    ])
    model = SimpleNamespace(params=SimpleNamespace(side=0), calib=(0., 1.), strength=lambda tid: 0.)
    calls = []

    def fit(snapshot, **kwargs):
        calls.append(snapshot)
        return model, games, {"extra_sd": 0.}, None

    monkeypatch.setattr(cli, "fit_model", fit)
    return calls


def test_market_fit_reused_after_prices_refresh_and_invalidated_by_snapshot(monkeypatch, fitted_market_model):
    import streamlit as st
    snapshot = [Path("snapshot-one")]
    monkeypatch.setattr(data, "latest_snapshot", lambda: snapshot[0])
    at = AppTest.from_file(APP_PY, default_timeout=10)
    at.query_params["page"] = "markets"
    at.run()
    assert not at.exception
    assert fitted_market_model == [snapshot[0]]
    st.cache_data.clear()  # simulate expiry of the 60-second market cache
    at.run()
    assert not at.exception
    assert fitted_market_model == [snapshot[0]]
    snapshot[0] = Path("snapshot-two")
    at.run()  # snapshot must also be part of the rows cache key
    assert not at.exception
    assert fitted_market_model == [Path("snapshot-one"), Path("snapshot-two")]


@pytest.mark.parametrize("app_path", [APP_PY, LIVE_APP_PY])
@pytest.mark.parametrize("explicit", [False, True])
def test_live_explicit_options_override_session_and_query(monkeypatch, app_path, explicit):
    monkeypatch.setattr("sys.argv", ["app.py", *(["--league", "worlds", "--feed-delay", "120"] if explicit else [])])
    at = AppTest.from_file(app_path)
    at.query_params.update(page="live", league="lck", feed_delay="30")
    at.session_state["live_league"] = "lec"
    at.session_state["live_feed_delay"] = 90
    at.run()
    assert not at.exception
    assert at.sidebar.text_input[0].value == ("worlds" if explicit else "lec")
    assert at.sidebar.number_input[0].value == (120 if explicit else 90)


@pytest.mark.parametrize("query,title", [("MODEL_quality", "Model quality"), ("unknown", "Worlds 2026 forecast")])
def test_page_query_aliases_and_fallback_override_cli(monkeypatch, query, title):
    monkeypatch.setattr("sys.argv", ["app.py", "--page", "markets"])
    at = AppTest.from_file(APP_PY, default_timeout=15)
    at.query_params["page"] = query
    at.run()
    assert not at.exception
    assert at.title[0].value == title


@pytest.mark.parametrize("app_path", [APP_PY, LIVE_APP_PY])
def test_live_query_delay_and_invalid_number(monkeypatch, app_path):
    at = AppTest.from_file(app_path)
    at.query_params.update(page="live", feed_delay="120")
    at.run()
    assert not at.exception
    assert at.sidebar.number_input[0].value == 120
    at.query_params["feed_delay"] = "bad"
    at.run()
    assert not at.exception
    assert at.warning


def test_live_market_is_for_matching_series_time_and_orientation(monkeypatch):
    from lolworlds.live_app import cached_series_market
    start = dt.datetime(2026, 10, 31, 12, tzinfo=dt.timezone.utc)
    calls = []
    markets = pd.DataFrame([
        {"source": "polymarket", "team1": "BLG", "team2": "HLE", "p1": .9,
         "start": pd.Timestamp("2026-11-02 12:00"), "volume": 10.},
        {"source": "polymarket", "team1": "HLE", "team2": "BLG", "p1": None,
         "start": pd.Timestamp("2026-10-31 12:00"), "volume": 10.},
        {"source": "polymarket", "team1": "HLE", "team2": "BLG", "p1": .6,
         "start": pd.Timestamp("2026-10-31 12:30"), "volume": 20.},
    ])

    def fetch(*args, **kwargs):
        calls.append(kwargs)
        return markets

    monkeypatch.setattr(prereg, "current_markets", fetch)
    result = cached_series_market("Bilibili Gaming", "Hanwha Life Esports", start)
    assert result["polymarket"]["price"] == pytest.approx(.4)
    # A Bo5 can still be in progress more than an hour after its scheduled start.
    assert calls[0]["now"] <= start - dt.timedelta(hours=7)
    assert cached_series_market("Bilibili Gaming", "Hanwha Life Esports", start - dt.timedelta(days=2)) == {}


def test_replay_does_not_compare_historical_model_to_current_market(monkeypatch):
    monkeypatch.setattr("sys.argv", ["app.py", "--replay", "113470687277255856"])
    calls = []
    monkeypatch.setattr(prereg, "current_markets", lambda *a, **k: calls.append(k) or SAMPLE_MARKETS.copy())
    at = AppTest.from_file(APP_PY, default_timeout=15)
    at.query_params["page"] = "live"
    at.run()
    assert not at.exception
    assert calls == []
    assert any("wins series" in m.label for m in at.metric)


@pytest.mark.parametrize("page", [
    "forecast",
    "model-quality",
    "backtests",
    "regions",
    "draft-assistant",
    "live-game",
    "markets",
])
def test_unified_app_page_renders_without_exception(page, monkeypatch):
    import streamlit as st
    calls = []
    configure = st.set_page_config

    def record_config(*args, **kwargs):
        calls.append(kwargs)
        return configure(*args, **kwargs)

    monkeypatch.setattr(st, "set_page_config", record_config)
    at = AppTest.from_file(APP_PY, default_timeout=30)
    at.query_params["page"] = page
    at.run()
    assert not at.exception, f"Page {page} raised: {[e.value for e in at.exception]}"
    assert len(calls) == 1


def test_markets_page_with_markets():
    at = AppTest.from_file(APP_PY, default_timeout=30)
    at.query_params["page"] = "markets"
    at.run()
    assert not at.exception
    # Check that betting advice disclaimer is present
    captions = [c.value for c in at.caption]
    assert any("not as betting advice" in c or "not betting advice" in c for c in captions)
    # Check dataframe is rendered
    assert len(at.dataframe) >= 1


def test_markets_page_offline_degrades_gracefully(monkeypatch):
    import streamlit as st
    monkeypatch.setattr(prereg, "current_markets", lambda *a, **k: pd.DataFrame(
        columns=["source", "team1", "team2", "start", "best_of", "p1", "volume"]
    ))
    st.cache_data.clear()
    at = AppTest.from_file(APP_PY, default_timeout=30)
    at.query_params["page"] = "markets"
    at.run()
    assert not at.exception
    infos = [i.value for i in at.info]
    assert any("offline" in i.lower() or "no open prediction markets" in i.lower() for i in infos)


def test_markets_page_shows_scoring_report_if_present(monkeypatch, tmp_path):
    monkeypatch.setattr(prereg, "ROOT", tmp_path)
    report_file = prereg.ROOT / "reports" / "prereg_worlds2026.md"
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text("# Test Scoring Report\nSample content.", encoding="utf-8")
    at = AppTest.from_file(APP_PY, default_timeout=30)
    at.query_params["page"] = "markets"
    at.run()
    assert not at.exception
    markdowns = [m.value for m in at.markdown]
    assert any("Test Scoring Report" in m for m in markdowns)


def test_markets_missing_snapshot_still_renders_log(monkeypatch, tmp_path):
    def missing():
        raise FileNotFoundError("No snapshot")

    monkeypatch.setattr(data, "latest_snapshot", missing)
    monkeypatch.setattr(prereg, "LOG", tmp_path / "log.csv")
    pd.DataFrame([{c: "test" for c in prereg.COLUMNS}]).to_csv(prereg.LOG, index=False)
    at = AppTest.from_file(APP_PY)
    at.query_params["page"] = "markets"
    at.run()
    assert not at.exception
    assert len(at.dataframe) == 1


def test_markets_log_timestamps_are_labelled_utc(monkeypatch, tmp_path):
    monkeypatch.setattr(prereg, "LOG", tmp_path / "log.csv")
    pd.DataFrame([{c: "test" for c in prereg.COLUMNS}]).to_csv(prereg.LOG, index=False)
    at = AppTest.from_file(APP_PY)
    at.query_params["page"] = "markets"
    at.run()
    assert not at.exception
    assert any("logged_at" in c.value and "UTC" in c.value for c in at.caption)


def series_view():
    return AppTest.from_string('''
import datetime as dt
from types import SimpleNamespace
import pandas as pd
from lolworlds.chart_theme import TOKENS
from lolworlds.live import Match, RatingPrior, series_probability
from lolworlds.live_app import render
match = Match("live", "Worlds", "TL", "DIG", "123", 2, 5, 1, 0,
              "inProgress", dt.datetime(2026, 11, 3, 18, tzinfo=dt.timezone.utc), True)
pipeline = SimpleNamespace(history=pd.DataFrame(), probability=.7, state="in_game")
p = series_probability(match, RatingPrior(0., .6), pipeline)
render(pipeline, match.blue, match.red, p, match, TOKENS["light"])
''').run()


def test_live_page_with_market_prices():
    at = series_view()
    assert not at.exception
    from lolworlds.series import p_series_state
    expected = p_series_state(.6, 1, 0, 5, p_current=.7)
    model = [m for m in at.metric if m.label == "Model"]
    assert [m.value for m in model] == [f"{expected:.1%}", f"{1 - expected:.1%}"]
    poly = [m for m in at.metric if m.label == "Polymarket"]
    assert [m.value for m in poly] == ["65.0%", "35.0%"]
    assert [m.delta for m in poly] == [f"{expected - .65:+.1%} gap", f"{.65 - expected:+.1%} gap"]
    assert any("betting advice" in c.value for c in at.caption)


@pytest.fixture
def replay_environment(monkeypatch):
    from lolworlds import live_app
    clock = [0.]
    created = []

    class Replay:
        def __init__(self, game_id, *args):
            created.append(self)
            self.game_id, self.blue, self.red, self.number = game_id, "TL", "DIG", 1
            self.frames = pd.DataFrame({"minute": [0.]})
            self.prior = live.RatingPrior(0., .5)
            self.pipeline = SimpleNamespace(history=pd.DataFrame(), probability=.5, state="in_game")
            self.complete = False

        def advance(self, minute):
            self.minute = minute

    monkeypatch.setattr(live_app, "Replay", Replay)
    monkeypatch.setattr(live_app, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    return clock, created


def test_replay_speed_changes_preserve_position(monkeypatch, replay_environment):
    clock, created = replay_environment
    monkeypatch.setattr("sys.argv", ["app.py", "--replay", "123"])
    at = AppTest.from_file(APP_PY)
    at.query_params["page"] = "live"
    at.run()
    clock[0] = 2.
    at.run()
    assert created[0].minute == 2.
    at.sidebar.number_input[0].set_value(120.).run()
    assert not at.exception
    assert len(created) == 1
    assert created[0].minute == 2.
    clock[0] = 3.
    at.run()
    assert created[0].minute == 4.


def test_switching_live_and_replay_does_not_advance_inactive_replay(replay_environment):
    clock, created = replay_environment
    at = AppTest.from_file(APP_PY)
    at.query_params.update(page="live", replay="123")
    at.run()
    clock[0] = 2.
    at.run()
    assert created[0].minute == 2.
    at.radio(key="live_mode_choice").set_value("Live").run()  # switch to live
    assert not at.exception
    assert at.sidebar.text_input
    clock[0] = 100.
    at.radio(key="live_mode_choice").set_value("Replay a recent game").run()  # resumes the same game
    assert not at.exception
    assert not at.exception
    assert len(created) == 1
    assert created[0].minute == 2.
    at.query_params["replay"] = "456"
    at.run()
    assert not at.exception
    assert len(created) == 2
    assert created[1].minute == 0.


def test_replay_controls_and_clock_survive_page_navigation(monkeypatch, replay_environment):
    clock, created = replay_environment
    monkeypatch.setattr("sys.argv", ["app.py", "--replay", "123"])
    at = AppTest.from_string(f'''
import runpy
import streamlit as st
app = runpy.run_path({str(APP_PY)!r})
if st.button("Review markets"):
    st.switch_page(app["pages_by_slug"]["markets"])
if st.button("Review live"):
    st.switch_page(app["pages_by_slug"]["live-game"])
''', default_timeout=15)
    at.query_params["page"] = "live"
    at.run()
    at.sidebar.number_input[0].set_value(120.).run()
    at.sidebar.selectbox[0].set_value(3).run()
    at.sidebar.number_input[1].set_value(1).run()
    clock[0] = 2.
    next(b for b in at.button if b.label == "Review markets").click().run()
    minute = created[0].minute
    clock[0] = 100.
    next(b for b in at.button if b.label == "Review live").click().run()
    assert not at.exception
    assert created[0].minute == minute
    assert at.sidebar.number_input[0].value == 120.
    assert at.sidebar.selectbox[0].value == 3
    assert at.sidebar.number_input[1].value == 1


@pytest.fixture
def draft_engine_stub(monkeypatch):
    """State tests do not need expensive draft rollouts."""
    from lolworlds.draft import app as draft
    names = dict(enumerate(["Gen.G", "T1", "Dplus Kia", "Bilibili Gaming", "G2 Esports"]))
    champions = [f"Champion {i}" for i in range(25)]
    engine = SimpleNamespace(
        ctx={"names": names, "recent_worlds": [], "lineups": dict.fromkeys(names, {}), "snapshot": "test"},
        champions=champions, team_name=lambda t: names.get(t, t),
        win_prob=lambda *a, **k: {"p_first": .6, "se": 0.}, elo_only=lambda *a: .6,
        elo_logit_first=lambda *a: 0.,
        next_action=lambda game, **k: pd.DataFrame({"champion": [c for c in champions if c not in game.actions],
                                                   "p": .04}),
        recommend=lambda *a, **k: pd.DataFrame({"champion": champions[:8], "win_prob": .6, "p": .04}),
    )
    monkeypatch.setattr(draft, "engine", lambda: engine)
    monkeypatch.setattr(draft, "ingame_model", lambda: (None, None))
    monkeypatch.setattr(draft.ingame, "predict", lambda *a: [.6])
    return engine


def test_draft_manual_teams_survive_live_default_refresh(monkeypatch, draft_engine_stub):
    from lolworlds.draft import app as draft
    from lolworlds.draft import matches
    monkeypatch.setattr(matches, "match_choices", lambda *a: [])
    at = AppTest.from_file(APP_PY, default_timeout=20)
    at.query_params["page"] = "draft"
    at.run()
    assert not at.exception
    team1 = next(s for s in at.selectbox if s.label == "Team 1")
    selected = team1.options[2]
    team1.select_index(2).run()
    assert not at.exception
    next(b for b in at.button if b.key and b.key.startswith("draft_chip_")).click().run()
    actions = list(at.session_state["actions"])
    pool = draft.worlds_field(tuple(sorted(draft.engine().ctx["names"].items())))
    monkeypatch.setattr(matches, "match_choices", lambda *a: [{"id": "new", "a": pool[3], "b": pool[4], "label": "Next match"}])
    at.run()
    assert not at.exception
    assert next(s for s in at.selectbox if s.label == "Team 1").options[2] == selected
    assert next(s for s in at.selectbox if s.label == "Team 1").value == pool[2]
    assert at.session_state["actions"] == actions


def test_unified_navigation_preserves_draft_setup_and_actions(draft_engine_stub):
    at = AppTest.from_string(f'''
import runpy
import streamlit as st
app = runpy.run_path({str(APP_PY)!r})
if st.button("Review live"):
    st.switch_page(app["pages_by_slug"]["live-game"])
if st.button("Review draft"):
    st.switch_page(app["pages_by_slug"]["draft-assistant"])
''', default_timeout=20)
    at.query_params["page"] = "draft"
    at.run()
    next(s for s in at.selectbox if s.label == "Team 1").select_index(2).run()
    next(b for b in at.button if b.key and b.key.startswith("draft_chip_")).click().run()
    setup, actions = at.session_state["setup"], list(at.session_state["actions"])
    next(b for b in at.button if b.label == "Review live").click().run()
    assert not at.exception
    assert at.title[0].value == "Live game tracker"
    next(b for b in at.button if b.label == "Review draft").click().run()
    assert not at.exception
    assert at.session_state["setup"] == setup
    assert at.session_state["actions"] == actions


def test_live_controls_survive_visiting_another_page():
    at = AppTest.from_string(f'''
import runpy
import streamlit as st
app = runpy.run_path({str(APP_PY)!r})
if st.button("Review markets"):
    st.switch_page(app["pages_by_slug"]["markets"])
if st.button("Review live"):
    st.switch_page(app["pages_by_slug"]["live-game"])
''', default_timeout=15)
    at.query_params["page"] = "live"
    at.run()
    at.sidebar.text_input[0].set_value("worlds").run()
    at.sidebar.number_input[0].set_value(120).run()
    tracker = at.session_state["tracker"]
    next(b for b in at.button if b.label == "Review markets").click().run()
    assert not at.exception
    next(b for b in at.button if b.label == "Review live").click().run()
    assert not at.exception
    assert at.sidebar.text_input[0].value == "worlds"
    assert at.sidebar.number_input[0].value == 120
    assert at.session_state["tracker"] is tracker


@pytest.mark.parametrize("state", ["empty", "offline", "unpriced"])
def test_live_page_without_markets_degrades_gracefully(monkeypatch, state):
    def markets(*args, **kwargs):
        if state == "offline":
            raise OSError("offline")
        if state == "empty":
            return SAMPLE_MARKETS.iloc[:0]
        return SAMPLE_MARKETS.assign(p1=None)

    monkeypatch.setattr(prereg, "current_markets", markets)
    at = series_view()
    assert not at.exception
    assert any("wins series" in m.label for m in at.metric)
    assert not any(m.label in {"Polymarket", "Kalshi"} for m in at.metric)


@pytest.mark.parametrize("options,script,tail", [
    (["dashboard"], DASHBOARD_PY, []),
    (["draft-app"], DRAFT_APP_PY, []),
    (["app", "--page", "live-game", "--league", "worlds", "--port", "8509"], APP_PY,
     ["--", "--page", "live-game", "--league", "worlds"]),
    (["live", "--league", "worlds"], LIVE_APP_PY,
     ["--", "--speed", "60.0", "--feed-delay", "60", "--league", "worlds"]),
    (["live", "--replay", "123", "--speed", "120", "--feed-delay", "90"], LIVE_APP_PY,
     ["--", "--speed", "120.0", "--feed-delay", "90", "--replay", "123"]),
])
def test_app_and_legacy_launchers(monkeypatch, options, script, tail):
    import subprocess
    import sys
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append(command))
    monkeypatch.setattr(sys, "argv", ["lolworlds", *options])
    cli.main()
    assert len(calls) == 1
    command = calls[0]
    assert command[:5] == [sys.executable, "-m", "streamlit", "run", str(script)]
    assert command[5:7] == ["--server.headless", "true"]
    if tail:
        assert command[-len(tail):] == tail
        expected_port = "8509" if options[0] == "app" else "8501"
        assert command[7:9] == ["--server.port", expected_port]


def test_standalone_dashboard():
    at = AppTest.from_file(DASHBOARD_PY, default_timeout=30).run()
    assert not at.exception


def test_standalone_draft_app():
    at = AppTest.from_file(DRAFT_APP_PY, default_timeout=30).run()
    assert not at.exception


def test_standalone_live_app():
    at = AppTest.from_file(LIVE_APP_PY, default_timeout=30).run()
    assert not at.exception


def test_log_history_orients_reversed_rows_to_one_team():
    from lolworlds.markets_page import log_history
    log = pd.DataFrame([
        {"logged_at": "2026-10-31 10:00", "start": "2026-10-31 23:00", "team_a": "Bilibili Gaming",
         "team_b": "Hanwha Life Esports", "p_model": 0.37, "p_polymarket": 0.45, "p_kalshi": None},
        {"logged_at": "2026-10-31 20:00", "start": "2026-11-01 01:00", "team_a": "Hanwha Life Esports",
         "team_b": "Bilibili Gaming", "p_model": 0.63, "p_polymarket": 0.56, "p_kalshi": 0.58}])
    h = log_history(log)
    assert h.series.nunique() == 1 and set(h.team) == {"Bilibili Gaming"}
    pm = h[h.forecaster == "Polymarket"].sort_values("logged_at").probability.round(3).tolist()
    assert pm == [0.45, 0.44]
