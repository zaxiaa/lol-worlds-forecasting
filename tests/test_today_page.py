"""Streamlit AppTest tests for the Today landing page."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch
import uuid

import pandas as pd
import pytest


def _streamlit_temp(*args, **kwargs):
    # TemporaryDirectory Windows mode=0700 excludes the sandbox SID.
    path = Path(__file__).resolve().parents[1] / ".tmp-test" / f"streamlit-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


with patch("tempfile.mkdtemp", _streamlit_temp):
    from streamlit.testing.v1 import AppTest

from lolworlds import live, prereg, schedule

ROOT = Path(__file__).resolve().parents[1]
APP_PY = ROOT / "src" / "lolworlds" / "app.py"


SAMPLE_SCHEDULE_EVENTS = [
    {
        "type": "match",
        "state": "unstarted",
        "startTime": "2026-11-03T22:00:00Z",
        "blockName": "Swiss",
        "match": {
            "teams": [{"name": "Gen.G"}, {"name": "T1"}],
            "strategy": {"count": 3},
        },
    },
    {
        "type": "match",
        "state": "inProgress",
        "startTime": "2026-11-04T12:00:00Z",
        "blockName": "Quarterfinals",
        "match": {
            "teams": [{"name": "Bilibili Gaming"}, {"name": "Hanwha Life Esports"}],
            "strategy": {"count": 5},
        },
    },
]

SAMPLE_UPCOMING_ODDS = pd.DataFrame([
    {
        "team_a": "Gen.G",
        "team_b": "T1",
        "start": pd.Timestamp("2026-11-03 22:00:00"),
        "p_model": 0.65,
        "p_polymarket": 0.60,
        "p_kalshi": 0.58,
    },
    {
        "team_a": "Hanwha Life Esports",
        "team_b": "Bilibili Gaming",
        "start": pd.Timestamp("2026-11-04 12:00:00"),
        "p_model": 0.55,
        "p_polymarket": 0.52,
        "p_kalshi": None,
    },
])


@pytest.fixture(autouse=True)
def clear_caches():
    import streamlit as st
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def test_today_page_renders_offline_without_exception():
    at = AppTest.from_file(APP_PY, default_timeout=20)
    at.query_params["page"] = "today"
    at.run()
    assert not at.exception
    assert at.title[0].value == "Today"
    # Offline with no network and empty schedule stubs:
    assert any("No game live" in m.value for m in at.markdown)
    assert any("odds unavailable" in c.value for c in at.caption)


def test_today_page_is_default_page():
    at = AppTest.from_file(APP_PY, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Today"


def test_today_page_with_live_match_and_odds_fixtures(monkeypatch):
    monkeypatch.setattr(live, "current_or_next_match", lambda *a, **k: ("Gen.G", "T1", "live"))
    monkeypatch.setattr(schedule, "worlds_events", lambda *a, **k: list(SAMPLE_SCHEDULE_EVENTS))
    monkeypatch.setattr(prereg, "upcoming", lambda *a, **k: SAMPLE_UPCOMING_ODDS.copy())

    at = AppTest.from_file(APP_PY, default_timeout=20)
    at.query_params["page"] = "today"
    at.run()

    assert not at.exception
    # Live match displayed
    assert any("Gen.G vs T1" in m.value for m in at.markdown)
    # Page link to live game
    assert any(p.page == "live-game" for p in at.page_link)
    # Series displayed
    assert any("Tue Nov 3 Â· 22:00 UTC" in c.value for c in at.caption)
    assert any("Bilibili Gaming vs Hanwha Life Esports" in m.value for m in at.markdown)
    # Plain text percentages displayed
    assert any("Model 65% Â· Polymarket 60% Â· Kalshi 58%" in m.value for m in at.markdown)


def test_today_page_with_next_match_and_odds_failure(monkeypatch):
    monkeypatch.setattr(live, "current_or_next_match", lambda *a, **k: ("Dplus Kia", "Top Esports", "next"))
    monkeypatch.setattr(schedule, "worlds_events", lambda *a, **k: list(SAMPLE_SCHEDULE_EVENTS))

    def _failing_odds(*a, **k):
        raise RuntimeError("Model fitting failed")

    monkeypatch.setattr(prereg, "upcoming", _failing_odds)

    at = AppTest.from_file(APP_PY, default_timeout=20)
    at.query_params["page"] = "today"
    at.run()

    assert not at.exception
    assert any("No game live" in m.value for m in at.markdown)
    assert any("Next match: Dplus Kia vs Top Esports" in c.value for c in at.caption)
    # When odds fail, "odds unavailable" is rendered instead of crashing
    assert any("odds unavailable" in m.value for m in at.markdown)


@pytest.mark.parametrize("page", [
    "forecast",
    "model-quality",
    "backtests",
    "regions",
    "draft-assistant",
    "live-game",
    "markets",
])
def test_other_pages_still_render(page):
    at = AppTest.from_file(APP_PY, default_timeout=30)
    at.query_params["page"] = page
    at.run()
    assert not at.exception, f"Page {page} raised: {[e.value for e in at.exception]}"
