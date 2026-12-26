"""Offline interaction, feed, cache, and numerical-contract tests for live drafting."""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch
import uuid

import pandas as pd
import pytest
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def _temp(*a, **k):
    p = ROOT / ".tmp-test" / f"draft-test-{uuid.uuid4().hex}"
    p.mkdir(parents=True)
    return str(p)


with patch("tempfile.mkdtemp", _temp):
    from streamlit.testing.v1 import AppTest

from lolworlds.draft import app, ddragon, matches
from lolworlds.draft.board import board_html
from lolworlds.draft.engine import DraftEngine, LiveGame
from lolworlds.draft.estimates import EstimateJobs, cached_recommend, cached_win_prob, game_key, rollout_count
from lolworlds.draft.sequence import ORDER, ROLES

REAL_MATCH_CHOICES = matches.match_choices
REAL_LOAD_CATALOG = ddragon.load_catalog


@pytest.fixture
def fixture_catalog():
    return json.loads((ROOT / "tests/fixtures/ddragon.json").read_text(encoding="utf-8"))


@pytest.fixture
def draft_env(monkeypatch, fixture_catalog):
    st.cache_data.clear()
    st.cache_resource.clear()
    champions = [c["name"] for c in fixture_catalog["data"].values()][:35]
    e = SimpleNamespace(champions=champions, ctx={"names": {"a": "Alpha", "b": "Beta", "c": "Gamma"},
                                              "recent_worlds": [], "lineups": {"a": {}, "b": {}, "c": {}},
                                              "snapshot": uuid.uuid4().hex},
                        team_name=lambda t: {"a": "Alpha", "b": "Beta", "c": "Gamma"}[t],
                        elo_only=lambda g: .6, elo_logit_first=lambda g: 0.)

    def predict(g, top=15):
        legal = [c for c in champions if c not in g.actions and (not g.fearless or c not in g.series_used)]
        return pd.DataFrame({"champion": legal[:top], "p": [1/len(legal)] * min(top, len(legal))})

    e.next_action = Mock(side_effect=predict)
    e.win_prob = Mock(side_effect=lambda g, **k: {"p_first": .6 + len(g.actions) * .001, "se": .002})
    e.recommend = Mock(side_effect=lambda g, **k: predict(g, 8).assign(win_prob=.61, se=.003))
    jobs = EstimateJobs()
    monkeypatch.setattr(app, "engine", lambda: e)
    monkeypatch.setattr(app, "estimate_jobs", lambda *a: jobs)
    monkeypatch.setattr(app, "worlds_field", lambda *a: ["a", "b", "c"])
    monkeypatch.setattr(matches, "match_choices", lambda *a: [])
    yield e, jobs
    jobs.close()


def view():
    return AppTest.from_string("from lolworlds.draft.app import draft_page\ndraft_page()", default_timeout=10).run()


def chips(at):
    return [b for b in at.button if b.key and b.key.startswith("draft_chip_")]


def button(at, label):
    return next(b for b in at.button if b.label == label)


def settle(at, e, jobs):
    key = (f"{e.ctx['snapshot']}:{id(e)}", at.session_state["setup"],
           tuple(at.session_state["actions"]), rollout_count(len(at.session_state["actions"]), 48))
    job = jobs.jobs[key]
    job.wp.result(timeout=10)
    if job.rec is not None:
        job.rec.result(timeout=10)
    at.run()
    assert not at.exception


@pytest.mark.parametrize("mode", ["chips", "search", "mixed"])
def test_full_twenty_steps_in_one_interaction_each(draft_env, mode):
    e, jobs = draft_env
    at = view()
    assert not at.exception
    for step in range(20):
        before = list(at.session_state["actions"])
        if mode == "search" or (mode == "mixed" and step % 2):
            selected = at.selectbox(key="draft_search").options[-1]
            at.selectbox(key="draft_search").select(selected).run()
        else:
            assert len(chips(at)) == 10
            selected = chips(at)[0].key.removeprefix("draft_chip_")
            chips(at)[0].click().run()
        assert not at.exception
        assert at.session_state["actions"] == before + [selected]
        assert at.session_state["draft_search"] is None
        assert len(set(at.session_state["actions"])) == step + 1
        assert bool([b for b in at.button if b.label == "Skip ban"]) == (step < 19 and ORDER[step+1][1] == "ban")
    assert not chips(at)
    assert "Draft complete" in at.success[0].value
    # Undo remains available on the completed draft, then redo restores it.
    complete = list(at.session_state["actions"])
    button(at, "Undo").click().run()
    assert at.session_state["actions"] == complete[:-1]
    button(at, "Redo").click().run()
    assert at.session_state["actions"] == complete
    button(at, "Reset draft").click().run()
    assert at.session_state["actions"] == []
    assert button(at, "Undo").disabled


def test_revisited_states_do_not_recompute_and_history_follows_branch(draft_env):
    e, jobs = draft_env
    at = view()
    settle(at, e, jobs)
    assert e.win_prob.call_count == 1
    chips(at)[0].click().run()
    settle(at, e, jobs)
    path = list(at.session_state["actions"])
    assert e.win_prob.call_count == 2
    button(at, "Undo").click().run()
    button(at, "Redo").click().run()
    assert e.win_prob.call_count == 2
    assert at.session_state["actions"] == path
    assert len(at.session_state["wp_hist"]) == 2
    # Clearing just the future registry still reuses st.cache_data.
    jobs.jobs.clear()
    at.run()
    settle(at, e, jobs)
    assert e.win_prob.call_count == 2
    button(at, "Undo").click().run()
    chips(at)[1].click().run()
    assert not at.session_state["draft_redo"]


def test_slow_forecasts_do_not_block_board_or_next_prediction(draft_env):
    e, jobs = draft_env
    entered, release = Event(), Event()

    def slow(g, **kwargs):
        entered.set()
        assert release.wait(10)
        return {"p_first": .7, "se": .001}

    e.win_prob.side_effect = slow
    try:
        at = view()
        assert entered.wait(2)
        start = time.perf_counter()
        chips(at)[0].click().run()
        elapsed = time.perf_counter() - start
        assert not at.exception
        assert len(at.session_state["actions"]) == 1
        assert "Step 2/20" in at.subheader[0].value
        assert elapsed < 1.0  # Generous CI bound; measured real-engine latency is reported separately.
        assert not release.is_set()
        assert any("Draft estimate computing" in c.value for c in at.caption)
    finally:
        release.set()


def test_skip_undo_and_setup_change(draft_env):
    e, jobs = draft_env
    at = view()
    button(at, "Skip ban").click().run()
    assert at.session_state["actions"] == [None]
    button(at, "Undo").click().run()
    assert at.session_state["actions"] == []
    chips(at)[0].click().run()
    at.radio(key="draft_blue").set_value("b").run()
    assert at.session_state["actions"] == []
    assert not at.session_state["draft_redo"]


def test_ddragon_covers_every_engine_champion(fixture_catalog):
    e = DraftEngine()
    mapping = ddragon.champion_mapping(e.champions, fixture_catalog)
    assert set(mapping) == set(e.champions)
    expected = {"Wukong": "MonkeyKing", "Nunu & Willump": "Nunu", "Renata Glasc": "Renata",
                "K'Sante": "KSante", "Bel'Veth": "Belveth", "Kai'Sa": "Kaisa", "Cho'Gath": "Chogath"}
    assert {c: mapping[c] for c in expected} == expected
    names = ddragon.canonical_names(e.champions, fixture_catalog)
    for c in fixture_catalog["data"].values():
        assert names[ddragon.normalize(c["key"])] == c["name"]


def test_board_side_order_current_step_and_offline_tiles(fixture_catalog, monkeypatch):
    g = LiveGame("a", "b", "b", {}, actions=["Wukong", None])
    for mode in ("light", "dark"):
        monkeypatch.setenv("LOLWORLDS_THEME", mode)
        html = board_html(g, lambda t: {"a": "Alpha & Co", "b": "Beta"}[t], fixture_catalog)
        assert html.index("Beta <small>Blue") < html.index("Alpha &amp; Co <small>Red")
        assert html.count('aria-label=') == 20
        assert html.count('class="draft-slot active"') == 1
        assert "MonkeyKing.png" in html and "Skipped" in html
        offline = board_html(g, str, {})
        assert "Wukong" in offline and "background-image:" not in offline


def feed_event(champions):
    return {"startTime": "2026-10-31T12:00:00Z", "state": "inProgress", "league": {"slug": "worlds"},
            "match": {"id": "series", "strategy": {"count": 5}, "teams": [
                {"id": "1", "name": "Alpha", "result": {"gameWins": 1}},
                {"id": "2", "name": "Beta", "result": {"gameWins": 0}}],
                "games": [{"id": "earlier", "number": 1, "state": "completed"},
                          {"id": "current", "number": 2, "state": "inProgress",
                           "teams": [{"id": "2", "side": "blue"}, {"id": "1", "side": "red"}]}]}}


def test_match_first_and_auto_feed_locks_are_editable(draft_env, fixture_catalog, monkeypatch):
    e, jobs = draft_env
    from lolworlds import live, schedule, livestats
    event = feed_event(e.champions)
    monkeypatch.setattr(matches, "match_choices", REAL_MATCH_CHOICES)
    monkeypatch.setattr(live, "current_or_next_match", lambda *a: ("Alpha", "Beta", "live"))
    monkeypatch.setattr(schedule, "worlds_events", lambda: [event])
    calls = []
    def feed(url, *a, **k):
        calls.append(url)
        if "getEventDetails" in url:
            return {"data": {"event": event}}
        if "/window/earlier" in url:
            ids = [c["key"] for c in fixture_catalog["data"].values()][:10]
            return {"gameMetadata": {side: {"participantMetadata": [{"championId": c} for c in picks]}
                                     for side, picks in zip(("blueTeamMetadata", "redTeamMetadata"), (ids[:5], ids[5:]))}}
        return {}
    monkeypatch.setattr(livestats, "_get", feed)
    at = view()
    assert not at.exception
    assert at.selectbox(key="draft_match").value == "series"
    assert at.radio(key="draft_blue").value == "b"
    assert at.radio(key="draft_first").value == "b"
    assert at.number_input(key="draft_game_no").value == 2
    assert at.number_input(key="draft_wins1").value == 1
    assert set(at.multiselect(key="draft_locked").value) == set(e.champions[:10])
    assert any("lolesports livestats" in c.value for c in at.caption)
    count = len(calls)
    chips(at)[0].click().run()
    assert len(calls) == count  # No feed requests on a champion interaction.
    assert not set(e.champions[:10]) & set(at.selectbox(key="draft_search").options)
    at.multiselect(key="draft_locked").set_value(e.champions[:9]).run()
    assert set(at.multiselect(key="draft_locked").value) == set(e.champions[:9])


def test_chaincc_first_feed_fills_missing_games_and_stale_series_ignored(fixture_catalog, monkeypatch):
    champions = [c["name"] for c in fixture_catalog["data"].values()]
    actions = [champions[i] if kind == "pick" else champions[30+i] for i, (_, kind, _) in enumerate(ORDER)]
    row = dict(first="a", second="b", date="2026-10-31 12:30:00", series=["series"], game_in_series=1, actions=actions)
    details = {"match": {"games": [{"id": "g1", "number": 1}, {"id": "g2", "number": 2}]}}
    calls = []
    def metadata(gid):
        calls.append(gid)
        return {side: {"participantMetadata": [{"championId": c} for c in names]}
                for side, names in zip(("blueTeamMetadata", "redTeamMetadata"), (champions[50:55], champions[55:60]))}
    monkeypatch.setattr(matches, "game_metadata", metadata)
    used, source = matches.fearless_locks([row], "a", "b", 3, champions, fixture_catalog,
                                        details=details, start="2026-10-31T12:00:00Z")
    assert calls == ["g2"]
    assert "ChainCC" in source and "livestats" in source and "2/2" in source
    assert set(champions[50:60]) <= set(used)
    old = dict(row, date="2026-10-01 12:00:00")
    used, source = matches.fearless_locks([old], "a", "b", 2, champions, fixture_catalog,
                                        start="2026-10-31T12:00:00Z")
    assert used == [] and "Missing games 1" in source


def test_cached_wrappers_preserve_real_engine_numbers():
    e = DraftEngine()
    prior = e.ctx["recent_worlds"][-1]
    g = LiveGame(prior["first"], prior["second"], prior["blue"],
                 {t: e.ctx["lineups"].get(t, {}) for t in (prior["first"], prior["second"])})
    for step in (0, 12, 20):
        g.actions = prior["actions"][:step]
        expected = e.win_prob(g, n=8)
        assert cached_win_prob(f"numeric-{id(e)}", game_key(g), tuple(g.actions), 8, e) == expected
    g.actions = prior["actions"][:18]
    pd.testing.assert_frame_equal(cached_recommend(f"numeric-{id(e)}", game_key(g), tuple(g.actions), 8, 8, e),
                                  e.recommend(g, k=8, n=8), check_exact=True)


def test_cache_separates_lineups_locks_side_and_rollouts(draft_env):
    e, _ = draft_env
    g = LiveGame("a", "b", "a", {"a": {r: "player" for r in ROLES}})
    token = uuid.uuid4().hex
    variants = [g, copy.deepcopy(g), copy.deepcopy(g), copy.deepcopy(g)]
    variants[1].players["a"]["top"] = "substitute"
    variants[2].series_used = [e.champions[-1]]
    variants[3].blue = "b"
    for variant in variants:
        cached_win_prob(token, game_key(variant), (), 8, e)
    cached_win_prob(token, game_key(g), (), 16, e)
    assert e.win_prob.call_count == 5
    cached_win_prob(token, game_key(g), (), 8, e)
    assert e.win_prob.call_count == 5


def test_ddragon_refreshes_latest_and_falls_back_to_disk(fixture_catalog, tmp_path, monkeypatch):
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        value = [fixture_catalog["version"], "old"] if url.endswith("versions.json") else fixture_catalog
        return io.BytesIO(json.dumps(value).encode())
    monkeypatch.setattr("urllib.request.urlopen", get)
    path = tmp_path / "ddragon/champion.json"
    saved = REAL_LOAD_CATALOG(path)
    assert saved == fixture_catalog
    assert len(calls) == 2
    assert f"/cdn/{fixture_catalog['version']}/data/en_US/champion.json" in calls[1]
    assert REAL_LOAD_CATALOG(path) == fixture_catalog and len(calls) == 2
    monkeypatch.setattr("urllib.request.urlopen", Mock(side_effect=OSError("offline")))
    assert REAL_LOAD_CATALOG(path, refresh=True) == fixture_catalog
    assert REAL_LOAD_CATALOG(tmp_path / "missing.json") == {}


def test_obsolete_jobs_are_cancelled_without_a_backlog(draft_env):
    e, jobs = draft_env
    entered, release = Event(), Event()
    g = LiveGame("a", "b", "a", {})
    token = uuid.uuid4().hex
    def slow(game, **kwargs):
        if not game.actions:
            entered.set()
            assert release.wait(10)
        return {"p_first": .6, "se": 0.}
    e.win_prob.side_effect = slow
    try:
        first = jobs.request(token, game_key(g), (), 8, e, "session")
        assert entered.wait(2)
        obsolete = jobs.request(token, game_key(g), (e.champions[0],), 8, e, "session")
        latest = jobs.request(token, game_key(g), (e.champions[1],), 8, e, "session")
        assert obsolete.wp.cancelled() and obsolete.rec.cancelled()
        assert first.rec.cancelled()
    finally:
        release.set()
    latest.wp.result(timeout=10)
    latest.rec.result(timeout=10)
    assert e.win_prob.call_count == 2


def test_manual_checkin_is_lazy_and_live_link_is_present(draft_env, monkeypatch):
    model = Mock(return_value=(None, None))
    monkeypatch.setattr(app, "ingame_model", model)
    monkeypatch.setattr(app.ingame, "predict", lambda *a: [.7])
    at = view()
    assert model.call_count == 0
    assert any("?page=live-game" in m.value for m in at.markdown)
    button(at, "Calculate manual check-in").click().run()
    assert not at.exception
    assert model.call_count == 1
    assert any(m.value == "70.0%" for m in at.metric)


def test_authoritative_metadata_sides_and_explicit_first_pick(fixture_catalog, monkeypatch):
    choice = {"a": "a", "b": "b", "game": 2, "best_of": 5}
    event = feed_event([])
    event["match"]["games"][1]["teams"][0]["firstPick"] = True
    monkeypatch.setattr(matches, "game_metadata", lambda *a: {"blueTeamMetadata": {"esportsTeamId": "1"}})
    number, blue, first, known = matches.feed_defaults(choice, (("a", "Alpha"), ("b", "Beta")), event)
    assert (number, blue, first, known) == (2, "a", "b", True)
