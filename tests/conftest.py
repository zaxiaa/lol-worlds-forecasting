"""Temporary test files inherit workspace ACLs in the Windows sandbox."""
import shutil
import uuid
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def offline_network(monkeypatch):
    """The suite is offline, including standalone draft/live AppTests."""
    import urllib.request
    import socket
    from lolworlds import livestats

    def forbidden(*args, **kwargs):
        raise AssertionError("Network is forbidden in tests; stub the feed or market call")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    # Also block the Hub's HTTP client and future transports. Streamlit's
    # Windows asyncio event loop needs a loopback socket pair for its wakeup pipe.
    for method in ("connect", "connect_ex"):
        original = getattr(socket.socket, method)

        def local_connect(sock, address, _original=original):
            if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1", "localhost"}:
                return _original(sock, address)
            return forbidden()

        monkeypatch.setattr(socket.socket, method, local_connect)
    original_resolve = socket.getaddrinfo

    def local_resolve(host, *args, **kwargs):
        if host in {None, "127.0.0.1", "::1", "localhost"}:
            return original_resolve(host, *args, **kwargs)
        return forbidden()

    monkeypatch.setattr(socket, "getaddrinfo", local_resolve)
    monkeypatch.setattr(livestats, "_get", lambda *a, **k: None)
    # AppTests use the checked-in Riot identity fixture, never the local disk cache.
    import json
    from lolworlds.draft import ddragon
    catalog = json.loads((Path(__file__).parent / "fixtures/ddragon.json").read_text(encoding="utf-8"))
    monkeypatch.setattr(ddragon, "load_catalog", lambda *a, **k: catalog)


@pytest.fixture
def tmp_path():
    # Python's Windows mode=0700 temp directories exclude the sandbox SID.
    # Match the inherited-ACL pattern used by the app/replay tests.
    base = Path(__file__).resolve().parents[1] / ".tmp-test"
    base.mkdir(exist_ok=True)
    path = base / f"pytest-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        assert path.resolve().parent == base.resolve()
        shutil.rmtree(path)


_LOCAL_DATA_TESTS = {
    "tests/test_app.py": {
        "test_live_explicit_options_override_session_and_query",
        "test_page_query_aliases_and_fallback_override_cli",
        "test_live_query_delay_and_invalid_number",
        "test_replay_does_not_compare_historical_model_to_current_market",
        "test_unified_app_page_renders_without_exception",
        "test_replay_speed_changes_preserve_position",
        "test_switching_live_and_replay_does_not_advance_inactive_replay",
        "test_replay_controls_and_clock_survive_page_navigation",
        "test_live_controls_survive_visiting_another_page",
        "test_standalone_dashboard",
        "test_standalone_draft_app",
    },
    "tests/test_deployment.py": {
        "test_draft_app_prefers_each_deploy_artifact_and_falls_back",
        "test_draft_deploy_flag_preserves_protocol_with_one_replay",
    },
    "tests/test_draft_app.py": {
        "test_ddragon_covers_every_engine_champion",
        "test_cached_wrappers_preserve_real_engine_numbers",
    },
    "tests/test_draft_strategy.py": {
        "test_draft_streamlit_app_loads_and_locks_in",
    },
    "tests/test_ingame_features.py": {
        "test_features_at_minute_t_never_depend_on_later_frames",
    },
    "tests/test_live.py": {
        "test_saved_game_replay_is_exactly_offline_serving",
        "test_replay_page_renders_offline",
        "test_live_page_marks_game_state",
    },
    "tests/test_region_styles.py": {
        "test_run_analysis_forbids_writing_under_data",
    },
    "tests/test_today_page.py": {
        "test_other_pages_still_render",
    },
}


def pytest_collection_modifyitems(config, items):
    root = Path(__file__).resolve().parents[1]
    has_local_artifacts = (
        (root / "data/models/draft_pick.lgb").exists()
        and (root / "data/models/draft_context.json").exists()
        and (root / "data/frames/pro/index.csv").exists()
    )
    if has_local_artifacts:
        return
    skip = pytest.mark.skip(reason="requires local gitignored data/ artifacts (run `lolworlds fetch && lolworlds refresh`)")
    for item in items:
        rel = Path(item.fspath).resolve().relative_to(root).as_posix()
        base_name = item.name.split("[", 1)[0]
        if base_name in _LOCAL_DATA_TESTS.get(rel, ()):
            item.add_marker(skip)
