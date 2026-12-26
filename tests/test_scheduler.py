import datetime as dt
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from fake_hf import FakeHfApi
from lolworlds import data, hosting, schedule, scheduler, storage

UTC = dt.timezone.utc
NOW = dt.datetime(2026, 11, 3, 7, 29, tzinfo=UTC)


@pytest.fixture
def job_env(tmp_path, monkeypatch):
    root = tmp_path / "app"
    root.mkdir()
    api = FakeHfApi(tmp_path / "hub")
    store = storage.HFStore("owner/lolworlds-data", "test-credential", api=api, root=root)
    monkeypatch.setattr(storage, "get_store", lambda: store)
    monkeypatch.setattr(data, "ROOT", root)
    commands = []
    monkeypatch.setattr(scheduler, "_run_cli", lambda *args: commands.append(args))
    monkeypatch.setattr(schedule, "worlds_events", lambda: [])
    return store, commands


def records(store):
    return [json.loads(line) for line in store.read_text(scheduler.LOG_PATH).splitlines()]


@pytest.mark.parametrize(("offset", "state", "expected"), [
    (-1, "unstarted", False), (0, "unstarted", False), (1, "unstarted", True),
    (8 * 86400, "unstarted", True), (8 * 86400 + 1, "unstarted", False),
    (60, "inProgress", False), (60, "completed", False),
])
def test_match_window_boundaries(offset, state, expected):
    event = {"startTime": (NOW + dt.timedelta(seconds=offset)).isoformat(), "state": state, "type": "match"}
    assert scheduler.has_upcoming_series(NOW, [event]) is expected
    assert not scheduler.has_upcoming_series(NOW, [event | {"type": "show"}])


def test_prices_skips_outside_window_and_logs_skip(job_env, monkeypatch):
    store, commands = job_env
    assert scheduler.run_job("prices", NOW) == 0
    assert commands == []
    assert [r["status"] for r in records(store)] == ["started", "skipped"]
    event = {"startTime": (NOW + dt.timedelta(days=1)).isoformat(), "state": "unstarted"}
    monkeypatch.setattr(schedule, "worlds_events", lambda: [event])
    assert scheduler.run_job("prices", NOW) == 0
    assert commands == [("prereg-log",)]
    assert records(store)[-1]["status"] == "ok"


def test_forecast_uses_cli_feed_default(job_env):
    store, commands = job_env
    assert scheduler.run_job("forecast", NOW) == 0
    assert commands == [("forecast",)]
    assert records(store)[-1]["job"] == "forecast"


def test_start_guard_across_sessions_threads_and_processes(monkeypatch):
    starts, made = [], []

    def factory():
        value = SimpleNamespace(thread=SimpleNamespace(start=lambda: starts.append(True)))
        made.append(value)
        return value

    monkeypatch.setattr(scheduler, "Scheduler", factory)
    monkeypatch.setattr(scheduler, "_instance", None)
    monkeypatch.setattr(scheduler, "_started_pid", None)
    monkeypatch.setenv("LOLWORLDS_STORE", "hf")
    monkeypatch.setattr(scheduler.os, "getpid", lambda: 123)
    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(lambda _: scheduler.start(), range(30)))
    assert len(starts) == len(made) == 1
    assert all(value is made[0] for value in results)
    monkeypatch.setattr(scheduler.os, "getpid", lambda: 456)
    assert scheduler.start() is made[-1]
    assert len(starts) == 2
    monkeypatch.delenv("LOLWORLDS_STORE")
    assert scheduler.start() is None
    assert len(starts) == 2


def test_scheduler_deadlines_subprocesses_and_no_overlaps(monkeypatch):
    launched = []

    def launch(args, **kwargs):
        process = SimpleNamespace(code=None)
        process.poll = lambda: process.code
        launched.append((args, kwargs, process))
        return process

    monkeypatch.setattr(scheduler.subprocess, "Popen", launch)
    monkeypatch.setattr(scheduler, "_reload_models", lambda: None)
    instance = scheduler.Scheduler(NOW)
    instance.tick(NOW)
    assert [args[-1] for args, _, _ in launched] == ["prices", "forecast"]
    assert all(args[:3] == [scheduler.sys.executable, "-m", "lolworlds.scheduler"] for args, _, _ in launched)
    assert all(kw["env"]["OMP_NUM_THREADS"] == "1" for _, kw, _ in launched)
    assert all(kw["env"]["PYTHONPATH"].split(scheduler.os.pathsep)[0] == str(data.ROOT / "src")
               for _, kw, _ in launched)
    instance.tick(NOW + dt.timedelta(minutes=1))
    assert [args[-1] for args, _, _ in launched] == ["prices", "forecast", "daily"]
    instance.tick(NOW + dt.timedelta(hours=2))
    assert len(launched) == 3  # all still running; never start a duplicate job
    for _, _, process in launched:
        process.code = 0
    instance.tick(NOW + dt.timedelta(hours=2, minutes=1))
    assert [args[-1] for args, _, _ in launched][-2:] == ["prices", "forecast"]
    assert instance.next_run["daily"] == dt.datetime(2026, 11, 4, 7, 30, tzinfo=UTC)


def test_daily_skips_unchanged_snapshot(job_env, monkeypatch):
    store, commands = job_env
    snap = store.root / "data/raw/2026-10-31"
    monkeypatch.setattr(data, "latest_snapshot", lambda: snap)
    store.api.commit(store.repo_id, {"models/lolworlds-models-2026-10-31.tar.gz": b"bundle"})
    assert scheduler.run_job("daily", NOW) == 0
    assert commands == [("fetch",)]
    assert records(store)[-1]["reason"] == "snapshot unchanged"


@pytest.mark.parametrize("have_frames", [False, True])
def test_daily_refit_publish_and_missing_frames_fallback(job_env, monkeypatch, have_frames):
    store, commands = job_env
    snap = store.root / "data/raw/2026-11-03"
    monkeypatch.setattr(data, "latest_snapshot", lambda: snap)
    if have_frames:
        frames = store.root / "data/frames/pro"
        frames.mkdir(parents=True)
        (frames / "example.parquet").write_bytes(b"not uploaded")
    frozen = store.root / "reports/models/ingame_wp.json"
    frozen.parent.mkdir(parents=True)
    frozen.write_text("frozen protocol model")

    def run(*args):
        commands.append(args)
        if args[0] == "draft-train":
            (store.root / "reports/deploy_draft.json").write_text("new deployment report")

    monkeypatch.setattr(scheduler, "_run_cli", run)
    bundled = store.root / "lolworlds-models-2026-11-03.tar.gz"
    bundled.write_bytes(b"models")
    monkeypatch.setattr(hosting, "bundle", lambda: bundled)
    assert scheduler.run_job("daily", NOW) == 0
    assert commands[:2] == [("fetch",), ("draft-train", "--deploy")]
    assert (("ingame-train", "--deploy") in commands) == have_frames
    assert store.api.contents("models/" + bundled.name) == b"models"
    assert store.api.contents("reports/deploy_draft.json") == b"new deployment report"
    assert frozen.read_text() == "frozen protocol model"
    assert not any("frames" in key for key, _ in store.api.uploads)
    assert records(store)[-1]["ingame"] == ("trained" if have_frames else "retained")


def test_worker_failure_logged_without_output_or_credentials(job_env, monkeypatch, capsys):
    store, _ = job_env

    def fail(*args):
        raise subprocess.CalledProcessError(1, "test", stderr="sensitive-output-marker")

    monkeypatch.setattr(scheduler, "_run_cli", fail)
    assert scheduler.run_job("forecast", NOW) == 1
    assert records(store)[-1]["error_type"] == "CalledProcessError"
    assert "sensitive-output-marker" not in store.read_text(scheduler.LOG_PATH)
    assert "sensitive-output-marker" not in str(capsys.readouterr())


def test_warmup_populates_shared_page_caches(job_env, monkeypatch):
    from lolworlds import forecast_ui
    from lolworlds.draft import app

    calls = []
    monkeypatch.setattr(data, "latest_snapshot", lambda: job_env[0].root / "data/raw/example")
    monkeypatch.setattr(forecast_ui, "schedule_results", lambda: ([], None, NOW))
    monkeypatch.setattr(forecast_ui, "prepared_state", lambda *a: calls.append("prepare") or "state")
    monkeypatch.setattr(forecast_ui, "simulated", lambda *a: calls.append("simulate"))
    monkeypatch.setattr(app, "engine", lambda: calls.append("draft"))
    scheduler.warm_up()
    assert calls == ["prepare", "simulate", "draft"]


def test_linux_priority_is_lowered(monkeypatch):
    calls = []
    monkeypatch.setattr(scheduler.sys, "platform", "linux")
    monkeypatch.setattr(scheduler.os, "nice", lambda n: calls.append(n) or 0, raising=False)
    scheduler._lower_priority()
    assert calls == [0, 10]
