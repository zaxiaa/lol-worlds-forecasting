"""Space-only, process-wide scheduler. Importing this module starts no work.

The hosted entry point calls start(). The scheduler thread only warms shared
UI caches and launches/reaps subprocesses; long training cannot block prices
or forecast jobs. Workers inherit credentials, never command-line tokens.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import threading
import time

from . import data, storage

UTC = dt.timezone.utc
INTERVALS = {"prices": dt.timedelta(minutes=30), "forecast": dt.timedelta(hours=2)}
LOG_PATH = "logs/scheduler.jsonl"
MAX_LOG_LINES = 1000
_start_lock = threading.Lock()
_instance = None
_started_pid = None


def _utcnow() -> dt.datetime:
    return dt.datetime.now(UTC)


def _lower_priority() -> None:
    if sys.platform.startswith("linux"):
        try:
            current = os.nice(0)
            if current < 10:
                os.nice(10 - current)
        except OSError:
            pass


def _worker_env() -> dict[str, str]:
    env = os.environ.copy()
    # Reserve CPU for the UI on cpu-basic. No training settings are changed.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(data.ROOT / "src"), env.get("PYTHONPATH", "")]))
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _record(job: str, status: str, **details) -> None:
    entry = {"at": _utcnow().isoformat(), "job": job, "status": status, **details}
    try:
        storage.get_store().append_jsonl(LOG_PATH, entry, f"Scheduler {job}: {status}", MAX_LOG_LINES)
    except Exception as exc:
        # Exception strings / subprocess output can contain credentials. Never log them.
        print(f"scheduler log unavailable ({type(exc).__name__})", file=sys.stderr)


def has_upcoming_series(now: dt.datetime, events: list[dict] | None = None) -> bool:
    """Only an unstarted Worlds match strictly after now and within eight days."""
    from . import schedule

    now = now.astimezone(UTC)
    for event in schedule.worlds_events() if events is None else events:
        if event.get("type", "match") != "match" or event.get("state") != "unstarted":
            continue
        try:
            start = dt.datetime.fromisoformat(event["startTime"].replace("Z", "+00:00"))
            if start.tzinfo is None:
                start = start.replace(tzinfo=UTC)
        except (KeyError, TypeError, ValueError):
            continue
        if now < start <= now + dt.timedelta(days=8):
            return True
    return False


def _run_cli(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "lolworlds.cli", *args], cwd=data.ROOT,
                   env=_worker_env(), check=True, timeout=2 * 3600)


def _daily(store: storage.LocalStore) -> dict:
    from . import hosting

    _run_cli("fetch")
    snapshot = data.latest_snapshot().name
    remote_bundle = f"models/lolworlds-models-{snapshot}.tar.gz"
    if remote_bundle in store.list_files("models"):
        return {"status": "skipped", "reason": "snapshot unchanged", "snapshot": snapshot}
    before = {p: p.read_bytes() for p in (data.ROOT / "reports").rglob("*") if p.is_file()}
    _run_cli("draft-train", "--deploy")
    # A fresh Space has no historical frames. Keep its last serving model rather
    # than changing the existing training/evaluation protocol or uploading frames.
    have_frames = any((data.ROOT / "data/frames/pro").glob("*.parquet"))
    if have_frames:
        _run_cli("ingame-train", "--deploy")
    else:
        _record("ingame-train", "skipped", reason="historical frames absent; retaining serving model")
    for path in sorted((data.ROOT / "reports").rglob("*")):
        if path.is_file() and before.get(path) != path.read_bytes():
            store.upload_file(path, path.relative_to(data.ROOT), f"Daily deployment reports ({snapshot})")
    bundled = hosting.bundle()
    store.upload_file(bundled, f"models/{bundled.name}", f"Deploy models from snapshot {snapshot}")
    return {"status": "ok", "snapshot": snapshot, "ingame": "trained" if have_frames else "retained"}


def run_job(job: str, now: dt.datetime | None = None) -> int:
    """One worker invocation, also directly testable without clocks or threads."""
    now = now or _utcnow()
    started = time.monotonic()
    _record(job, "started")
    try:
        details = {"status": "ok"}
        if job == "prices":
            if has_upcoming_series(now):
                _run_cli("prereg-log")
            else:
                details = {"status": "skipped", "reason": "no unstarted Worlds series within eight days"}
        elif job == "forecast":
            _run_cli("forecast")  # CLI default includes newer lolesports results.
        elif job == "daily":
            details = _daily(storage.get_store())
        else:
            raise ValueError("unknown scheduler job")
    except Exception as exc:
        _record(job, "error", error_type=type(exc).__name__, seconds=round(time.monotonic() - started, 3))
        return 1
    _record(job, **details, seconds=round(time.monotonic() - started, 3))
    return 0


def warm_up() -> None:
    """Populate the same global resource caches that the pages use, in-process."""
    from .draft.app import engine

    _record("warmup", "started")
    # Try both caches even if one fails. No session state or page rendering.
    for name, load in (("forecast", _warm_forecast), ("draft", engine)):
        try:
            load()
        except Exception as exc:
            _record("warmup", "error", cache=name, error_type=type(exc).__name__)
    _record("warmup", "finished")


def _warm_forecast() -> None:
    from . import forecast_ui

    snapshot = data.latest_snapshot()
    events, error, _ = forecast_ui.schedule_results()
    version = forecast_ui.state_version(snapshot, events, error)
    state = forecast_ui.prepared_state(str(snapshot), version, events, error)
    forecast_ui.simulated(version, (), state)


def _reload_models() -> None:
    """A completed daily worker changed files, not the parent's cached engines."""
    from .draft.app import engine, ingame_model

    engine.clear()
    ingame_model.clear()
    warm_up()


class Scheduler:
    def __init__(self, now: dt.datetime | None = None):
        now = now or _utcnow()
        self.next_run = {job: now for job in INTERVALS}
        daily = now.replace(hour=7, minute=30, second=0, microsecond=0)
        # Catch up once when starting after 07:30; a published snapshot skips work.
        self.next_run["daily"] = daily
        self.processes: dict[str, subprocess.Popen] = {}
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, name="lolworlds-scheduler", daemon=True)

    def tick(self, now: dt.datetime | None = None) -> None:
        now = now or _utcnow()
        for job, process in list(self.processes.items()):
            code = process.poll()
            if code is not None:
                del self.processes[job]
                if code:
                    _record(job, "worker_exit", returncode=code)
                elif job == "daily":
                    try:
                        _reload_models()
                    except Exception as exc:
                        _record("warmup", "error", error_type=type(exc).__name__)
        for job, due in self.next_run.items():
            if now < due or job in self.processes:
                continue
            try:
                process = subprocess.Popen([sys.executable, "-m", "lolworlds.scheduler", job],
                                           cwd=data.ROOT, env=_worker_env(),
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError as exc:
                _record(job, "launch_error", error_type=type(exc).__name__)
            else:
                self.processes[job] = process
            self.next_run[job] = (now + INTERVALS[job] if job in INTERVALS else
                                  now.replace(hour=7, minute=30, second=0, microsecond=0) + dt.timedelta(days=1))

    def run(self) -> None:
        _lower_priority()
        try:
            warm_up()
        except Exception as exc:
            _record("warmup", "error", error_type=type(exc).__name__)
        while not self.stop_event.is_set():
            self.tick()
            self.stop_event.wait(30)


def start() -> Scheduler | None:
    """Start once per process, across Streamlit reruns and concurrent sessions."""
    global _instance, _started_pid
    if os.environ.get("LOLWORLDS_STORE", "local").strip().lower() != "hf":
        return None
    with _start_lock:
        if _started_pid != os.getpid():
            candidate = Scheduler()
            candidate.thread.start()
            _instance, _started_pid = candidate, os.getpid()
        return _instance


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=[*INTERVALS, "daily"])
    _lower_priority()
    raise SystemExit(run_job(parser.parse_args().job))
