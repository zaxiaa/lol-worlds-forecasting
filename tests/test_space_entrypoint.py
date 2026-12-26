from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import streamlit as st

from fake_hf import FakeHfApi
from lolworlds import hosting, scheduler, storage


def test_hosted_entrypoint_restores_state_then_starts_scheduler_and_ui(tmp_path, monkeypatch):
    calls = []
    store = storage.HFStore("owner/lolworlds-data", "test-credential",
                            api=FakeHfApi(tmp_path / "hub"), root=tmp_path)
    monkeypatch.setattr(store, "download_dir", lambda prefix, destination: calls.append(prefix))
    monkeypatch.setattr(hosting, "ensure_ready", lambda url: calls.append("ready"))
    monkeypatch.setattr(storage, "get_store", lambda: store)
    monkeypatch.setattr(scheduler, "start", lambda: calls.append("scheduler"))
    monkeypatch.setattr(st, "cache_resource", lambda **kwargs: lambda function: function)
    monkeypatch.setattr(st, "secrets", SimpleNamespace(get=lambda key: None))
    monkeypatch.delenv("LOLWORLDS_MODELS_URL", raising=False)
    original_run = runpy.run_path
    monkeypatch.setattr(runpy, "run_path", lambda *a, **k: calls.append("UI"))
    monkeypatch.setattr(sys, "path", sys.path.copy())
    root = Path(__file__).resolve().parents[1]
    original_run(str(root / "streamlit_app.py"))
    assert calls == ["ready", "reports", "predictions", "scheduler", "UI"]
    assert sys.path[0] == str(root / "src")
