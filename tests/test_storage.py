import csv
import io
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from fake_hf import FakeHfApi, hub_error
from lolworlds import data, forecast, prereg, storage


@pytest.fixture
def store(tmp_path):
    api = FakeHfApi(tmp_path / "hub")
    return storage.HFStore("owner/lolworlds-data", "test-credential", api=api, root=tmp_path / "app")


def test_default_local_store_paths_and_operations(tmp_path, monkeypatch):
    monkeypatch.delenv("LOLWORLDS_STORE", raising=False)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    local = storage.get_store()
    assert type(local) is storage.LocalStore
    local.write_text("reports/example.md", "report\n", "write report")
    assert local.read_text(tmp_path / "reports/example.md").replace("\r\n", "\n") == "report\n"
    local.append_csv_rows(storage.PREDICTION_LOG, [{"a": 1}], ["a"], "first")
    before = (tmp_path / storage.PREDICTION_LOG).read_bytes()
    local.append_csv_rows(storage.PREDICTION_LOG, [{"a": 2}], ["a"], "second")
    assert (tmp_path / storage.PREDICTION_LOG).read_bytes() == before + b"2\n"
    local.upload_file(tmp_path / "reports/example.md", "models/example.md", "copy")
    local.download_dir("models", tmp_path / "downloaded")
    assert (tmp_path / "downloaded/example.md").read_text() == "report\n"


def test_token_selection_and_no_repr_leak(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setenv("LOLWORLDS_STORE", "hf")
    monkeypatch.setenv("LOLWORLDS_DATASET", "owner/lolworlds-data")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(ValueError, match="HF storage needs"):
        storage.get_store()
    (tmp_path / ".hf_token").write_text("\ufefffile-credential\n", encoding="utf-8")
    seen = []
    monkeypatch.setattr(storage, "HfApi", lambda **kwargs: seen.append(kwargs))
    assert isinstance(storage.get_store(), storage.HFStore)
    assert seen[-1] == {"token": "file-credential"}
    monkeypatch.setenv("HF_TOKEN", "environment-credential")
    assert isinstance(storage.get_store(), storage.HFStore)
    assert seen[-1] == {"token": "environment-credential"}
    assert not capsys.readouterr().out


@pytest.mark.parametrize("existing", [b"", b"a\r\n0\r\n"])
def test_append_retries_pinned_read_without_lost_rows(store, existing):
    key, api = storage.PREDICTION_LOG, store.api
    if existing:
        api.commit(store.repo_id, {key: existing})
    initial = existing or b"a\n"
    api.before_upload = lambda: api.commit(store.repo_id, {key: initial + b"competitor\n"})
    result = store.append_csv_rows(key, [{"a": "ours"}], ["a"], "our pre-registration")
    payload = api.contents(key)
    assert payload.startswith(initial + b"competitor\n")
    rows = list(csv.DictReader(io.StringIO(payload.decode())))
    assert [r["a"] for r in rows][-2:] == ["competitor", "ours"]
    assert result.message == "our pre-registration"
    assert len(api.uploads) == 2
    assert all(revision is not None for _, revision in api.downloads)
    assert api.uploads[0][1] != api.uploads[1][1]
    assert len({c.sha for c in api.commits}) == len(api.commits)
    assert (store.root / key).read_bytes() == payload


def test_one_commit_per_append_and_general_writes_cannot_replace_history(store, tmp_path):
    for i in range(3):
        store.append_csv_rows(storage.PREDICTION_LOG, [{"a": i}], ["a"], f"append {i}")
    assert [c.message for c in store.api.commits] == ["append 0", "append 1", "append 2"]
    source = tmp_path / "replacement.csv"
    source.write_text("replacement")
    with pytest.raises(ValueError, match="append-only"):
        store.write_text(storage.PREDICTION_LOG, "replacement", "bad")
    with pytest.raises(ValueError, match="append-only"):
        store.upload_file(source, storage.PREDICTION_LOG, "bad")
    with pytest.raises(ValueError, match="append-only"):
        store.append_jsonl(storage.PREDICTION_LOG, {}, "bad")
    assert len(store.api.commits) == 3


def test_append_does_not_mask_auth_errors_or_commit_without_cas(store):
    store.api.before_upload = lambda: (_ for _ in ()).throw(hub_error(403))
    with pytest.raises(storage.HfHubHTTPError):
        store.append_csv_rows(storage.PREDICTION_LOG, [{"a": 1}], ["a"], "append")
    assert not store.api.commits
    assert len(store.api.uploads) == 1


def test_append_retry_exhaustion_is_explicit(store, monkeypatch):
    store.max_retries = 1
    monkeypatch.setattr(store.api, "upload_file", lambda **kwargs: (_ for _ in ()).throw(hub_error(409)))
    with pytest.raises(storage.HfHubHTTPError):
        store.append_csv_rows(storage.PREDICTION_LOG, [{"a": 1}], ["a"], "append")


def test_seed_never_truncates_or_replaces_and_retries_conflicts(store):
    key = storage.PREDICTION_LOG
    store.seed_csv(key, "a\n1\n", "initial evidence import")
    store.api.before_upload = lambda: store.api.commit(store.repo_id, {key: b"a\n1\n2\n3\n"})
    store.seed_csv(key, "a\n1\n2\n", "extend seed")
    assert store.api.contents(key) == b"a\n1\n2\n3\n"
    with pytest.raises(ValueError, match="diverge"):
        store.seed_csv(key, "a\n1\nother\n", "bad seed")
    assert store.api.contents(key) == b"a\n1\n2\n3\n"


def test_capped_jsonl_and_download_dir_preserve_relative_paths(store, tmp_path):
    for n in range(5):
        store.append_jsonl("logs/scheduler.jsonl", {"n": n}, "log run", max_lines=3)
    assert [json.loads(line)["n"] for line in store.read_text("logs/scheduler.jsonl").splitlines()] == [2, 3, 4]
    store.write_text("reports/nested/result.md", "result", "one commit")
    store.download_dir("reports", tmp_path / "restored")
    assert (tmp_path / "restored/nested/result.md").read_text() == "result"
    assert store.api.commits[-1].message == "one commit"


@pytest.mark.parametrize("path", ["../secret", "reports/../../secret"])
def test_rejects_escaping_paths(store, path):
    with pytest.raises(ValueError):
        store.write_text(path, "no", "no")


def test_prereg_local_output_matches_original_pandas_writer(tmp_path, monkeypatch):
    monkeypatch.delenv("LOLWORLDS_STORE", raising=False)
    row = {c: None for c in prereg.COLUMNS}
    row.update(logged_at=pd.Timestamp("2026-11-03 10:00"), start=pd.Timestamp("2026-11-03 12:00"),
               team_a="Gen.G", team_b="T1", best_of=5, p_model=.5, snapshot="test")
    frame = pd.DataFrame([row], columns=prereg.COLUMNS)
    monkeypatch.setattr(prereg, "upcoming", lambda *a, **k: frame)
    expected, actual = tmp_path / "old.csv", tmp_path / "new.csv"
    for _ in range(2):
        frame.to_csv(expected, mode="a", header=not expected.exists(), index=False)
        prereg.log(out=actual, echo=lambda *a: None)
    assert actual.read_bytes() == expected.read_bytes()


def test_prereg_hf_log_and_score_use_dataset_not_stale_disk(store, monkeypatch):
    monkeypatch.setattr(prereg, "ROOT", store.root)
    monkeypatch.setattr(storage, "get_store", lambda: store)
    row = {c: None for c in prereg.COLUMNS}
    row.update(logged_at=pd.Timestamp("2026-11-03 10:00"), start=pd.Timestamp("2026-11-03 12:00"),
               team_a="Gen.G", team_b="T1", best_of=5, p_model=.5, snapshot="test")
    frame = pd.DataFrame([row], columns=prereg.COLUMNS)
    monkeypatch.setattr(prereg, "upcoming", lambda *a, **k: frame)
    path = store.root / storage.PREDICTION_LOG
    prereg.log(out=path, echo=lambda *a: None)
    path.write_text("stale local mirror")
    monkeypatch.setattr(data, "games", lambda *a: pd.DataFrame({"date": pd.to_datetime([])}))
    monkeypatch.setattr(data, "team_names", lambda *a: {})
    monkeypatch.setattr(data, "series_from_games", lambda *a: pd.DataFrame({"start": pd.to_datetime([])}))
    rep = prereg.score(snap=store.root, path=path, out_dir=store.root / "reports", echo=lambda *a: None)
    assert rep["series_scored"] == 0
    assert "reports/prereg_worlds2026.md" in store.list_files("reports")
    assert json.loads(store.read_text("reports/prereg_worlds2026.json")) == rep


@pytest.mark.parametrize("backend", ["local", "hf"])
def test_forecast_writes_csv_and_md_with_original_format(tmp_path, store, monkeypatch, backend):
    target = storage.LocalStore(tmp_path) if backend == "local" else store
    monkeypatch.setattr(forecast, "ROOT", target.root)
    monkeypatch.setattr(storage, "get_store", lambda: target)
    monkeypatch.setattr(forecast, "summary", lambda *a: "forecast summary")
    state = SimpleNamespace(snap=tmp_path / "2026-10-31", use_bt=False, tournament_scale=1,
                            rep={"params": {"k": 10}, "extra_sd": 5})
    result = pd.DataFrame({c: [.25] for c in ("knockouts", "semis", "final", "champion", "swiss_3-0")},
                          index=["T1"])
    csv_path, md_path = forecast.write(state, result, 20)
    assert csv_path.read_text() == result.to_csv(float_format="%.4f").replace("\r\n", "\n")
    assert "forecast summary" in target.read_text(md_path)
    assert "25.0%" in target.read_text(md_path)
    if backend == "hf":
        assert len(store.api.commits) == 2
