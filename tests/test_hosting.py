"""Hosting bundle: round trip, and refusal of unexpected members."""
import io
import tarfile
import urllib.request

import pytest

from lolworlds import hosting
from lolworlds import data, storage
from fake_hf import FakeHfApi


def _tar(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name); info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    buf.seek(0)
    return tarfile.open(fileobj=buf, mode="r:gz")


def test_extract_only_models(tmp_path):
    hosting._safe_extract(_tar({"data/models/x.json": b"{}"}), tmp_path)
    assert (tmp_path / "data/models/x.json").read_bytes() == b"{}"


@pytest.mark.parametrize("name", ["data/models/../../evil.py", "src/lolworlds/cli.py", "/abs.txt"])
def test_refuses_members_outside_models(tmp_path, name):
    with pytest.raises(ValueError):
        hosting._safe_extract(_tar({name: b"x"}), tmp_path)


def _payload(members):
    archive = _tar(members)
    with io.BytesIO() as buf:
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for member in archive:
                tar.addfile(member, archive.extractfile(member))
        return buf.getvalue()


def _root(tmp_path, monkeypatch):
    raw = tmp_path / "data/raw"
    (raw / "2026-10-31").mkdir(parents=True)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "RAW", raw)
    monkeypatch.setattr(hosting, "MODELS", tmp_path / "data/models")


def test_ensure_ready_installs_newest_dataset_bundle(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    api = FakeHfApi(tmp_path / "hub")
    api.commit("owner/lolworlds-data", {
        "models/lolworlds-models-2026-10-30.tar.gz": _payload({"data/models/draft_pick_deploy.lgb": b"old"}),
        "models/lolworlds-models-2026-10-31.tar.gz": _payload({"data/models/draft_pick_deploy.lgb": b"new"}),
        "models/unrelated.txt": b"ignore", "models/archive/lolworlds-models-2099.tar.gz": b"ignore",
    })
    store = storage.HFStore("owner/lolworlds-data", "test-credential", api=api, root=tmp_path)
    monkeypatch.setattr(storage, "get_store", lambda: store)
    hosting.ensure_ready(None, log=lambda *a: None)
    assert (hosting.MODELS / "draft_pick_deploy.lgb").read_bytes() == b"new"
    assert [key for key, _ in api.downloads] == ["models/lolworlds-models-2026-10-31.tar.gz"]
    hosting.ensure_ready(None, log=lambda *a: None)
    assert len(api.downloads) == 1


def test_ensure_ready_local_url_unchanged(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    monkeypatch.delenv("LOLWORLDS_STORE", raising=False)
    payload = _payload({"data/models/draft_pick_deploy.lgb": b"URL model"})
    requested = []
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, **kwargs:
                        requested.append(request.full_url) or io.BytesIO(payload))
    hosting.ensure_ready("https://example.invalid/bundle.tar.gz", log=lambda *a: None)
    assert requested == ["https://example.invalid/bundle.tar.gz"]
    assert (hosting.MODELS / "draft_pick_deploy.lgb").read_bytes() == b"URL model"


def test_missing_bundle_and_public_data_bootstrap(tmp_path, monkeypatch):
    _root(tmp_path, monkeypatch)
    monkeypatch.setattr(data, "RAW", tmp_path / "absent")
    fetched = []
    monkeypatch.setattr(data, "fetch", lambda: fetched.append(True))
    store = storage.HFStore("owner/lolworlds-data", "test-credential", api=FakeHfApi(tmp_path / "hub"), root=tmp_path)
    monkeypatch.setattr(storage, "get_store", lambda: store)
    with pytest.raises(RuntimeError, match="no models bundle"):
        hosting.ensure_ready(None, log=lambda *a: None)
    assert fetched == [True]
