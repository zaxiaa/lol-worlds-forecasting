"""Hosting support: a models bundle, and first-start bootstrap for a hosted copy.

A hosted copy has no gitignored `data/`. On
first start it downloads the public ChainCC/GPTilt data itself, exactly as
`lolworlds fetch` does, so no raw data is redistributed. The trained models
come from a bundle built here and published by the owner, e.g. as a GitHub
release asset. Frames and odds data are never bundled.
"""
from __future__ import annotations

import io
import tarfile
import urllib.request
from pathlib import Path

from . import data, storage

MODELS = data.ROOT / "data" / "models"
DIST = data.ROOT / "dist"


def bundle(out_dir: Path = DIST) -> Path:
    """dist/lolworlds-models-<snapshot>.tar.gz with data/models/* (derived artifacts only)."""
    files = sorted(p for p in MODELS.glob("*") if p.is_file())
    if not files:
        raise SystemExit("no models in data/models; run draft-train and ingame-train (with --deploy) first")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"lolworlds-models-{data.latest_snapshot().name}.tar.gz"
    with tarfile.open(out, "w:gz") as tar:
        for p in files:
            tar.add(p, arcname=f"data/models/{p.name}")
    return out


def _safe_extract(tar: tarfile.TarFile, root: Path) -> None:
    root = root.resolve()
    for m in tar.getmembers():
        target = (root / m.name).resolve()
        if not (m.isfile() and m.name.startswith("data/models/") and target.is_relative_to(root / "data" / "models")):
            raise ValueError(f"unexpected bundle member: {m.name}")
    tar.extractall(root, filter="data")


def ensure_ready(models_url: str | None, log=print) -> None:
    """Fetch data if there is no snapshot, and install the models bundle if models are missing."""
    if not data.RAW.exists() or not any(d.is_dir() and not d.name.startswith(".") for d in data.RAW.iterdir()):
        log("downloading public match data (first start, a few minutes)...")
        data.fetch()
    if not (MODELS / "draft_pick_deploy.lgb").exists():
        store = storage.get_store()
        if isinstance(store, storage.HFStore):
            bundles = [p for p in store.list_files("models")
                       if Path(p).parent.as_posix() == "models" and Path(p).match("lolworlds-models-*.tar.gz")]
            if not bundles:
                raise RuntimeError("no models bundle in the dataset; deploy with --update-models --yes")
            log("downloading models bundle from private dataset...")
            local = store.download_file(max(bundles))
            with tarfile.open(local, mode="r:gz") as tar:
                _safe_extract(tar, data.ROOT)
            return
        if not models_url:
            raise RuntimeError("models are missing: set LOLWORLDS_MODELS_URL to a bundle from `lolworlds bundle`")
        log("downloading models bundle...")
        req = urllib.request.Request(models_url, headers={"User-Agent": "lolworlds/0.1"})
        with urllib.request.urlopen(req, timeout=300) as r:
            payload = r.read()
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            _safe_extract(tar, data.ROOT)
