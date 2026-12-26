"""Repo-relative state, on disk by default or in a private Hugging Face dataset.

HF appends use a pinned read and compare-and-swap commit. A stale local mirror
is never an input to an append. Prediction history cannot be overwritten through
the general write methods; even deployment seeds it through the append method.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable, Mapping, Sequence

from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError

from . import data

PREDICTION_LOG = "predictions/worlds2026.csv"
_local_lock = threading.RLock()


def read_token(root: Path | None = None) -> str | None:
    """Read credentials without displaying them (environment takes precedence)."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    path = (root or data.ROOT) / ".hf_token"
    if path.exists():
        return path.read_text(encoding="utf-8-sig").strip() or None
    return None


def _read_exact(path: Path) -> str:
    # Preserve CRLF too: appending must preserve every byte of existing evidence.
    with path.open(encoding="utf-8", newline="") as stream:
        return stream.read()


def _csv_append(previous: str, rows: list[Mapping] | str, fieldnames: Sequence[str]) -> str:
    if previous and next(csv.reader(io.StringIO(previous))) != list(fieldnames):
        raise ValueError("CSV header differs from the append schema")
    if isinstance(rows, str):
        # Accept an already serialized CSV too, preserving the caller's exact
        # formatting (in particular pandas' existing timestamp/float formatting).
        buf = io.StringIO(rows, newline="")
        if next(csv.reader(buf)) != list(fieldnames):
            raise ValueError("CSV rows differ from the append schema")
        addition = buf.read() if previous else rows
    else:
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        if not previous:
            writer.writeheader()
        writer.writerows(rows)
        addition = buf.getvalue()
    separator = "\n" if previous and not previous.endswith(("\n", "\r")) else ""
    return previous + separator + addition


class LocalStore:
    def __init__(self, root: Path | None = None):
        self.root = (root or data.ROOT).resolve()

    def key(self, path: str | Path) -> str:
        path = Path(path)
        if path.is_absolute():
            return path.resolve().relative_to(self.root).as_posix()
        key = PurePosixPath(path.as_posix())
        if ".." in key.parts or not key.parts or ":" in str(key):
            raise ValueError("storage paths must be repo-relative")
        return str(key)

    def _path(self, path: str | Path) -> Path:
        # Explicit absolute output paths remain supported for local CLI callers.
        return Path(path) if Path(path).is_absolute() else self.root / self.key(path)

    def _check_overwrite(self, path: str | Path) -> None:
        if self._path(path).resolve() == self.root / PREDICTION_LOG:
            raise ValueError("prediction history is append-only; use append_csv_rows")

    def read_text(self, path: str | Path) -> str:
        return _read_exact(self._path(path))

    def write_text(self, path: str | Path, text: str, message: str) -> None:
        self._check_overwrite(path)
        dest = self._path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")

    def _update_text(self, path: str | Path, update: Callable[[str], str], message: str):
        dest = self._path(path)
        with _local_lock:
            previous = _read_exact(dest) if dest.exists() else ""
            current = update(previous)
            if current == previous:
                return None
            dest.parent.mkdir(parents=True, exist_ok=True)
            # Open in append mode when possible, preserving the original bytes.
            with dest.open("a" if current.startswith(previous) else "w", encoding="utf-8", newline="") as stream:
                stream.write(current[len(previous):] if current.startswith(previous) else current)

    def append_csv_rows(self, path: str | Path, rows: Iterable[Mapping] | str,
                        fieldnames: Sequence[str], message: str):
        rows = rows if isinstance(rows, str) else list(rows)
        if rows:
            return self._update_text(path, lambda old: _csv_append(old, rows, fieldnames), message)

    def append_jsonl(self, path: str | Path, entry: Mapping, message: str, max_lines: int = 1000):
        """Bounded operational log, independent of the uncapped prediction log."""
        self._check_overwrite(path)
        if max_lines < 1:
            raise ValueError("max_lines must be positive")
        line = json.dumps(entry, separators=(",", ":"))
        return self._update_text(path, lambda old: "\n".join([*old.splitlines(), line][-max_lines:]) + "\n", message)

    def seed_csv(self, path: str | Path, text: str, message: str):
        """Import historical evidence once; subsequent deploys can only extend it.

        An ahead-of-local remote log is left intact. Divergent histories require
        manual reconciliation, never an automatic replacement of evidence.
        """
        def extend(old):
            if text.startswith(old):
                return text
            if old.startswith(text):
                return old
            raise ValueError("prediction histories diverge; refusing to overwrite the dataset log")

        return self._update_text(path, extend, message)

    def list_files(self, prefix: str) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix() for p in self._path(prefix).rglob("*") if p.is_file())

    def download_file(self, path: str | Path, destination: Path | None = None) -> Path:
        if destination is None:
            return self._path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._path(path), destination)
        return destination

    def download_dir(self, prefix: str, destination: Path) -> Path:
        prefix = self.key(prefix)
        for key in self.list_files(prefix):
            relative = PurePosixPath(self.key(key)).relative_to(prefix)
            target = destination / relative
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("download path escapes its destination")
            self.download_file(key, target)
        return destination

    def upload_file(self, source: Path, path: str | Path, message: str):
        self._check_overwrite(path)
        dest = self._path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != dest.resolve():
            shutil.copyfile(source, dest)


class HFStore(LocalStore):
    def __init__(self, repo_id: str, token: str, *, api: HfApi | None = None,
                 root: Path | None = None, max_retries: int = 8):
        super().__init__(root)
        self.repo_id = repo_id
        self.api = api if api is not None else HfApi(token=token)
        self.max_retries = max_retries

    def _path(self, path: str | Path) -> Path:
        return self.root / self.key(path)

    def _read_at(self, key: str, revision: str | None = None) -> str:
        try:
            downloaded = self.api.hf_hub_download(self.repo_id, key, repo_type="dataset", revision=revision)
        except RemoteEntryNotFoundError as exc:
            raise FileNotFoundError(key) from exc
        return _read_exact(Path(downloaded))

    def read_text(self, path: str | Path) -> str:
        return self._read_at(self.key(path))

    def _mirror(self, key: str, payload: bytes) -> None:
        # Existing pages can keep reading local paths; the dataset is authoritative.
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)

    def write_text(self, path: str | Path, text: str, message: str):
        self._check_overwrite(path)
        key, payload = self.key(path), text.encode("utf-8")
        commit = self.api.upload_file(repo_id=self.repo_id, repo_type="dataset", path_in_repo=key,
                                      path_or_fileobj=payload, commit_message=message)
        self._mirror(key, payload)
        return commit

    def _update_text(self, path: str | Path, update: Callable[[str], str], message: str):
        key = self.key(path)
        for attempt in range(self.max_retries + 1):
            head = self.api.repo_info(self.repo_id, repo_type="dataset").sha
            try:
                previous = self._read_at(key, head)
            except FileNotFoundError:
                previous = ""
            current = update(previous)
            if current == previous:
                return None
            payload = current.encode("utf-8")
            try:
                commit = self.api.upload_file(repo_id=self.repo_id, repo_type="dataset", path_in_repo=key,
                                              path_or_fileobj=payload, commit_message=message, parent_commit=head)
            except HfHubHTTPError as exc:
                status = exc.response.status_code
                parent_error = status == 400 and "parent" in str(exc).lower() and "commit" in str(exc).lower()
                if not (status in (409, 412) or parent_error) or attempt == self.max_retries:
                    raise
                time.sleep(min(0.05 * 2 ** attempt, 1))
                continue
            self._mirror(key, payload)
            return commit

    def list_files(self, prefix: str) -> list[str]:
        prefix = self.key(prefix).rstrip("/") + "/"
        return sorted(key for key in self.api.list_repo_files(self.repo_id, repo_type="dataset")
                      if key.startswith(prefix))

    def download_file(self, path: str | Path, destination: Path | None = None) -> Path:
        downloaded = self.api.hf_hub_download(self.repo_id, self.key(path), repo_type="dataset")
        if destination is None:
            return Path(downloaded)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(downloaded, destination)
        return destination

    def upload_file(self, source: Path, path: str | Path, message: str):
        self._check_overwrite(path)
        return self.api.upload_file(repo_id=self.repo_id, repo_type="dataset", path_in_repo=self.key(path),
                                    path_or_fileobj=source, commit_message=message)


def get_store() -> LocalStore:
    backend = os.environ.get("LOLWORLDS_STORE", "local").strip().lower()
    if backend == "local":
        return LocalStore()
    if backend != "hf":
        raise ValueError("LOLWORLDS_STORE must be local or hf")
    repo_id = os.environ.get("LOLWORLDS_DATASET", "").strip()
    token = read_token()
    if not repo_id or not token:
        raise ValueError("HF storage needs LOLWORLDS_DATASET and HF_TOKEN or .hf_token")
    return HFStore(repo_id, token)
