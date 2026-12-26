"""Plan or deploy a private CPU Basic Space and its private state dataset.

No writes to Hugging Face without --yes. --username makes a dry run entirely
offline; without it, whoami resolves the owner when a token is available.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import subprocess
import sys

from huggingface_hub import CommitOperationAdd, HfApi

from lolworlds import hosting, storage

ROOT = Path(__file__).resolve().parents[1]
DENIED_DIRS = {".git", ".venv", "venv", ".aws", ".tmp-cache", ".tmp-test", "data", "dist",
               "odds", "frames", "__pycache__", ".pytest_cache", ".tournament_cache", ".rolling_cache"}
SECRET_NAMES = {".hf_token", ".riot_api_key", ".odds_api_key", "secrets.toml", "credentials", "credentials.json"}
REQUIRED_CODE = {"streamlit_app.py", "pyproject.toml", "requirements.txt",
                 "src/lolworlds/storage.py", "src/lolworlds/scheduler.py"}


@dataclass(frozen=True)
class Upload:
    source: Path
    destination: str

    @property
    def size(self) -> int:
        return self.source.stat().st_size


def safe_file(root: Path, relative: str) -> bool:
    parts = PurePosixPath(relative.replace("\\", "/")).parts
    if not parts or ".." in parts or PurePosixPath(relative).is_absolute():
        return False
    lower = [p.lower() for p in parts]
    if any(p in DENIED_DIRS or p in SECRET_NAMES or p.startswith(".env")
           or any(p.startswith(secret + ".") for secret in SECRET_NAMES) for p in lower):
        return False
    path = root / relative
    return (path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve())
            and path.suffix.lower() not in {".pem", ".key", ".p12", ".pfx", ".parquet", ".gz"})


def code_files(root: Path = ROOT) -> list[Upload]:
    tracked = subprocess.run(["git", "ls-files", "--cached", "-z"], cwd=root, check=True,
                             capture_output=True).stdout.decode("utf-8").split("\0")
    files = {key: root / key for key in tracked if safe_file(root, key)
             and PurePosixPath(key).parts[0] not in {"predictions", "reports", "tests"}}
    # The Space card replaces the project's README; keep the original in git.
    if not safe_file(root, "deploy/space/README.md"):
        raise ValueError("missing or unsafe Space card")
    files["README.md"] = root / "deploy/space/README.md"
    # Docker Space (HF retired the Streamlit SDK type): the Dockerfile runs streamlit_app.py
    if not safe_file(root, "deploy/space/Dockerfile"):
        raise ValueError("missing or unsafe Space Dockerfile")
    files["Dockerfile"] = root / "deploy/space/Dockerfile"
    return [Upload(path, key) for key, path in sorted(files.items())]


def dataset_files(root: Path = ROOT, *, models_only: bool = False) -> list[Upload]:
    bundled = hosting.bundle(out_dir=root / "dist")
    uploads = [Upload(bundled, f"models/{bundled.name}")]
    prefixes = ("reports/models",) if models_only else ("predictions", "reports")
    for prefix in prefixes:
        for path in sorted((root / prefix).rglob("*")):
            relative = path.relative_to(root).as_posix()
            if safe_file(root, relative):
                uploads.append(Upload(path, relative))
    return uploads


def print_plan(space_id: str, dataset_id: str, code: list[Upload], dataset: list[Upload],
               *, mode: str, echo=print) -> None:
    echo(f"Space: {space_id} (private, Docker + Streamlit, cpu-basic)")
    echo(f"Dataset: {dataset_id} (private)")
    if mode == "all":
        echo("Create/ensure private dataset and private Space (exist_ok).")
        echo("Space secrets: HF_TOKEN")
        echo("Space variables: LOLWORLDS_STORE, LOLWORLDS_DATASET")
    else:
        echo(f"Update {mode} only; no Space secrets or variables changed.")
    for target, uploads in (("dataset", dataset), ("space", code)):
        for upload in uploads:
            action = "append-only seed" if upload.destination == storage.PREDICTION_LOG else "upload"
            echo(f"{target}: {action} {upload.destination} ({upload.size} bytes)")


def deploy(api: HfApi, token: str, space_id: str, dataset_id: str,
           code: list[Upload], dataset: list[Upload], *, mode: str, root: Path = ROOT) -> None:
    if mode == "all":
        api.create_repo(dataset_id, repo_type="dataset", private=True, exist_ok=True)
        api.create_repo(space_id, repo_type="space", private=True, exist_ok=True,
                        space_sdk="docker", space_hardware="cpu-basic")
        # exist_ok alone does not make an existing public repository private.
        for repo_id, kind in ((dataset_id, "dataset"), (space_id, "space")):
            api.update_repo_settings(repo_id, repo_type=kind, private=True)
        api.add_space_secret(space_id, "HF_TOKEN", token)
        api.add_space_variable(space_id, "LOLWORLDS_STORE", "hf")
        api.add_space_variable(space_id, "LOLWORLDS_DATASET", dataset_id)
    for repo_id, kind, uploads in ((dataset_id, "dataset", dataset), (space_id, "space", code)):
        if uploads and not api.repo_info(repo_id, repo_type=kind).private:
            raise ValueError("deployment requires a private repository")
    store = storage.HFStore(dataset_id, token, api=api, root=root)
    # Publish the bundle last, so a daily job cannot mistake a partially seeded
    # dataset (missing frozen report/model metadata) for a completed deployment.
    for upload in sorted(dataset, key=lambda item: item.destination.startswith("models/")):
        message = f"Seed deployment state: {upload.destination}"
        if upload.destination.startswith("predictions/") and upload.destination.endswith(".csv"):
            with upload.source.open(encoding="utf-8", newline="") as stream:
                store.seed_csv(upload.destination, stream.read(), message)
        else:
            store.upload_file(upload.source, upload.destination, message)
    if code:
        api.create_commit(space_id, repo_type="space", commit_message="Deploy lolworlds Space code",
                          operations=[CommitOperationAdd(path_in_repo=u.destination, path_or_fileobj=u.source)
                                      for u in code])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="perform the planned Hub writes")
    parser.add_argument("--username", help="Hub user/organization; default: authenticated whoami name")
    parser.add_argument("--space-name", default="lolworlds")
    parser.add_argument("--dataset-name", default="lolworlds-data")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--update-code", action="store_true", help="upload tracked code only")
    modes.add_argument("--update-models", action="store_true", help="upload bundle and reports/models only")
    args = parser.parse_args(argv)
    mode = "code" if args.update_code else "models" if args.update_models else "all"
    token = storage.read_token(ROOT)
    if args.yes and not token:
        parser.error("a Hugging Face write token is required")
    try:
        api = HfApi(token=token) if token else None
        username = args.username or (api.whoami()["name"] if api is not None else "<username>")
        if username == "<username>":
            print("Owner unresolved: pass --username for exact repository IDs in an offline dry run.")
        space_id, dataset_id = f"{username}/{args.space_name}", f"{username}/{args.dataset_name}"
        code = [] if mode == "models" else code_files(ROOT)
        dataset = [] if mode == "code" else dataset_files(ROOT, models_only=mode == "models")
        print("DEPLOY" if args.yes else "DRY RUN (no Hub writes)")
        print_plan(space_id, dataset_id, code, dataset, mode=mode)
        missing = REQUIRED_CODE - {upload.destination for upload in code} if mode != "models" else set()
        if missing:
            print("Missing tracked runtime files: " + ", ".join(sorted(missing)))
            print("Stage the intended source files in git before deploying code.")
            if args.yes:
                return 1
        if args.yes:
            deploy(api, token, space_id, dataset_id, code, dataset, mode=mode, root=ROOT)
        print(f"Space URL: https://huggingface.co/spaces/{space_id}")
        return 0
    except Exception as exc:
        # Do not print arbitrary HTTP exception bodies, request objects or tokens.
        print(f"Deployment failed ({type(exc).__name__}); no credentials displayed.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
