from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from packaging.requirements import Requirement
import pytest
import yaml

from fake_hf import FakeHfApi
from lolworlds import storage
from tools import deploy_hf


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    contents = {
        "README.md": "Project README", "deploy/space/README.md": "Space README", "deploy/space/Dockerfile": "FROM python:3.12-slim",
        "streamlit_app.py": "app code", "src/lolworlds/storage.py": "storage code",
        "src/lolworlds/scheduler.py": "scheduler code",
        "requirements.txt": "dependencies", "pyproject.toml": "project metadata",
        "reports/models/ingame_wp.json": "frozen in-game metadata",
        "reports/example.md": "report", "predictions/worlds2026.csv": "a\n1\n",
        ".hf_token": "credential-marker", ".hf_token.bak": "secret backup",
        ".riot_api_key": "riot-key-marker", ".odds_api_key": "odds-key-marker",
        ".env": "secret env", ".streamlit/secrets.toml": "secret settings",
        ".venv/library.py": "private venv", "data/models/model.pkl": "model",
        "odds/raw.json": "odds", "frames/raw.json": "frames",
        "tests/fixtures/feed/raw.jsonl": "recorded feed frames",
        "untracked.py": "not tracked",
    }
    for key, text in contents.items():
        path = root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
    tracked = [key for key in contents if key != "untracked.py"]
    monkeypatch.setattr(deploy_hf, "ROOT", root)
    monkeypatch.setattr(deploy_hf.subprocess, "run", lambda *a, **k:
                        SimpleNamespace(stdout=("\0".join(tracked) + "\0").encode()))
    api = FakeHfApi(tmp_path / "hub")
    monkeypatch.setattr(deploy_hf, "HfApi", lambda **kwargs: api)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def bundle(*, out_dir):
        path = out_dir / "lolworlds-models-2026-10-31.tar.gz"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"model bundle")
        return path

    monkeypatch.setattr(deploy_hf.hosting, "bundle", bundle)
    return root, api


def test_deploy_dry_run_lists_sizes_without_secrets_or_untracked_files(deployment, capsys):
    root, api = deployment
    assert deploy_hf.main(["--username", "owner"]) == 0
    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "Space: owner/lolworlds" in output and "Dataset: owner/lolworlds-data" in output
    assert "Space secrets: HF_TOKEN" in output
    assert "Space variables: LOLWORLDS_STORE, LOLWORLDS_DATASET" in output
    assert "space: upload streamlit_app.py (8 bytes)" in output
    assert "models/lolworlds-models-2026-10-31.tar.gz (12 bytes)" in output
    for forbidden in (".hf_token", ".riot_api_key", ".odds_api_key", ".env", "secrets.toml", ".venv/",
                      "data/models", "odds/raw", "frames/raw", "untracked.py", "credential-marker",
                      "riot-key-marker", "odds-key-marker", "fixtures/feed/raw.jsonl"):
        assert forbidden not in output
    assert not api.commits and not api.secrets and not api.variables
    assert api.whoami_calls == 0
    assert not any(item.destination.startswith(("reports/", "predictions/")) for item in deploy_hf.code_files(root))
    assert next(item.source for item in deploy_hf.code_files(root) if item.destination == "README.md") == root / "deploy/space/README.md"


def test_full_deploy_private_repos_secrets_dataset_and_card(deployment, capsys):
    root, api = deployment
    assert deploy_hf.main(["--yes"]) == 0
    assert api.whoami_calls == 1
    assert api.secrets["owner/lolworlds", "HF_TOKEN"] == "credential-marker"
    assert api.variables["owner/lolworlds", "LOLWORLDS_STORE"] == "hf"
    assert api.variables["owner/lolworlds", "LOLWORLDS_DATASET"] == "owner/lolworlds-data"
    assert all(private and exist_ok for _, _, private, exist_ok, _ in api.creations)
    space = next(item for item in api.creations if item[1] == "space")
    assert space[-1] == {"space_sdk": "docker", "space_hardware": "cpu-basic"}
    assert api.contents("README.md", "owner/lolworlds", "space") == b"Space README"
    assert api.contents("reports/models/ingame_wp.json") == b"frozen in-game metadata"
    assert api.contents(storage.PREDICTION_LOG) == b"a\n1\n"
    assert api.contents("models/lolworlds-models-2026-10-31.tar.gz") == b"model bundle"
    initial_prediction_commits = [c for c in api.commits if storage.PREDICTION_LOG in c.files]
    assert len(initial_prediction_commits) == 1
    api.commit("owner/lolworlds-data", {storage.PREDICTION_LOG: b"a\n1\n2\n"})
    assert deploy_hf.main(["--yes", "--username", "owner"]) == 0
    assert api.contents(storage.PREDICTION_LOG) == b"a\n1\n2\n"
    output = capsys.readouterr().out
    assert "https://huggingface.co/spaces/owner/lolworlds" in output
    assert "credential-marker" not in output


@pytest.mark.parametrize("mode", ["--update-code", "--update-models"])
def test_update_modes_scope_and_no_secret_changes(deployment, capsys, mode):
    root, api = deployment
    api.create_repo("owner/lolworlds", repo_type="space", private=True, exist_ok=True)
    assert deploy_hf.main(["--username", "owner", mode, "--yes"]) == 0
    assert not api.secrets and not api.variables
    assert not any(storage.PREDICTION_LOG in c.files for c in api.commits)
    if mode == "--update-code":
        assert all(c.repo_type == "space" for c in api.commits)
        assert not (root / "dist").exists()
    else:
        assert all(c.repo_type == "dataset" for c in api.commits)
        assert set(key for c in api.commits for key in c.files) == {
            "models/lolworlds-models-2026-10-31.tar.gz", "reports/models/ingame_wp.json"}


def test_yes_without_token_errors_before_mutations(deployment, monkeypatch, capsys):
    root, api = deployment
    (root / ".hf_token").unlink()
    with pytest.raises(SystemExit):
        deploy_hf.main(["--yes", "--username", "owner"])
    assert not api.commits and not api.secrets


def test_missing_tracked_runtime_file_stops_deploy_before_any_hub_write(deployment, capsys):
    root, api = deployment
    (root / "src/lolworlds/scheduler.py").unlink()
    assert deploy_hf.main(["--yes", "--username", "owner"]) == 1
    assert not api.commits and not api.secrets
    assert "Missing tracked runtime files: src/lolworlds/scheduler.py" in capsys.readouterr().out


def test_tokenless_default_dry_run_is_offline(deployment, capsys):
    root, api = deployment
    (root / ".hf_token").unlink()
    assert deploy_hf.main([]) == 0
    assert "<username>/lolworlds" in capsys.readouterr().out
    assert api.whoami_calls == 0


def test_http_errors_do_not_display_exception_body(deployment, monkeypatch, capsys):
    _, api = deployment

    def fail(*a, **k):
        raise RuntimeError("credential-marker")

    monkeypatch.setattr(api, "create_repo", fail)
    assert deploy_hf.main(["--yes", "--username", "owner"]) == 1
    captured = capsys.readouterr()
    assert "credential-marker" not in captured.out + captured.err


def test_space_card_and_linux_dependency_markers():
    root = Path(__file__).resolve().parents[1]
    card = yaml.safe_load((root / "deploy/space/README.md").read_text(encoding="utf-8").split("---")[1])
    assert card["sdk"] == "docker" and card["app_port"] == 7860
    dockerfile = (root / "deploy/space/Dockerfile").read_text(encoding="utf-8")
    assert "python:3.12" in dockerfile and "streamlit_app.py" in dockerfile and "7860" in dockerfile
    active = []
    for line in (root / "requirements.txt").read_text().splitlines():
        if not line or line.startswith(("#", " ")) or line == ".":
            continue
        requirement = Requirement(line)
        if requirement.marker is None or requirement.marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64"}):
            active.append(requirement.name.lower())
    assert "huggingface-hub" in active and "streamlit" in active
    assert not {"pywin32", "pypiwin32", "colorama"}.intersection(active)
