"""Offline Hub with immutable snapshots and real compare-and-swap behavior."""
from pathlib import Path
from types import SimpleNamespace

import httpx2
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError


def hub_error(status, cls=HfHubHTTPError):
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://hub.invalid/test"))
    return cls("simulated Hub response", response=response)


class FakeHfApi:
    def __init__(self, cache: Path):
        self.cache = cache
        self.cache.mkdir(parents=True, exist_ok=True)
        self.repos = {}
        self.commits = []
        self.creations = []
        self.secrets = {}
        self.variables = {}
        self.downloads = []
        self.uploads = []
        self.before_upload = None
        self.whoami_calls = 0
        self.create_repo("owner/lolworlds-data", repo_type="dataset", private=True, exist_ok=True)

    def create_repo(self, repo_id, *, repo_type, private, exist_ok, **kwargs):
        self.creations.append((repo_id, repo_type, private, exist_ok, kwargs))
        key = (repo_id, repo_type)
        if key not in self.repos:
            self.repos[key] = SimpleNamespace(private=private, snapshots={"0" * 40: {}}, head="0" * 40)
        return repo_id

    def repo_info(self, repo_id, *, repo_type, **kwargs):
        repo = self.repos[repo_id, repo_type]
        return SimpleNamespace(sha=repo.head, private=repo.private)

    def list_repo_files(self, repo_id, *, repo_type, revision=None):
        repo = self.repos[repo_id, repo_type]
        return sorted(repo.snapshots[revision or repo.head])

    def hf_hub_download(self, repo_id, filename, *, repo_type, revision=None):
        repo = self.repos[repo_id, repo_type]
        self.downloads.append((filename, revision))
        payload = repo.snapshots[revision or repo.head].get(filename)
        if payload is None:
            raise hub_error(404, RemoteEntryNotFoundError)
        dest = self.cache / f"{revision or repo.head}-{filename.replace('/', '_')}"
        dest.write_bytes(payload)
        return str(dest)

    @staticmethod
    def payload(source):
        return source if isinstance(source, bytes) else Path(source).read_bytes()

    def commit(self, repo_id, files, *, repo_type="dataset", message="external writer", parent_commit=None):
        repo = self.repos[repo_id, repo_type]
        if parent_commit is not None and parent_commit != repo.head:
            raise hub_error(412)
        parent, sha = repo.head, f"{len(self.commits) + 1:040x}"
        repo.snapshots[sha] = {**repo.snapshots[parent], **files}
        repo.head = sha
        info = SimpleNamespace(sha=sha, parent=parent, message=message, files=files,
                               repo_id=repo_id, repo_type=repo_type)
        self.commits.append(info)
        return info

    def upload_file(self, *, repo_id, repo_type, path_in_repo, path_or_fileobj,
                    commit_message, parent_commit=None):
        self.uploads.append((path_in_repo, parent_commit))
        if self.before_upload:
            callback, self.before_upload = self.before_upload, None
            callback()
        return self.commit(repo_id, {path_in_repo: self.payload(path_or_fileobj)}, repo_type=repo_type,
                           message=commit_message, parent_commit=parent_commit)

    def create_commit(self, repo_id, *, repo_type, commit_message, operations):
        files = {op.path_in_repo: self.payload(op.path_or_fileobj) for op in operations}
        return self.commit(repo_id, files, repo_type=repo_type, message=commit_message)

    def update_repo_settings(self, repo_id, *, repo_type, private):
        self.repos[repo_id, repo_type].private = private

    def add_space_secret(self, repo_id, key, value):
        self.secrets[repo_id, key] = value

    def add_space_variable(self, repo_id, key, value):
        self.variables[repo_id, key] = value

    def whoami(self):
        self.whoami_calls += 1
        return {"name": "owner"}

    def contents(self, key, repo_id="owner/lolworlds-data", repo_type="dataset"):
        repo = self.repos[repo_id, repo_type]
        return repo.snapshots[repo.head][key]
