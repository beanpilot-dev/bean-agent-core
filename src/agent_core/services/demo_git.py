"""Disposable local origins for the separate, single-process demo deployment."""

import re
import shutil
import tempfile
import time
from pathlib import Path
from threading import Lock

from .workspace import GitService, RepoAuthFailedError, RepoUnreachableError


class DemoGitService(GitService):
    """Resolve only server-generated demo IDs. No upstream or supplied paths."""

    def __init__(self) -> None:
        self._directory = tempfile.TemporaryDirectory(prefix="bean_demo_")
        self.root = Path(self._directory.name)
        self._lock = Lock()
        self._seed = self.root / "seed"
        shutil.copytree(Path(__file__).parents[1] / "demo_seed", self._seed)
        self._git(self._seed, "init", "-b", "main")
        self._configure_git_identity(str(self._seed))
        self._git(self._seed, "add", "data")
        self._git(self._seed, "commit", "-m", "Synthetic demo data")
        self._template = self.root / "template"
        self._git(self._seed, "init", "--bare", "-b", "main", str(self._template))
        self._git(self._seed, "push", str(self._template), "HEAD:main")

    def _git(self, cwd: Path, *args: str) -> None:
        if self._run_git(["git", *args], cwd=str(cwd))[0]:
            raise RepoUnreachableError("Demo initialization failed")

    def validate_request_credentials(self, repo_url: str, token: str | None) -> None:
        if not re.fullmatch(r"demo:[0-9a-f]{32}", repo_url) or token:
            raise RepoAuthFailedError("Invalid demo workspace")

    def provision(self, workspace_id: str) -> None:
        self.validate_request_credentials("demo:" + workspace_id, None)
        target = self.root / ("guest-" + workspace_id)
        with self._lock, tempfile.TemporaryDirectory(dir=self.root) as stage:
            if shutil.disk_usage(self.root).free < 96 * 1024 * 1024:
                raise RepoUnreachableError("Demo capacity reached")
            if target.exists():
                raise RepoUnreachableError("Duplicate demo workspace")
            copy = Path(stage) / "origin"
            shutil.copytree(self._template, copy)
            (copy / "HEAD").touch()
            copy.rename(target)

    def _resolve_credentials(self, repo_url: str, token: str | None) -> tuple[str, None]:
        self.validate_request_credentials(repo_url, token)
        target = self.root / ("guest-" + repo_url[5:])
        with self._lock:
            if not target.is_dir():
                raise RepoUnreachableError("Demo expired. Reload to start over.")
            (target / "HEAD").touch()
        return str(target), None

    def cleanup(self) -> None:
        # Guest sessions expire in 30 minutes. Never reap an active visitor's origin.
        with self._lock:
            for target in self.root.glob("guest-*"):
                if time.time() - (target / "HEAD").stat().st_mtime > 3600:
                    shutil.rmtree(target)
            for lock in (self.root / "cache").glob("*.lock"):
                if time.time() - lock.stat().st_mtime > 7200 and not lock.with_suffix("").exists():
                    lock.unlink(missing_ok=True)

    def close(self) -> None:
        self._directory.cleanup()


def prepare_example(git: DemoGitService, workspace_id: str, user_id: str) -> dict[str, object]:
    """One real pending action for the preloaded trip conversation, never applied here."""
    from .ledger_tools.binding import bind_hosted_preview, hosted_chat_binding
    from .ledger_tools.review import chat_preview
    from .ledger_tools.service import LedgerSession

    git.provision(workspace_id)
    repo_url = "demo:" + workspace_id
    with tempfile.TemporaryDirectory(dir=git.root) as path:
        git.clone(path, repo_url)
        ledger = LedgerSession.from_checkout(path, None, None, False)
        text = (
            '2026-11-30 * "Cover remaining travel advance" #trip\n'
            "  Expenses:Travel             800 CNY\n"
            "  Assets:Receivable:Travel   -800 CNY"
        )
        proposal = ledger.invoke(
            "prepare_change_set",
            {
                "expected_head_sha": ledger.head_sha,
                "operations": [{"op": "insert", "directive": text}],
            },
        )
        preview = chat_preview(proposal, ledger.head_sha, ledger.config)
        binding = hosted_chat_binding(path, user_id, repo_url, ledger.config)
        if not binding or binding["base_head_sha"] != ledger.head_sha:
            raise RepoUnreachableError("Demo preparation failed")
        return {
            "type": "approval_required",
            "pending_action": bind_hosted_preview(preview, binding),
        }
