"""GitService — deterministic Git operations for ledger workspaces.

Handles clone, pull, fetch, push, commit, and cleanup. Token is
configured via GIT_ASKPASS to prevent credential leaks into .git/config.
"""

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from threading import BoundedSemaphore

from filelock import FileLock

from .git_index import staged_files_match
from .read_versions import ReadVersions
from .timing import stage_timer
from .types import LedgerConfig

logger = logging.getLogger(__name__)


class GitServiceError(Exception):
    """Unrecoverable Git operation failure."""


class RepoUnreachableError(GitServiceError):
    """Repository not found or network error."""


class RepoAuthFailedError(GitServiceError):
    """Token is invalid or expired."""


class PushRejectedError(GitServiceError):
    """Push failed — remote conflict or permission issue."""

    def __init__(self, message: str, *, failure_code: str | None = None):
        super().__init__(message)
        self.failure_code = failure_code


class GitService(ABC):
    """Deterministic Git operations for ledger workspaces.

    Deployment mode is selected once by ``from_environment``. Git operations
    never inspect environment variables or infer mode from missing credentials.
    """

    _local_git_env: dict[str, str] | None = None

    @classmethod
    def from_environment(cls, mode: str, local_repo_url: str) -> "GitService":
        mode = mode.strip().lower()
        local_repo_url = local_repo_url.strip()
        if mode == "cloud":
            return CloudGitService()
        if mode == "local":
            if not local_repo_url:
                raise ValueError("LOCAL_REPO_URL is required when AGENT_MODE=local")
            repo_path = Path(local_repo_url).expanduser().resolve()
            if not repo_path.is_dir():
                raise ValueError(f"LOCAL_REPO_URL does not exist: {repo_path}")
            if not (
                (repo_path / ".git").is_dir()
                or (repo_path / "HEAD").is_file()
                and (repo_path / "objects").is_dir()
            ):
                raise ValueError(f"LOCAL_REPO_URL is not a Git repository: {repo_path}")
            return LocalGitService(str(repo_path))
        raise ValueError("AGENT_MODE must be either 'local' or 'cloud'")

    @abstractmethod
    def validate_request_credentials(self, repo_url: str, token: str | None) -> None:
        """Validate request credentials before orchestration starts."""

    @abstractmethod
    def _resolve_credentials(self, repo_url: str, token: str | None) -> tuple[str, str | None]:
        """Return the repository URL and token used by Git operations."""

    def effective_repo_url(self, repo_url: str, token: str | None) -> str:
        """Return the repository URL selected by the constructed service."""
        effective_url, _ = self._resolve_credentials(repo_url, token)
        return effective_url

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _run_git(args: list[str], cwd: str, askpass: Path | None = None) -> tuple[int, str, str]:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        if askpass:
            env["GIT_ASKPASS"] = str(askpass)
        started = time.monotonic()
        try:
            result = subprocess.run(
                args, cwd=cwd, capture_output=True, text=True, env=env, timeout=60
            )
        except subprocess.TimeoutExpired:
            raise RepoUnreachableError("Repository operation timed out") from None
        action = (
            args[1]
            if len(args) > 1 and args[1] in {"clone", "pull", "fetch", "reset", "push"}
            else "local"
        )
        logger.info(
            "git_operation completed operation=%s duration_ms=%s status_code=%s",
            action,
            int((time.monotonic() - started) * 1000),
            result.returncode,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()

    @staticmethod
    def _configure_git_askpass(_workspace: str, token: str) -> Path:
        """Write a GIT_ASKPASS helper script so the token never touches URL or .git/config."""
        fd, askpass_name = tempfile.mkstemp(prefix="agent-git-askpass-")
        os.close(fd)
        askpass = Path(askpass_name)
        quoted_token = shlex.quote(token)
        askpass.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            '  *Username*) echo "oauth2" ;;\n'
            f"  *) echo {quoted_token} ;;\n"
            "esac\n"
        )
        askpass.chmod(0o700)
        return askpass

    @staticmethod
    def _configure_git_identity(workspace: str) -> None:
        subprocess.run(
            ["git", "config", "user.email", "agent@local"],
            cwd=workspace,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Finance Agent"],
            cwd=workspace,
            capture_output=True,
        )

    @staticmethod
    def _cleanup_askpass(askpass: Path | None) -> None:
        if askpass and askpass.exists():
            askpass.unlink(missing_ok=True)

    @staticmethod
    def _classify_clone_error(stderr: str) -> GitServiceError:
        msg = stderr.lower()
        if "not found" in msg:
            return RepoUnreachableError(stderr.strip())
        if "auth" in msg or "401" in msg or "403" in msg or "credential" in msg:
            return RepoAuthFailedError(stderr.strip())
        if "could not resolve" in msg or "unable to access" in msg:
            return RepoUnreachableError(stderr.strip())
        return RepoUnreachableError(stderr.strip())

    @staticmethod
    def _has_commits(workspace: str) -> bool:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=workspace,
            capture_output=True,
            text=True,
        )
        return result.returncode == 0

    def _remote_reset_target(self, workspace: str) -> str | None:
        rc, out, _ = self._run_git(
            ["git", "symbolic-ref", "--quiet", "refs/remotes/origin/HEAD"],
            cwd=workspace,
        )
        if rc == 0 and out:
            return out

        rc, out, err = self._run_git(
            ["git", "for-each-ref", "--format=%(refname)", "refs/remotes/origin"],
            cwd=workspace,
        )
        if rc != 0:
            raise GitServiceError(f"git remote ref lookup failed: {err}")
        remote_refs = [
            line.strip()
            for line in out.splitlines()
            if line.strip() and not line.strip().endswith("/HEAD")
        ]
        if len(remote_refs) == 1:
            return remote_refs[0]
        if not remote_refs:
            return None
        return "origin/HEAD"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def clone(
        self,
        workspace: str,
        repo_url: str,
        token: str | None = None,
        branch: str | None = None,
    ) -> str:
        """Clone repo_url into workspace.

        Returns a status string: "CLONED" or raises GitServiceError.
        """
        os.makedirs(workspace, exist_ok=True)
        effective_url, effective_token = self._resolve_credentials(repo_url, token)
        askpass = None

        try:
            if effective_token:
                askpass = self._configure_git_askpass(workspace, effective_token)

            logger.info("Cloning repository into workspace")
            clone_args = ["git", "clone"]
            if branch:
                clone_args.extend(["--branch", self._validate_branch(branch)])
            clone_args.extend([effective_url, "."])
            rc, _, err = self._run_git(clone_args, cwd=workspace, askpass=askpass)
            if rc != 0:
                raise self._classify_clone_error(err)
            if branch:
                # git clone --branch also accepts tags and can leave a detached HEAD.
                self._require_branch(workspace, branch)

            self._configure_git_identity(workspace)
            logger.info("Clone complete")
            return "CLONED"
        finally:
            self._cleanup_askpass(askpass)

    def _require_branch(self, workspace: str, branch: str) -> None:
        rc, ref, _ = self._run_git(["git", "symbolic-ref", "-q", "HEAD"], cwd=workspace)
        if rc or ref.strip() != f"refs/heads/{self._validate_branch(branch)}":
            raise GitServiceError("Repository branch is unavailable")

    def ensure_workspace(self, workspace: str, repo_url: str, token: str | None = None) -> str:
        """Ensure workspace is a valid git repo and up to date.

        - If no .git: clone from repo_url.
        - If .git exists: git pull (fetch + merge, non-destructive).

        Returns a status string: CLONED, PULLED:..., or raises GitServiceError.
        """
        is_git_repo = os.path.isdir(os.path.join(workspace, ".git"))

        if not is_git_repo:
            return self.clone(workspace, repo_url, token)

        # Pull latest
        logger.info("Pulling latest")
        _, effective_token = self._resolve_credentials(repo_url, token)
        askpass = None
        try:
            if effective_token:
                askpass = self._configure_git_askpass(workspace, effective_token)
            rc, out, err = self._run_git(
                ["git", "pull", "--ff-only"], cwd=workspace, askpass=askpass
            )
            if rc != 0:
                logger.warning("git pull failed")
                return f"PULL_FAILED: {err}"
            return f"PULLED: {out or 'already up to date'}"
        finally:
            self._cleanup_askpass(askpass)

    def fetch_reset(
        self,
        workspace: str,
        repo_url: str,
        token: str | None = None,
        branch: str | None = None,
    ) -> str:
        """Fetch origin and reset hard to origin/HEAD. Fast cache refresh.

        Returns status string or raises GitServiceError.
        """
        _, effective_token = self._resolve_credentials(repo_url, token)
        askpass = None
        try:
            if effective_token:
                askpass = self._configure_git_askpass(workspace, effective_token)

            fetch = ["git", "fetch", "origin"]
            if branch:
                self._require_branch(workspace, branch)
                # A broad fetch may leave stale remote-tracking refs after deletion.
                fetch.append(f"refs/heads/{self._validate_branch(branch)}")
            rc, _, err = self._run_git(fetch, cwd=workspace, askpass=askpass)
            if rc != 0:
                raise self._classify_clone_error(err)

            reset_target = "FETCH_HEAD" if branch else self._remote_reset_target(workspace)
            if reset_target is None:
                if not self._has_commits(workspace):
                    return "REFRESHED_EMPTY"
                raise GitServiceError("git reset failed: remote has no refs")

            rc2, _, err2 = self._run_git(["git", "reset", "--hard", reset_target], cwd=workspace)
            if rc2 != 0:
                raise GitServiceError(f"git reset failed: {err2}")

            return "REFRESHED"
        finally:
            self._cleanup_askpass(askpass)

    def push(
        self, workspace: str, repo_url: str, token: str | None = None,
        expected_parent: str | None = None,
    ) -> str:
        """Publish one reviewed child with a lease, or provision an initial branch."""
        _, effective_token = self._resolve_credentials(repo_url, token)
        askpass = None
        try:
            if effective_token:
                askpass = self._configure_git_askpass(workspace, effective_token)
            if expected_parent is not None:
                # A normal fast-forward could recreate a deleted branch or
                # undo a remote rewind between the fresh checkout and push.
                rc, ref, _ = self._run_git(
                    ["git", "symbolic-ref", "--quiet", "HEAD"], cwd=workspace
                )
                status, base, _ = self._run_git(
                    ["git", "rev-parse", "--verify", "HEAD^"], cwd=workspace
                )
                matches = (
                    not status and base == expected_parent if expected_parent else bool(status)
                )
                if rc or not matches or not ref.startswith("refs/heads/"):
                    raise PushRejectedError(
                        "Reviewed branch changed", failure_code="PUBLICATION_CONFLICT"
                    )
                push_args = [
                    "git", "push", "--porcelain", "--no-follow-tags", "--recurse-submodules=no",
                    f"--force-with-lease={ref}:{expected_parent}", "origin", f"HEAD:{ref}",
                ]
            else:
                has_upstream, _, _ = self._run_git(
                    ["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"],
                    cwd=workspace,
                )
                push_args = (
                    ["git", "push"]
                    if has_upstream == 0
                    else ["git", "push", "-u", "origin", "HEAD"]
                )
            rc, out, _ = self._run_git(push_args, cwd=workspace, askpass=askpass)
            if rc != 0:
                code = "PUBLICATION_UNCONFIRMED"
                if expected_parent and any(line.startswith("!\t") for line in out.splitlines()):
                    code = "PUBLICATION_CONFLICT" if "(stale info)" in out else "PUSH_REJECTED"
                raise PushRejectedError("Push failed", failure_code=code)
            logger.info("Push complete")
            return "PUSHED: ok"
        except RepoUnreachableError:
            raise PushRejectedError(
                "Publication outcome unknown", failure_code="PUBLICATION_UNCONFIRMED"
            ) from None
        finally:
            self._cleanup_askpass(askpass)

    def commit_and_push(
        self,
        workspace: str,
        message: str,
        repo_url: str,
        token: str | None = None,
        paths: Sequence[str] | None = None,
    ) -> dict[str, object]:
        """Stage validated repository-relative paths, commit, and push.

        Callers that omit ``paths`` retain the legacy ``data/`` staging scope.
        Explicit paths are treated as literal Git pathspecs so configured
        sidecar names cannot expand to unrelated repository files.

        Result keys:
            ok (bool)           — True if commit succeeded
            error (str|None)    — error message if ok=False
            push (str|None)     — push status (PUSHED:... or PUSH_FAILED:...)
            commit_sha (str|None) — local commit SHA when commit succeeds
        """
        stage_paths = self._validated_stage_paths(paths)
        expected_parent = None
        if paths is not None:
            base = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"], cwd=workspace,
                env=self._local_git_env, capture_output=True, text=True, check=False,
            )
            expected_parent = base.stdout.strip()
            if base.returncode or not re.fullmatch(r"[a-f0-9]{40}", expected_parent):
                return {
                    "ok": False, "error": "No base revision", "push": None,
                    "failure_code": "LOCAL_COMMIT_FAILED",
                }
        stage = subprocess.run(
            ["git", "add", "--all", "--", *[f":(literal){path}" for path in stage_paths]],
            cwd=workspace,
            env=self._local_git_env,
            capture_output=True,
            text=True,
        )
        if stage.returncode != 0:
            logger.error("git add failed")
            return {
                "ok": False, "error": stage.stderr.strip(), "push": None,
                "failure_code": "LOCAL_COMMIT_FAILED",
            }
        if paths is not None and not staged_files_match(
            workspace, stage_paths, self._local_git_env
        ):
            logger.error("git staged write set differs from validated content")
            return {
                "ok": False, "error": "Git changed the reviewed write set", "push": None,
                "failure_code": "LOCAL_COMMIT_FAILED",
            }
        started = time.monotonic()
        result = subprocess.run(
            ["git", "-c", "core.hooksPath=" + os.devnull, "commit", "-m", message],
            cwd=workspace,
            env=self._local_git_env,
            capture_output=True,
            text=True,
        )
        logger.info(
            "git_local_commit completed duration_ms=%s", int((time.monotonic() - started) * 1000)
        )
        if result.returncode != 0:
            logger.error("git commit failed")
            return {
                "ok": False, "error": result.stderr.strip(), "push": None,
                "failure_code": "LOCAL_COMMIT_FAILED",
            }

        logger.info("git commit ok")
        commit_sha_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=workspace,
            env=self._local_git_env,
            capture_output=True,
            text=True,
            check=False,
        )
        commit_sha = commit_sha_result.stdout.strip() if commit_sha_result.returncode == 0 else None
        try:
            push_status = self.push(workspace, repo_url, token, expected_parent)
        except PushRejectedError as e:
            logger.warning("git push failed")
            return {
                "ok": True,
                "error": None,
                "push": f"PUSH_FAILED: {e}",
                "commit_sha": commit_sha,
                **({"failure_code": e.failure_code} if e.failure_code else {}),
            }

        return {
            "ok": True,
            "error": None,
            "push": push_status,
            "commit_sha": commit_sha,
        }

    @staticmethod
    def _validated_stage_paths(paths: Sequence[str] | None) -> tuple[str, ...]:
        """Return non-empty, normalized repository-relative Git paths."""
        if isinstance(paths, str):
            raise ValueError("Git staging paths must be provided as a path sequence")
        requested = ("data",) if paths is None else tuple(paths)
        if not requested:
            raise ValueError("At least one repository-relative path is required")

        validated: list[str] = []
        for path in requested:
            if not isinstance(path, str) or not path or path != path.strip():
                raise ValueError("Git staging paths must be non-empty strings")
            if "\x00" in path or "\n" in path or "\r" in path or "\\" in path:
                raise ValueError("Git staging paths must be repository-relative POSIX paths")
            candidate = PurePosixPath(path)
            if candidate.is_absolute() or any(part in {".", ".."} for part in path.split("/")):
                raise ValueError("Git staging paths must stay within the repository")
            normalized = candidate.as_posix().rstrip("/")
            if not normalized or normalized == ".":
                raise ValueError("Git staging paths must name repository content")
            if normalized not in validated:
                validated.append(normalized)
        return tuple(validated)

    @staticmethod
    def _validate_branch(branch: str) -> str:
        """Accept one safe branch name and reject ref/path injection."""
        if not isinstance(branch, str) or not branch or branch != branch.strip():
            raise ValueError("branch must be a non-empty name")
        if branch.startswith(("/", "-")) or ".." in branch or "\\" in branch:
            raise ValueError("branch must be a repository branch name")
        if any(char in branch for char in ("\x00", "\n", "\r", " ", "~", "^", ":", "?", "*", "[")):
            raise ValueError("branch must be a repository branch name")
        if branch.startswith("refs/"):
            if not branch.startswith("refs/heads/"):
                raise ValueError("branch must be a repository branch name")
            branch = branch.removeprefix("refs/heads/")
        if not branch or branch.startswith("heads/"):
            raise ValueError("branch must be a repository branch name")
        return branch

    @staticmethod
    def destroy(workspace: str) -> None:
        """Remove workspace directory tree. Graceful — ignores missing paths."""
        shutil.rmtree(workspace, ignore_errors=True)

    @staticmethod
    def copy(workspace: str, target: str) -> None:
        """Copy workspace to target path (for write isolation)."""
        if os.path.exists(target):
            shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(workspace, target, symlinks=True)


class CloudGitService(GitService):
    """Git service for OAuth-authenticated cloud repositories."""

    def validate_request_credentials(self, repo_url: str, token: str | None) -> None:
        if not repo_url.strip():
            raise RepoAuthFailedError("Cloud repository URL is required")
        if not repo_url.startswith("https://"):
            raise RepoAuthFailedError("Cloud repository URL must use HTTPS")
        if not token or not token.strip():
            raise RepoAuthFailedError("Cloud repository OAuth token is required")

    def _resolve_credentials(self, repo_url: str, token: str | None) -> tuple[str, str | None]:
        self.validate_request_credentials(repo_url, token)
        return repo_url, token


class LocalGitService(GitService):
    """Git service for a repository path selected at startup."""

    def __init__(self, local_repo_url: str):
        self._local_repo_url = local_repo_url

    def validate_request_credentials(self, repo_url: str, token: str | None) -> None:
        return None

    def _resolve_credentials(self, repo_url: str, token: str | None) -> tuple[str, str | None]:
        return self._local_repo_url, None


# ---------------------------------------------------------------------------
# CachedWorkspaceManager — TTL-based repo clone cache
# ---------------------------------------------------------------------------


class CacheLockTimeoutError(Exception):
    """Could not acquire cache lock within the timeout window."""


class CachedWorkspaceManager:
    """TTL-based cache for git workspace clones with per-user keying.

    Caches clones in /tmp/bean_cache/{sha256(user_id:repo_url)[:16]}/ with
    sibling .meta timestamp files for TTL eviction and .lock files for
    concurrent-request safety.

    All consumers work on isolated copies. Read-only consumers can opt in to
    reusing validation of identical inputs after the copy and policy check.

    Token is never persisted — passed fresh on every acquire() call.
    """

    CACHE_ROOT: str = "/tmp/bean_cache"

    def __init__(self, git_service: GitService, ttl_seconds: int, read_freshness_seconds: int = 0):
        self._git_service = git_service
        self._ttl_seconds = ttl_seconds
        self._versions = ReadVersions(ttl_seconds)
        self._read_freshness_seconds = max(0, read_freshness_seconds)
        # One separate worker, no queued submissions: foreground ledger capacity stays available.
        self._background_capacity = BoundedSemaphore(1)
        self._background = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-refresh")
        self._closed = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _identity(
        user_id: str, repo_url: str, branch: str | None,
        github_repository_id: str | None,
    ) -> bytes:
        # Keep the full identity for in-memory snapshots. Numeric IDs distinguish
        # recreated repositories and explicit branches differ from remote HEAD.
        raw = json.dumps([user_id, repo_url, branch, github_repository_id], separators=(",", ":"))
        return hashlib.sha256(raw.encode()).digest()

    def bind_read(
        self, workspace: str, user_id: str, repo_url: str, token: str | None,
        branch: str | None, github_repository_id: str | None, config: LedgerConfig,
    ) -> None:
        if isinstance(self._git_service, CloudGitService) and not (branch and github_repository_id):
            return
        origin = self._git_service.effective_repo_url(repo_url, token)
        key = self._identity(user_id, origin, branch, github_repository_id)
        self._versions.bind(workspace, key, branch, config)

    @staticmethod
    def _cache_key(
        user_id: str, repo_url: str, branch: str | None = None,
        github_repository_id: str | None = None,
    ) -> str:
        return CachedWorkspaceManager._identity(
            user_id, repo_url, branch, github_repository_id
        ).hex()[:16]

    def _cache_path(self, key: str) -> str:
        return f"{self.CACHE_ROOT}/{key}"

    def _meta_path(self, key: str) -> str:
        return f"{self.CACHE_ROOT}/{key}.meta"

    def _is_valid(self, key: str) -> bool:
        if self._ttl_seconds == 0:
            return False
        if self._ttl_seconds == -1:
            return os.path.isdir(os.path.join(self._cache_path(key), ".git"))
        meta = Path(self._meta_path(key))
        if not meta.exists():
            return False
        cache_dir = self._cache_path(key)
        if not os.path.isdir(os.path.join(cache_dir, ".git")):
            return False
        age = time.time() - meta.stat().st_mtime
        return age < self._ttl_seconds

    def _touch(self, key: str) -> None:
        meta = Path(self._meta_path(key))
        meta.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(str(time.time()))

    def _state(self, key: str) -> dict[str, object]:
        try:
            state = json.loads(Path(f"{self._meta_path(key)}.state").read_text())
            return state if isinstance(state, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_state(self, key: str, observed_at: float | None = None) -> None:
        Path(f"{self._meta_path(key)}.state").write_text(
            json.dumps(
                {
                    "generation": uuid.uuid4().hex,
                    "observed_at": observed_at,
                }
            )
        )

    def _recent(self, key: str) -> bool:
        observed = self._state(key).get("observed_at")
        return (
            self._read_freshness_seconds > 0
            and self._is_valid(key)
            and isinstance(observed, (int, float))
            and 0 <= time.time() - observed < self._read_freshness_seconds
        )

    def invalidate(
        self, user_id: str, repo_url: str, token: str | None = None, branch: str | None = None,
        *, github_repository_id: str | None = None,
    ) -> None:
        origin = self._git_service.effective_repo_url(repo_url, token)
        identity = self._identity(user_id, origin, branch, github_repository_id)
        self._versions.invalidate(identity)
        key = identity.hex()[:16]
        os.makedirs(self.CACHE_ROOT, exist_ok=True)
        with FileLock(f"{self._cache_path(key)}.lock", timeout=30):
            self._save_state(key)

    def close(self) -> None:
        self._closed = True
        self._versions.invalidate()
        self._background.shutdown(wait=True)

    def _schedule_refresh(
        self, key: str, repo_url: str, token: str | None, branch: str | None
    ) -> None:
        if self._closed or not self._background_capacity.acquire(blocking=False):
            return
        try:
            self._background.submit(self._refresh_candidate, key, repo_url, token, branch)
        except RuntimeError:
            self._background_capacity.release()

    def _refresh_candidate(
        self, key: str, repo_url: str, token: str | None, branch: str | None
    ) -> None:
        state = {}
        candidate = None
        started = time.monotonic()
        try:
            candidate = tempfile.mkdtemp(prefix="bean_cache_refresh_")
            lock = FileLock(f"{self._cache_path(key)}.lock", timeout=30)
            with lock:
                state = self._state(key)
                if not self._is_valid(key) or not state.get("generation"):
                    return
                self._git_service.copy(self._cache_path(key), candidate)
            observed = time.time()
            self._refresh(candidate, repo_url, token, branch)
            with lock:
                if self._state(key).get("generation") != state["generation"]:
                    return
                shutil.rmtree(self._cache_path(key))
                os.replace(candidate, self._cache_path(key))
                self._touch(key)
                self._save_state(key, observed)
            logger.info(
                "workspace_background_refresh completed duration_ms=%s",
                int((time.monotonic() - started) * 1000),
            )
        except RepoAuthFailedError:
            with FileLock(f"{self._cache_path(key)}.lock", timeout=30):
                # Do not invalidate a newer authorized generation.
                if self._state(key).get("generation") == state.get("generation"):
                    self._save_state(key)
            logger.warning("workspace_background_refresh failed reason=repository_authorization")
        except Exception:
            logger.warning("workspace_background_refresh failed reason=refresh_unavailable")
        finally:
            if candidate is not None:
                shutil.rmtree(candidate, ignore_errors=True)
            self._background_capacity.release()

    def _refresh(
        self,
        cache_path: str,
        repo_url: str,
        token: str | None,
        branch: str | None = None,
    ) -> None:
        """Pull latest, falling back to fetch+reset on fast-forward failure."""
        if branch:
            # A bound cache never follows a configured upstream.
            self._git_service.fetch_reset(cache_path, repo_url, token, branch)
            return
        _, effective_token = self._git_service._resolve_credentials(repo_url, token)
        askpass = None
        try:
            if effective_token:
                askpass = self._git_service._configure_git_askpass(cache_path, effective_token)
            rc, _, err = self._git_service._run_git(
                ["git", "pull", "--ff-only"], cwd=cache_path, askpass=askpass
            )
            if rc != 0:
                logger.warning("git pull --ff-only failed, falling back to fetch+reset")
                self._git_service.fetch_reset(cache_path, repo_url, token)
        finally:
            self._git_service._cleanup_askpass(askpass)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def acquire(
        self,
        user_id: str,
        repo_url: str,
        token: str | None = None,
        branch: str | None = None,
        *,
        github_repository_id: str | None = None,
    ) -> str:
        """Get a fresh cache workspace path for (user_id, repo_url).

        Under a per-cache-key file lock:
        - If the entry is missing or TTL-expired: fresh clone.
        - Otherwise: git pull --ff-only (fallback: fetch+reset).
        - Updates the .meta access timestamp.

        Returns the cache directory path. The caller must NOT mutate this
        directory — for write operations, use GitService.copy() to create
        a per-request workspace first.
        """
        effective_repo_url = self._git_service.effective_repo_url(repo_url, token)
        key = self._cache_key(user_id, effective_repo_url, branch, github_repository_id)
        cache_path = self._cache_path(key)
        lock_path = f"{cache_path}.lock"

        os.makedirs(self.CACHE_ROOT, exist_ok=True)

        lock = FileLock(lock_path, timeout=30)
        try:
            with lock:
                self._acquire_locked(key, cache_path, repo_url, token, branch)
        except TimeoutError:
            raise CacheLockTimeoutError(
                f"Timed out waiting for cache lock on key={key} (cache_path={cache_path})"
            )

        return cache_path

    def acquire_and_copy(
        self,
        user_id: str,
        repo_url: str,
        token: str | None,
        destination: str,
        branch: str | None = None,
        *,
        github_repository_id: str | None = None,
        read_recent: bool = False,
        admitted_at: float | None = None,
    ) -> str:
        """Refresh and snapshot a cache entry under one per-key lock.

        The lock remains held while copying, so another request cannot reset a
        same-key repository halfway through a request snapshot.
        """

        effective_repo_url = self._git_service.effective_repo_url(repo_url, token)
        key = self._cache_key(user_id, effective_repo_url, branch, github_repository_id)
        cache_path = self._cache_path(key)
        os.makedirs(self.CACHE_ROOT, exist_ok=True)
        try:
            snapshot_lock = FileLock(f"{cache_path}.lock", timeout=30)
            with stage_timer("cache_lock_wait"):
                held_lock = snapshot_lock.acquire()
            with held_lock:
                recent = read_recent and self._recent(key)
                observed = self._state(key).get("observed_at")
                overlapping = (
                    read_recent
                    and self._read_freshness_seconds > 0
                    and admitted_at is not None
                    and self._is_valid(key)
                    and isinstance(observed, (int, float))
                    and observed >= admitted_at
                )
                if not (recent or overlapping):
                    self._acquire_locked(key, cache_path, repo_url, token, branch)
                with stage_timer("workspace_copy"):
                    self._git_service.copy(cache_path, destination)
        except TimeoutError as error:
            raise CacheLockTimeoutError(
                f"Timed out waiting for cache lock on key={key} (cache_path={cache_path})"
            ) from error
        logger.info("workspace_snapshot ready reused=%s", bool(recent or overlapping))
        if self._read_freshness_seconds > 0 and read_recent and (recent or overlapping):
            self._schedule_refresh(key, repo_url, token, branch)
        return destination

    def _acquire_locked(
        self,
        key: str,
        cache_path: str,
        repo_url: str,
        token: str | None,
        branch: str | None,
    ) -> None:
        observed = time.time()
        # Any required refresh invalidates older candidates/readiness before I/O.
        self._save_state(key)
        if not self._is_valid(key):
            logger.info("Cache miss or expired for key=%s", key)
            if os.path.exists(cache_path):
                shutil.rmtree(cache_path, ignore_errors=True)
            self._git_service.clone(cache_path, repo_url, token, branch)
        else:
            logger.info("Cache hit for key=%s, refreshing", key)
            self._refresh(cache_path, repo_url, token, branch)
        self._touch(key)
        self._save_state(key, observed)

    def cleanup_expired(self, *, idle_only: bool = False) -> None:
        """Remove all expired cache entries from /tmp/bean_cache/.

        An entry is removed if its .meta timestamp is past TTL.
        Also removes orphaned cache dirs without a .meta file.
        TTL=0 removes everything at startup. A running sweep must always
        take the per-entry lock, even at TTL=0. TTL=-1 removes nothing.
        """
        cache_root = Path(self.CACHE_ROOT)
        if not cache_root.is_dir():
            return

        if self._ttl_seconds == 0 and not idle_only:
            logger.info("TTL=0, removing all cached workspaces")
            for entry in cache_root.iterdir():
                if entry.is_dir():
                    shutil.rmtree(str(entry), ignore_errors=True)
                elif (
                    entry.name.endswith(".meta")
                    or entry.name.endswith(".lock")
                    or entry.name.endswith(".state")
                ):
                    entry.unlink(missing_ok=True)
            return

        if self._ttl_seconds == -1:
            return

        now = time.time()
        for entry in sorted(cache_root.iterdir()):
            if not entry.is_dir():
                continue
            key = entry.name
            # A concurrent first clone has a directory but no metadata yet.
            try:
                with FileLock(f"{entry}.lock", timeout=0):
                    meta = Path(self._meta_path(key))
                    if not meta.exists() or now - meta.stat().st_mtime >= self._ttl_seconds:
                        shutil.rmtree(str(entry), ignore_errors=True)
                        meta.unlink(missing_ok=True)
                        Path(f"{meta}.state").unlink(missing_ok=True)
            except TimeoutError:
                continue
