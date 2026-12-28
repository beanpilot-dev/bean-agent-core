"""One deployment-selected Git origin for the private ledger runtime."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path, PurePosixPath
from uuid import UUID

from .runtime_protocol import DeploymentBinding
from .standalone_ssh import SshOrigin
from .types import LedgerConfig
from .workspace import GitService, PushRejectedError, RepoAuthFailedError, RepoUnreachableError


class SourceChangedError(RepoUnreachableError):
    """The deployed mount or its operator-assigned identity has changed."""


class BranchUnavailableError(RepoUnreachableError):
    """The verified origin does not currently have the configured branch."""


class LayoutError(ValueError):
    """The configured entry or sidecar is missing or unsafe to open."""

    def __init__(self, *, missing_sidecar: bool = False):
        self.missing_sidecar = missing_sidecar
        super().__init__("Standalone ledger layout is unavailable")


def _fingerprint(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()


def _layout() -> LedgerConfig:
    entry = os.environ.get("STANDALONE_ENTRY_PATH", "data/main.beancount")
    directory = os.environ.get("STANDALONE_SIDECAR_WRITE_DIR", "data/agent_inc")
    main = os.environ.get("STANDALONE_SIDECAR_MAIN_PATH", directory + "/main.beancount")
    for path in (entry, directory, main):
        if (
            not path
            or len(path) > 300
            or path != path.strip()
            or any(ord(char) < 32 or char == "\\" for char in path)
            or any(part in {"", ".", "..", ".git"} for part in path.split("/"))
        ):
            raise ValueError("Invalid standalone ledger path")
    if (
        main != directory + "/main.beancount"
        or PurePosixPath(entry).is_relative_to(directory)
        or PurePosixPath(directory).is_relative_to(entry)
    ):
        raise ValueError("Standalone entry and sidecar must be separate")
    return LedgerConfig(entry, main, directory)


class StandaloneGitService(GitService):
    """Pin one Git origin. Never read a remote from a request or cache."""


    @classmethod
    def from_deployment(cls) -> StandaloneGitService:
        path = os.environ.get("STANDALONE_REPO_PATH", "")
        ssh = any(
            os.environ.get("STANDALONE_SSH_" + name)
            for name in ("URL", "HOST_KEY", "PUBLIC_KEY", "AGENT_SOCKET")
        )
        if bool(path) == ssh:
            raise ValueError("Select exactly one standalone Git origin")
        try:
            origin = SshOrigin.from_deployment() if ssh else Path(path)
        except (OSError, ValueError, subprocess.SubprocessError):
            raise ValueError("Invalid standalone SSH configuration") from None
        return cls(
            origin,
            os.environ.get("STANDALONE_SOURCE_ID", ""),
            os.environ.get("STANDALONE_BRANCH", ""),
            _layout(),
        )

    def __init__(self, path: Path | SshOrigin, source_id: str, branch: str, config: LedgerConfig):
        try:
            self._ssh = path if isinstance(path, SshOrigin) else None
            if isinstance(path, Path):
                if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir():
                    raise ValueError
                self._path = path
                self._stat = path.stat()
                identity = _fingerprint([source_id, self._stat.st_dev, self._stat.st_ino])
            else:
                # Rotating the client grant preserves the source. A change to
                # the trusted host key, endpoint, or operator UUID requires rebind.
                identity = _fingerprint(["ssh", source_id, path.endpoint, path.host_key.decode()])
            source_uuid = UUID(source_id)
            if str(source_uuid) != source_id or not source_uuid.int:
                raise ValueError
            if len(branch) > 255 or self._validate_branch(branch) != branch:
                raise ValueError
            self._source = source_id
            self._ref = "refs/heads/" + branch
            self.config = config
            self.binding = DeploymentBinding(
                source_id=identity,
                branch=branch,
                config_version=_fingerprint(config.layout()),
            )
            # No inherited Git config, credentials, service secrets or network transport.
            self._local_git_env = {
                "PATH": os.defpath,
                "LC_ALL": "C",
                "GIT_ALLOW_PROTOCOL": "" if self._ssh else "file",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_NO_REPLACE_OBJECTS": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_AUTHOR_NAME": "Finance Agent",
                "GIT_AUTHOR_EMAIL": "agent@local",
                "GIT_COMMITTER_NAME": "Finance Agent",
                "GIT_COMMITTER_EMAIL": "agent@local",
            }
            self._git("/", "check-ref-format", "--branch", branch)
            self.validate_request_credentials(self.cache_identity, None)
        except (OSError, ValueError, RepoUnreachableError):
            raise ValueError("Invalid standalone Git origin, source ID or branch") from None

    @property
    def source_kind(self) -> str:
        return "ssh" if self._ssh else "local"

    @property
    def write_available(self) -> bool:
        # Never try a test push. SSH policies and branch rules are checked on publish.
        if self._ssh:
            return True
        try:
            return not (os.statvfs(self._path).f_flag & os.ST_RDONLY) and all(
                os.access(self._path / name, os.W_OK) for name in ("refs", "objects")
            )
        except OSError:
            return False

    @property
    def cache_identity(self) -> str:
        return "standalone:" + self.binding.source_id + ":" + self.binding.config_version

    @property
    def local_git_env(self) -> dict[str, str]:
        """Minimal environment for local review, hashing and validation only."""
        assert self._local_git_env is not None
        return self._local_git_env.copy()

    def _git(self, cwd: Path | str, *args: str) -> str:
        transport = self._ssh if args[0] in {"fetch", "push", "ls-remote"} else None
        if transport and args[-2] != transport.endpoint:
            raise RepoAuthFailedError("Standalone SSH target mismatch")
        environment = (
            transport.environment(self.local_git_env)
            if transport
            else nullcontext(self.local_git_env)
        )
        try:
            with environment as env:
                result = subprocess.run(
                    ["git", *args],
                    cwd=cwd,
                    env=env,
                    capture_output=True,
                    timeout=60,
                )
            if result.returncode:
                if args[0] == "push":
                    self._check_rejection(result.stdout, result.stderr)
                if args[0] == "fetch" and b"fatal: couldn't find remote ref " in result.stderr:
                    raise BranchUnavailableError("Standalone branch is unavailable")
                if transport and b"Permission denied (publickey" in result.stderr:
                    raise RepoAuthFailedError("Dedicated identity was refused")
                raise RepoUnreachableError("Standalone Git operation failed")
            return result.stdout.decode("utf-8").strip()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            raise RepoUnreachableError("Standalone Git operation failed") from None

    @staticmethod
    def _check_rejection(output: bytes, diagnostic: bytes) -> None:
        # Git --porcelain distinguishes a stale lease from explicit server
        # refusal. A transport failure alone cannot prove non-publication.
        for line in output.splitlines():
            if line.startswith(b"!\t") and b"\t[rejected]" in line:
                raise PushRejectedError("Branch changed", failure_code="PUBLICATION_CONFLICT")
            if line.startswith(b"!\t") and b"\t[remote rejected]" in line:
                raise PushRejectedError("Publication refused", failure_code="PUSH_REJECTED")
        if b"fatal: Could not read from remote repository." in diagnostic and any(
            message in diagnostic
            for message in (
                b"Permission denied (publickey",
                b"denied to deploy key",
                b"read only",
                b"read-only",
                b"Write access to repository not granted",
            )
        ):
            raise PushRejectedError("Publication refused", failure_code="PUSH_REJECTED")

    @contextmanager
    def _origin(self, *, allow_missing_branch: bool = False) -> Iterator[Path]:
        # A pathname check alone leaves a gap between stat() and Git opening the
        # mount. Use the checked directory descriptor for the whole transport.
        try:
            fd = os.open(self._path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            raise SourceChangedError("Standalone source unavailable") from None
        try:
            origin = Path(f"/proc/{os.getpid()}/fd/{fd}")
            if not os.path.samestat(self._stat, os.fstat(fd)):
                raise SourceChangedError("Standalone source changed")
            try:
                marker = self._git(
                    origin,
                    "--git-dir=.",
                    "config",
                    "--local",
                    "--no-includes",
                    "--get-all",
                    "beanpilot.sourceId",
                )
            except RepoUnreachableError:
                raise SourceChangedError("Standalone source unavailable") from None
            if marker != self._source:
                raise SourceChangedError("Standalone source changed")
            # A symbolic ref can otherwise redirect an approved push to a
            # different branch without changing the commit or the marker.
            refs = self._git(
                origin,
                "--git-dir=.",
                "for-each-ref",
                "--format=%(refname) %(objecttype) %(symref)",
                self._ref,
            )
            # for-each-ref also returns descendants (e.g. topic/sub for topic).
            target = next(
                (line for line in refs.splitlines() if line.startswith(self._ref + " ")), ""
            )
            if not target and not allow_missing_branch:
                raise BranchUnavailableError("Standalone branch is unavailable")
            if target and target != f"{self._ref} commit":
                raise RepoUnreachableError("Invalid standalone branch target")
            yield origin
        finally:
            os.close(fd)

    def validate_request_credentials(self, repo_url: str, token: str | None) -> None:
        self._resolve_credentials(repo_url, token)
        if self._ssh:
            # Only a successfully authenticated fetch can establish readiness.
            return
        # A missing ref is repairable. Only identification of the bare origin
        # can proceed without it. Every fetch and push still requires that ref.
        with self._origin(allow_missing_branch=True) as origin:
            if self._git(origin, "--git-dir=.", "rev-parse", "--is-bare-repository") != "true":
                raise SourceChangedError("Standalone source is not bare")

    @contextmanager
    def _remote(self) -> Iterator[str]:
        if self._ssh:
            yield self._ssh.endpoint
        else:
            with self._origin() as origin:
                yield origin.as_uri()

    def _resolve_credentials(self, repo_url: str, token: str | None) -> tuple[str, None]:
        if repo_url != self.cache_identity or token is not None:
            raise RepoAuthFailedError("Standalone mode only accepts the configured binding")
        return self.cache_identity, None

    def clone(
        self,
        workspace: str,
        repo_url: str,
        token: str | None = None,
        branch: str | None = None,
    ) -> str:
        # No local clone hardlinks, persisted remote or upstream inference.
        Path(workspace).mkdir(mode=0o700, parents=True, exist_ok=True)
        self._git(workspace, "init", "--template=", "-b", self.binding.branch)
        self.fetch_reset(workspace, repo_url, token, branch)
        return "CLONED"

    def fetch_reset(
        self,
        workspace: str,
        repo_url: str,
        token: str | None = None,
        branch: str | None = None,
    ) -> str:
        self._resolve_credentials(repo_url, token)
        if branch != self.binding.branch:
            raise RepoAuthFailedError("Standalone branch mismatch")
        with self._remote() as remote:
            self._git(
                workspace,
                "fetch",
                "--no-tags",
                "--no-recurse-submodules",
                remote,
                self._ref,
            )
        self._git(workspace, "reset", "--hard", "FETCH_HEAD")
        # A pinned entry alone is sufficient for a native read. The caller's
        # explicit management grant controls whether a sidecar must also exist.
        path = Path(workspace)
        for part in PurePosixPath(self.config.entry_path).parts:
            path /= part
            if path.is_symlink():
                raise LayoutError()
        if not path.is_file():
            raise LayoutError()
        return "REFRESHED"

    def push(
        self, workspace: str, repo_url: str, token: str | None = None,
        expected_parent: str | None = None,
    ) -> str:
        self._resolve_credentials(repo_url, token)
        # One validated commit over the approved base. An exact lease also
        # rejects a branch deletion or rewind after the fresh comparison.
        base = self._git(workspace, "rev-parse", "--verify", "HEAD^")
        if expected_parent is not None and base != expected_parent:
            raise PushRejectedError("Branch changed", failure_code="PUBLICATION_CONFLICT")
        try:
            with self._remote() as remote:
                self._git(
                    workspace,
                    "push",
                    "--porcelain",
                    "--no-follow-tags",
                    "--recurse-submodules=no",
                    f"--force-with-lease={self._ref}:{base}",
                    remote,
                    f"HEAD:{self._ref}",
                )
        except SourceChangedError:
            raise
        except BranchUnavailableError:
            raise PushRejectedError("Branch changed", failure_code="PUBLICATION_CONFLICT") from None
        except RepoAuthFailedError:
            raise PushRejectedError("Publication refused", failure_code="PUSH_REJECTED") from None
        except RepoUnreachableError:
            # The receive side may have committed before the connection died.
            # Ask for the same pinned ref exactly once. Never send another push.
            try:
                commit = self._git(workspace, "rev-parse", "--verify", "HEAD")
                with self._remote() as remote:
                    tip = self._git(workspace, "ls-remote", "--refs", remote, self._ref)
                if tip == f"{commit}\t{self._ref}":
                    return "PUSHED: ok"
            except (RepoUnreachableError, RepoAuthFailedError):
                pass
            raise PushRejectedError(
                "Publication outcome unknown", failure_code="PUBLICATION_UNCONFIRMED"
            ) from None
        return "PUSHED: ok"
