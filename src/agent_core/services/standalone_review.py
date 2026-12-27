"""Render and recheck the formatted Git changes inside an isolated snapshot."""

import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from .mutations.publisher import RepositoryPublisher
from .runtime_protocol import RuntimeProtocolError

# Leave space in the bounded review and action envelopes for structured data.
MAX_DIFF_BYTES = 128 * 1024


class StandaloneReview:
    """Final executor port. Only approved replay has a real publisher."""

    def __init__(
        self,
        git_env: Mapping[str, str],
        *,
        approved: str = "",
        publisher: RepositoryPublisher | None = None,
        deleted_path: str | None = None,
    ):
        self._env = git_env
        self._approved = approved
        self._publisher = publisher
        self._deleted_path = deleted_path
        self.diff = ""
        self.paths: list[str] = []

    def commit_and_push(
        self,
        workspace: str,
        message: str,
        repo_url: str,
        github_token: str | None = None,
        paths: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if not paths:
            raise RuntimeProtocolError("VALIDATION_FAILED", "no reviewable changes")
        try:
            self.diff = self._patch(workspace, paths)
        except (OSError, UnicodeError, subprocess.SubprocessError):
            raise RuntimeProtocolError("VALIDATION_FAILED", "cannot render exact changes") from None
        self.paths = sorted(paths)
        if self._publisher is None:
            # Preview has no repository credentials or publishing capability.
            return {"ok": True}
        if self.diff != self._approved:
            raise RuntimeProtocolError(
                "PROPOSAL_INTEGRITY_FAILED", "formatted changes differ from the approved review"
            )
        return self._publisher.commit_and_push(workspace, message, repo_url, github_token, paths)

    def _patch(self, workspace: str, paths: Sequence[str]) -> str:
        # A separate index includes new files and missing final newlines. Git
        # attributes must never silently turn validated bytes into other bytes.
        with tempfile.TemporaryDirectory(prefix="bean-review-") as tmp:
            env = {**self._env, "GIT_INDEX_FILE": os.path.join(tmp, "index")}

            def git(*args: str) -> bytes:
                return subprocess.run(
                    ["git", "--literal-pathspecs", *args],
                    cwd=workspace,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    check=True,
                    timeout=30,
                ).stdout

            git("read-tree", "HEAD")
            git("add", "--all", "--", *paths)
            for path in paths:
                if path == self._deleted_path:
                    if os.path.lexists(os.path.join(workspace, path)) or git(
                        "ls-files", "-z", "--", path
                    ):
                        raise RuntimeProtocolError("VALIDATION_FAILED", "deletion mismatch")
                    continue
                if git("hash-object", "--no-filters", "--", path) != git(
                    "rev-parse", "--verify", ":" + path
                ):
                    raise RuntimeProtocolError("VALIDATION_FAILED", "Git changed validated content")
            patch = git(
                "diff",
                "--cached",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--no-renames",
                "--text",
                "--full-index",
                "HEAD",
                "--",
                *paths,
            )
            if not patch or len(patch) > MAX_DIFF_BYTES:
                raise RuntimeProtocolError(
                    "VALIDATION_FAILED", "exact changes exceed review limits"
                )
            return patch.decode("utf-8")
