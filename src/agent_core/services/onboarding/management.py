"""One explicit setup exception for a checked branch. Never exposed as an agent tool."""

from __future__ import annotations

import hashlib
import hmac
import json
from fnmatch import fnmatchcase
from glob import has_magic
from pathlib import Path
from typing import Any

from beancount.parser import lexer

from ..beancount import Beancount
from ..git_index import LOCAL_GIT_ENV
from ..inspection import include_line, preflight_report
from ..ledger_guide import MARKER, MAX_BYTES
from ..ledger_paths import (
    SIDECAR_HEADER,
    has_direct_include,
    has_management_header,
    is_managed_ledger_path,
)
from ..ledger_tools.binding import checkout_revision
from ..mutations.publisher import publication_failure
from ..operations.lifecycle import RequestWorkspaceLifecycle
from ..plugin_policy import enforce_plugin_policy
from ..runtime_protocol import RuntimeProtocolError
from ..standalone_git import StandaloneGitService
from ..standalone_review import StandaloneReview
from ..types import LedgerConfig
from .paths import SafePathService


def _conflict() -> RuntimeProtocolError:
    return RuntimeProtocolError(
        "LAYOUT_CONFLICT", "The write area needs manual configuration"
    )


def hosted_layout(workspace: str, entry: str) -> LedgerConfig:
    paths = SafePathService.setup_paths(workspace, "install_sidecar", entry, None, None)
    if "error" in paths:
        raise _conflict()
    return LedgerConfig(entry, paths["sidecar_main_path"], paths["sidecar_write_dir"])


def _matches_directory(directory: Path, pattern: Path) -> bool:
    # Path.match treats ** like a single component on Python 3.11. Include
    # expansion can cross any number of levels, including zero.
    parts = directory.parts
    offsets = {0}
    for part in pattern.parts:
        if not offsets:
            return False
        if part == "**":
            offsets = set(range(min(offsets), len(parts) + 1))
        else:
            offsets = {
                i + 1 for i in offsets if i < len(parts) and fnmatchcase(parts[i], part)
            }
    return len(parts) in offsets


def _check_sources(root: Path, config: LedgerConfig, active: set[Path]) -> None:
    """A wildcard outside the adopted area must not pick up a future shard."""
    directory = root / config.sidecar_write_dir
    for source in active:
        if source.parent == directory:
            continue
        text = source.read_text(encoding="utf-8")
        if "include" not in text:
            continue
        pending = False
        for token, _, _, value in lexer.lex_iter_string(text):
            if pending and token == "STRING" and isinstance(value, str):
                path = source.parent / value
                if path.is_relative_to(directory) and not (
                    source == root / config.entry_path
                    and path == root / str(config.sidecar_main_path)
                ):
                    raise _conflict()
                if has_magic(value) and _matches_directory(directory, path.parent):
                    raise _conflict()
            pending = token == "INCLUDE"


def _inspect(workspace: str, config: LedgerConfig) -> dict[str, Any]:
    root = Path(workspace).resolve()
    entry = root / config.entry_path
    assert config.sidecar_main_path is not None
    main = root / config.sidecar_main_path
    directory = main.parent
    if (
        entry.is_relative_to(directory) or directory.is_relative_to(entry)
        or not SafePathService.validate_repo_path(
            workspace, config.sidecar_main_path, must_exist=False
        ).ok
        or not SafePathService.validate_repo_path(
            workspace, config.entry_path, must_exist=True
        ).ok
    ):
        raise _conflict()
    line = include_line(config.entry_path, config.sidecar_main_path)
    if any(c in line[9:-1] for c in '"\\*?[') or ".." in Path(line[9:-1]).parts:
        raise _conflict()
    parsed = Beancount.parsed_ledger(workspace, config)
    if parsed.errors or parsed.options.get("plugin_processing_mode") == "raw":
        raise RuntimeProtocolError("LEDGER_INVALID", "A clean checked ledger is required")
    active = parsed.sources(workspace)
    _check_sources(root, config, active)
    existing: list[str] = []
    if directory.exists():
        if not directory.is_dir():
            raise _conflict()
        for child in directory.iterdir():
            if child.is_symlink() or not child.is_file() or len(existing) >= 256:
                raise _conflict()
            name = child.relative_to(root).as_posix()
            if child.name == "LEDGER.md":
                if child.stat().st_size > MAX_BYTES or not child.read_bytes().startswith(
                    (MARKER + "\n").encode()
                ):
                    raise _conflict()
            elif (
                child not in active or not is_managed_ledger_path(name, config)
                or not has_management_header(child, config)
            ):
                raise _conflict()
            elif child != main and not has_direct_include(
                main.read_text(encoding="utf-8"), f'include "{child.name}"', allow_glob=True
            ):
                raise _conflict()
            existing.append(name)
    if existing and (
        main not in active or not has_direct_include(entry.read_text(encoding="utf-8"), line)
    ):
        raise _conflict()
    return {
        **config.layout(),
        "include_line": line,
        "existing_files": sorted(existing),
        "kind": "adopt" if existing else "install",
    }


def _candidate(workspace: str, config: LedgerConfig, git_env: dict[str, str]) -> str:
    """Validate the exact addition without reformatting the owner's existing text."""
    assert config.sidecar_main_path is not None
    main = Path(workspace, config.sidecar_main_path)
    entry = Path(workspace, config.entry_path)
    original = entry.read_bytes()
    newline = b"\r\n" if original.endswith(b"\r\n") else b"\n"
    add = include_line(config.entry_path, config.sidecar_main_path).encode()
    main.parent.mkdir(parents=True, exist_ok=True)
    with main.open("xb") as handle:
        handle.write((SIDECAR_HEADER + "\n").encode())
    Beancount.bean_format(workspace, str(main))
    if main.read_bytes() != (SIDECAR_HEADER + "\n").encode():
        raise _conflict()
    entry.write_bytes(original + (b"" if original.endswith(b"\n") else newline) + add + newline)
    Beancount.invalidate_workspace(workspace)
    enforce_plugin_policy(workspace, config)
    capture = StandaloneReview(git_env)
    capture.commit_and_push(
        workspace, "", "", paths=[config.entry_path, config.sidecar_main_path]
    )
    return hashlib.sha256(capture.diff.encode()).hexdigest()


def manage_ledger(
    lifecycle: RequestWorkspaceLifecycle, *, owner: str, branch: str, repo_url: str,
    token: str | None, repository_id: str | None, entry: str, approved: str | None,
) -> dict[str, Any]:
    git = lifecycle._git_service
    standalone = git if isinstance(git, StandaloneGitService) else None
    if standalone and not standalone.write_available:
        raise RuntimeProtocolError("WRITE_DISABLED", "Source is read-only")
    if entry.startswith("/") or ".." in Path(entry).parts:
        raise _conflict()
    native = LedgerConfig(entry_path=entry, management_id=None)
    with lifecycle.open(
        repo_url=repo_url, token=token, branch=branch, user_id=owner,
        github_repository_id=repository_id, ledger_config=native,
        prefix="bean_manage_", publish=bool(approved),
    ) as snapshot:
        workspace = snapshot.path
        head, actual = checkout_revision(workspace)
        if actual != branch:
            raise RuntimeProtocolError("BINDING_MISMATCH", "Branch changed")
        config = standalone.config if standalone else hosted_layout(workspace, entry)
        plan = _inspect(workspace, config)
        plan.update(head_sha=head, branch=branch)
        if plan["kind"] == "install":
            plan["file_header"] = SIDECAR_HEADER
            plan["diff_digest"] = _candidate(
                workspace, config, standalone.local_git_env if standalone else LOCAL_GIT_ENV
            )
        report = preflight_report(workspace, config, include_context=False)
        if report.status != "CLEAN" or report.validation_unchecked:
            raise _conflict()
        identity = standalone.binding.model_dump() if standalone else repository_id
        digest = hashlib.sha256(
            json.dumps([owner, identity, plan], sort_keys=True).encode()
        ).hexdigest()
        if approved is None:
            return {"status": "preview", "digest": digest, **plan}
        if not hmac.compare_digest(approved, digest):
            raise RuntimeProtocolError("CONCURRENT_REVISION", "Recheck the proposed setup")
        if plan["kind"] == "install":
            result = git.commit_and_push(
                workspace, "chore: configure the managed ledger directory", repo_url,
                token, paths=[config.entry_path, str(config.sidecar_main_path)],
            )
            if failure := publication_failure(result, head):
                raise RuntimeProtocolError(failure, "Check the remote before retrying")
            head = str(result["commit_sha"])
        return {"status": "success", **plan, "digest": digest, "head_sha": head}
