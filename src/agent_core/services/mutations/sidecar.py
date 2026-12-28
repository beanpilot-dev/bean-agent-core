"""Sidecar-only workspace helpers used by the mutation coordinator."""

import os
import re
import shutil
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Sequence

from ..beancount import Beancount, _cfg, _repo_path
from ..ledger_paths import (
    LEGACY_SIDECAR_HEADER,
    has_direct_include,
    has_management_header,
    is_managed_ledger_path,
    is_sidecar_path,
    monthly_header,
    sidecar_target_file,
)
from ..types import LedgerConfig
from .persistence import SidecarSnapshot


def _require_sidecar_path(
    workspace: str, rel_path: str, ledger_config: LedgerConfig | None, *, guide: bool = False
) -> str:
    """Return a sidecar path only when no symlink can redirect the write."""
    config = _cfg(ledger_config)
    normalized = PurePosixPath(rel_path).as_posix().strip("/")
    if not is_sidecar_path(normalized, config):
        raise ValueError("Sidecar mutation path must stay inside sidecar_write_dir")
    if normalized == config.entry_path or (
        not guide and not is_managed_ledger_path(normalized, config)
    ):
        raise ValueError("Only managed sidecar ledger files may be changed")
    if guide != (normalized == f"{config.sidecar_write_dir}/LEDGER.md"):
        raise ValueError("Ledger memory and ledger transaction targets must be disjoint")
    workspace_root = Path(workspace).resolve()
    write_root = workspace_root.joinpath(*PurePosixPath(config.sidecar_write_dir).parts)
    candidate = workspace_root.joinpath(*PurePosixPath(normalized).parts)
    for path in (write_root, candidate):
        current = workspace_root
        for part in path.relative_to(workspace_root).parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Sidecar mutation paths must not contain symlinks")
    resolved_write_root = write_root.resolve(strict=False)
    resolved_candidate = candidate.resolve(strict=False)
    if (
        not resolved_write_root.is_relative_to(workspace_root)
        or not resolved_candidate.is_relative_to(resolved_write_root)
    ):
        raise ValueError("Sidecar mutation path must stay inside the workspace")
    if (
        not guide and config.management_id != "legacy" and candidate.exists()
        and not has_management_header(candidate, config)
    ):
        raise ValueError("Existing ledger file is not marked for managed writes")
    return normalized


def ensure_sidecar(workspace: str, ledger_config: LedgerConfig | None = None) -> str:
    config = _cfg(ledger_config)
    assert config.sidecar_main_path is not None  # Derived by LedgerConfig.__post_init__.
    target = sidecar_target_file(config)
    _require_sidecar_path(workspace, config.sidecar_main_path, config)
    _require_sidecar_path(workspace, target, config)
    target_path = _repo_path(workspace, target)
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    target_existed = os.path.exists(target_path)
    if not target_existed:
        with open(target_path, "w") as handle:
            handle.write(monthly_header(f"{date.today():%Y-%m}") + "\n")
    main_path = _repo_path(workspace, config.sidecar_main_path)
    os.makedirs(os.path.dirname(main_path), exist_ok=True)
    include_line = f'include "{date.today():%Y-%m}.beancount"\n'
    existing = ""
    try:
        with open(main_path) as handle:
            existing = handle.read()
    except FileNotFoundError:
        pass
    if not has_direct_include(existing, include_line, allow_glob=True):
        if target_existed and os.path.getsize(target_path):
            raise ValueError("Existing monthly sidecar is outside the active ledger")
        with open(main_path, "w") as handle:
            if existing:
                handle.write(existing)
                if not existing.endswith("\n"):
                    handle.write("\n")
            else:
                handle.write(LEGACY_SIDECAR_HEADER + "\n")
            handle.write(include_line)
    Beancount.invalidate_cache(workspace, config)
    return target


def append(workspace: str, text: str, ledger_config: LedgerConfig | None = None) -> str:
    target = ensure_sidecar(workspace, ledger_config)
    with open(_repo_path(workspace, target), "a") as handle:
        handle.write(f"\n{text.strip()}\n")
    Beancount.invalidate_cache(workspace, ledger_config)
    return target


def open_directive(
    workspace: str,
    account_name: str,
    directive_text: str,
    ledger_config: LedgerConfig | None = None,
) -> str:
    config = _cfg(ledger_config)
    ensure_sidecar(workspace, config)
    assert config.sidecar_main_path is not None
    main_path = _repo_path(workspace, config.sidecar_main_path)
    with open(main_path) as handle:
        original = handle.read()
    lines = original.splitlines()
    account_type = account_name.split(":")[0]
    insert_after = -1
    for index, line in enumerate(lines):
        if re.match(rf"^\d{{4}}-\d{{2}}-\d{{2}} open {account_type}", line):
            insert_after = index
    if insert_after < 0:
        for index, line in enumerate(lines):
            if re.match(r"^\d{4}-\d{2}-\d{2} open ", line):
                insert_after = index
    directive_lines = directive_text.splitlines()
    if insert_after >= 0:
        lines[insert_after + 1 : insert_after + 1] = directive_lines
        content = "\n".join(lines) + "\n"
    else:
        content = original.rstrip("\n") + "\n\n" + directive_text + "\n"
    with open(main_path, "w") as handle:
        handle.write(content)
    Beancount.invalidate_cache(workspace, config)
    return config.sidecar_main_path


def replace(
    workspace: str,
    rel_path: str,
    old_text: str,
    new_text: str,
    ledger_config: LedgerConfig | None = None,
    target_start_line: int | None = None,
) -> str:
    return splice(workspace, rel_path, [(target_start_line, old_text, new_text)], ledger_config)


def splice(
    workspace: str,
    rel_path: str,
    edits: Sequence[tuple[int | None, str, str]],
    ledger_config: LedgerConfig | None = None,
) -> str:
    """Check all disjoint edits against original bytes and write once.

    Locations come in descending replay order. Visit them forwards so both
    the line scan and the assembly of the new file stay linear.
    """
    rel_path = _require_sidecar_path(workspace, rel_path, ledger_config)
    path = Path(_repo_path(workspace, rel_path))
    original = path.read_bytes()
    line, position, cursor = 1, 0, 0
    pieces: list[bytes] = []
    for requested, before, after in reversed(edits):
        old = before.encode("utf-8")
        if requested is None:
            start = original.find(old)
        else:
            if requested < line:
                raise ValueError("Mutation precondition failed: target transaction moved")
            while line < requested:
                end = original.find(b"\n", position)
                if end < 0:
                    raise ValueError("Mutation precondition failed: target transaction moved")
                line += 1
                position = end + 1
            start = position
        if not old or start < cursor or not original.startswith(old, start):
            raise ValueError("Mutation precondition failed: target transaction changed")
        new = after.rstrip("\r\n").encode("utf-8")
        if new and old.endswith(b"\n"):
            new += b"\r\n" if old.endswith(b"\r\n") else b"\n"
        pieces.extend((original[cursor:start], new))
        cursor = start + len(old)
    pieces.append(original[cursor:])
    path.write_bytes(b"".join(pieces))
    Beancount.invalidate_cache(workspace, ledger_config)
    return rel_path


def delete(
    workspace: str,
    rel_path: str,
    old_text: str,
    target_start_line: int | None = None,
    ledger_config: LedgerConfig | None = None,
) -> str:
    return replace(workspace, rel_path, old_text, "", ledger_config, target_start_line)


def copy_workspace(workspace: str, target: str) -> None:
    shutil.copytree(
        workspace,
        target,
        symlinks=True,
        ignore=shutil.ignore_patterns(
            ".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"
        ),
    )


def snapshot(workspace: str, rel_paths: list[str]) -> dict[str, str | None]:
    result: dict[str, str | None] = {}
    for rel_path in rel_paths:
        path = _repo_path(workspace, rel_path)
        try:
            with open(path, encoding="utf-8", newline="") as handle:
                result[rel_path] = handle.read()
        except FileNotFoundError:
            result[rel_path] = None
    return result


def restore(workspace: str, originals: dict[str, str | None]) -> None:
    created_parents: set[str] = set()
    for rel_path, content in originals.items():
        path = _repo_path(workspace, rel_path)
        if content is None:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            created_parents.add(os.path.dirname(path))
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(content)
    workspace_abs = os.path.abspath(workspace)
    for parent in sorted(created_parents, key=len, reverse=True):
        while parent.startswith(workspace_abs) and parent != workspace_abs:
            try:
                os.rmdir(parent)
            except OSError:
                break
            parent = os.path.dirname(parent)
    Beancount.invalidate_workspace(workspace)


class FilesystemSidecarMutationStore:
    """Filesystem adapter for the sidecar mutation persistence port.

    The module-level helpers remain as compatibility hooks for existing callers
    and tests.  Canonical callers depend on this adapter through the protocol.
    """

    def append(
        self,
        workspace: str,
        text: str,
        config: LedgerConfig | None = None,
    ) -> str:
        config = _cfg(config)
        assert config.sidecar_main_path is not None
        _require_sidecar_path(workspace, config.sidecar_main_path, config)
        _require_sidecar_path(workspace, sidecar_target_file(config), config)
        return append(workspace, text, config)

    def open_directive(
        self,
        workspace: str,
        account_name: str,
        directive_text: str,
        config: LedgerConfig | None = None,
    ) -> str:
        config = _cfg(config)
        assert config.sidecar_main_path is not None
        _require_sidecar_path(workspace, config.sidecar_main_path, config)
        _require_sidecar_path(workspace, sidecar_target_file(config), config)
        return open_directive(workspace, account_name, directive_text, config)

    def splice(
        self,
        workspace: str,
        rel_path: str,
        edits: Sequence[tuple[int | None, str, str]],
        config: LedgerConfig | None = None,
    ) -> str:
        return splice(workspace, rel_path, edits, config)

    def replace(
        self,
        workspace: str,
        rel_path: str,
        old_text: str,
        new_text: str,
        config: LedgerConfig | None = None,
        target_start_line: int | None = None,
    ) -> str:
        return replace(workspace, rel_path, old_text, new_text, config, target_start_line)

    def delete(
        self,
        workspace: str,
        rel_path: str,
        old_text: str,
        target_start_line: int | None = None,
        config: LedgerConfig | None = None,
    ) -> str:
        return delete(workspace, rel_path, old_text, target_start_line, config)

    def copy_workspace(self, workspace: str, target: str) -> None:
        copy_workspace(workspace, target)

    def snapshot(
        self,
        workspace: str,
        rel_paths: Sequence[str],
        config: LedgerConfig | None = None,
    ) -> SidecarSnapshot:
        paths = [_require_sidecar_path(workspace, path, config) for path in rel_paths]
        return SidecarSnapshot(snapshot(workspace, paths))

    def restore(
        self,
        workspace: str,
        captured: SidecarSnapshot,
        config: LedgerConfig | None = None,
    ) -> None:
        paths = {
            _require_sidecar_path(workspace, path, config): content
            for path, content in captured.files.items()
        }
        restore(workspace, paths)
