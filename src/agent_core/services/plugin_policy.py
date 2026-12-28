"""Fail-closed policy for repository-provided Beancount plugins.

The Beancount loader can import Python modules referenced by ``plugin``
directives.  Private runtime requests must inspect the repository before any
loader/parser call so untrusted repository code is never executed implicitly.
"""

from collections import deque
from fnmatch import fnmatchcase
from glob import has_magic
from pathlib import Path

from beancount.parser import lexer

from .types import LedgerConfig


class RepositoryPluginRejectedError(ValueError):
    """The repository asks Beancount to execute a plugin."""


_MAX_FILES = 256
MAX_FILE_BYTES = 2_000_000
_MAX_TOTAL_BYTES = 16_000_000


def _relative_include(root: Path, including: Path, included: str) -> list[Path]:
    """Resolve one include without allowing path or symlink escapes."""
    requested = Path(included)
    if (
        not including.is_relative_to(root) or requested.is_absolute()
        or ".." in requested.parts or "\\" in included
    ):
        raise RepositoryPluginRejectedError(
            "Repository include paths must stay inside the private workspace"
        )
    if any(part == ".git" for part in requested.parts):
        raise RepositoryPluginRejectedError(
            "Repository include paths must stay inside the ledger workspace"
        )
    # Beancount uses recursive glob expansion relative to each source. Check
    # every directory component *before* descending, including wildcard matches.
    if not requested.parts or any(ord(char) < 32 for char in included):
        raise RepositoryPluginRejectedError("Invalid repository include")
    paths: list[Path] = []
    remaining = [(including.parent, 0)]
    visited: set[tuple[Path, int]] = set()
    while remaining:
        parent, index = remaining.pop()
        if (parent, index) in visited:
            continue
        visited.add((parent, index))
        if len(visited) > 4096:
            raise RepositoryPluginRejectedError("Repository include expansion exceeds limit")
        part = requested.parts[index]
        last = index == len(requested.parts) - 1
        if part == "**" and not last:
            remaining.append((parent, index + 1))
        if has_magic(part):
            candidates = (
                child for child in parent.iterdir()
                if (part.startswith(".") or not child.name.startswith("."))
                and fnmatchcase(child.name, part)
            )
        else:
            candidates = iter((parent / part,))
        for child in candidates:
            if child.is_symlink() or child.name == ".git":
                raise RepositoryPluginRejectedError("Unsafe repository include")
            if last and child.is_file():
                paths.append(child)
            elif child.is_dir() and not last:
                if has_magic(child.name):
                    raise RepositoryPluginRejectedError("Ambiguous include directory")
                remaining.append((child, index if part == "**" else index + 1))
            elif last and child.is_dir():
                raise RepositoryPluginRejectedError("Include must match files")
            if len(paths) > _MAX_FILES or len(remaining) > 4096:
                raise RepositoryPluginRejectedError("Repository include expansion exceeds limit")
    if not paths:
        raise RepositoryPluginRejectedError("Repository include could not be evaluated safely")
    return paths


def enforce_plugin_policy(workspace: str, config: LedgerConfig | None = None) -> None:
    """Reject executable Beancount plugins before parsing the ledger.

    This deliberately scans repository text files rather than using the
    Beancount parser to discover includes.  A plugin directive anywhere in a
    checked-in ledger is rejected because resolving the include graph itself
    may require loading untrusted content.  The error contains no repository
    content and is stable for the private runtime contract.
    """
    root = Path(workspace).resolve()
    ledger_config = config or LedgerConfig()
    try:
        entry = root / ledger_config.entry_path
        entry.relative_to(root)
        if entry.resolve(strict=False) != entry or has_magic(str(entry.parent)):
            raise ValueError("Unsafe entry path")
        entry.resolve(strict=False).relative_to(root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise RepositoryPluginRejectedError(
            "Repository plugin policy could not be evaluated"
        ) from exc
    # Discovery/onboarding may intentionally open an empty repository before
    # an entry file exists. There is no parser input to execute in that case;
    # the normal setup/preflight path reports the missing ledger later.
    if not entry.exists():
        return
    pending = deque([entry])
    visited: set[Path] = set()
    total_bytes = 0
    while pending:
        if len(visited) >= _MAX_FILES:
            raise RepositoryPluginRejectedError(
                "Repository include graph exceeds the private runtime bound"
            )
        path = pending.popleft()
        if path in visited:
            continue
        visited.add(path)
        try:
            if path.is_symlink() or not path.is_file():
                raise RepositoryPluginRejectedError(
                    "Repository ledger files must be regular files"
                )
            size = path.stat().st_size
            if size > MAX_FILE_BYTES or total_bytes + size > _MAX_TOTAL_BYTES:
                raise RepositoryPluginRejectedError(
                    "Repository ledger input exceeds the private runtime bound"
                )
            total_bytes += size
            text = path.read_text(encoding="utf-8", errors="strict")
            # Shards without either keyword need no second tokenization.
            # Use the native lexer so escapes, multiline strings and comments
            # have exactly the same meaning here and in the loader.
            if "include" not in text and "plugin" not in text:
                continue
            include = False
            for token, _, _, value in lexer.lex_iter_string(text):
                if token == "PLUGIN":
                    raise RepositoryPluginRejectedError(
                        "Executable Beancount plugins are disabled for private runtime requests"
                    )
                if include and token == "STRING" and isinstance(value, str):
                    pending.extend(_relative_include(root, path, value))
                include = token == "INCLUDE"
        except UnicodeDecodeError as exc:
            raise RepositoryPluginRejectedError(
                "Repository ledger text is not valid UTF-8"
            ) from exc
        except OSError as exc:
            raise RepositoryPluginRejectedError(
                "Repository plugin policy could not be evaluated"
            ) from exc
