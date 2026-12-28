"""Pure ledger path calculations shared by read and mutation services."""

import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path, PurePosixPath

from beancount.parser import lexer

from .beancount import _cfg, _ParsedLedger
from .types import LedgerConfig


def sidecar_target_file(ledger_config: LedgerConfig | None = None) -> str:
    config = _cfg(ledger_config)
    if not config.managed:
        raise ValueError("No managed write area")
    return f"{config.sidecar_write_dir}/{date.today():%Y-%m}.beancount"


def is_sidecar_path(relative_path: str, ledger_config: LedgerConfig | None = None) -> bool:
    """Return whether a normalized repository path is inside the sidecar."""
    config = _cfg(ledger_config)
    if not config.managed:
        return False
    path = PurePosixPath(relative_path)
    write_dir = PurePosixPath(config.sidecar_write_dir)
    return (
        bool(relative_path)
        and not path.is_absolute()
        and ".." not in path.parts
        and path != write_dir
        and write_dir in path.parents
    )


def is_managed_ledger_path(relative_path: str, config: LedgerConfig) -> bool:
    """The owner entry stays read-only even when it resembles a sidecar."""
    path = PurePosixPath(relative_path)
    return (
        is_sidecar_path(relative_path, config)
        and path.as_posix() != config.entry_path
        and path.parent.as_posix() == config.sidecar_write_dir
        and (
            path.as_posix() == config.sidecar_main_path
            or re.fullmatch(r"[0-9]{4}-(?:0[1-9]|1[0-2])\.beancount", path.name) is not None
        )
    )


SIDECAR_HEADER = "; Agent sidecar - auto-managed"
LEGACY_SIDECAR_HEADER = "; Agent sidecar — auto-managed, do not edit manually"


def monthly_header(stem: str) -> str:
    return f"; Agent-generated transactions — {stem}"


def has_management_header(path: Path, config: LedgerConfig) -> bool:
    """A matching name alone never designates an existing file for writes."""
    if path.is_symlink() or not path.is_file() or not config.sidecar_main_path:
        return False
    headers = (
        (SIDECAR_HEADER, LEGACY_SIDECAR_HEADER)
        if path.name == PurePosixPath(config.sidecar_main_path).name
        else (monthly_header(path.stem),)
    )
    try:
        with path.open("rb") as source:
            return source.readline(128).rstrip(b"\r\n") in {h.encode() for h in headers}
    except OSError:
        return False


_INCLUDE = re.compile(r'\s*include\s+"([^"]+)"\s*(?:;.*)?')


def has_direct_include(content: str, directive: str, *, allow_glob: bool = False) -> bool:
    """Recognize active includes, including equivalent ./ paths and trailing comments."""
    required = _INCLUDE.fullmatch(directive)
    if not required:
        return False
    target = PurePosixPath(required[1])
    # Match the native lexer. In particular, str.splitlines() splits a
    # single Beancount comment on U+2028 and can manufacture an include.
    pending = False
    for token, _, _, value in lexer.lex_iter_string(content):
        if pending and token == "STRING" and isinstance(value, str):
            path = PurePosixPath(value)
            if path == target:
                return True
            if (
                allow_glob
                and path.parent == target.parent
                and path.name
                and target.match(path.name)
            ):
                return True
        pending = token == "INCLUDE"
    return False


def loaded_sources_cover(workspace: str, parsed: _ParsedLedger, paths: Iterable[str]) -> bool:
    """Only Beancount's resolved graph proves which files it actually evaluated."""
    root = Path(workspace).resolve()
    active = parsed.sources(workspace)
    for relative in paths:
        path = root / relative
        if not path.is_relative_to(root) or path not in active or path.resolve() != path:
            return False
    return True
