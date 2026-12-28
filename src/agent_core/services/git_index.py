"""Verify the exact paths and bytes that a local Git commit would contain."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

LOCAL_GIT_ENV = {
    "PATH": os.defpath,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_NO_REPLACE_OBJECTS": "1",
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_TERMINAL_PROMPT": "0",
}


def staged_files_match(workspace: str, paths: Sequence[str], env: Mapping[str, str] | None) -> bool:
    """Reject filters, symlinks, extra staged files and partial write sets.

    The worktree was already checked against the sealed digest. Git attributes
    can still rewrite content when adding it to the index. Compare the raw
    worktree blobs to that index, including any reviewed whole-file deletion.
    """

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "--literal-pathspecs", *args],
            cwd=workspace,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=30,
        ).stdout

    try:
        staged = git("diff", "--cached", "--no-renames", "--name-only", "-z")
        if set(staged.rstrip(b"\0").split(b"\0")) != {os.fsencode(p) for p in paths}:
            return False
        index = {}
        for record in git("ls-files", "--stage", "-z", "--", *paths).split(b"\0"):
            if not record:
                continue
            fields, name = record.split(b"\t", 1)
            mode, oid, stage = fields.split()
            if mode not in {b"100644", b"100755"} or stage != b"0":
                return False
            index[os.fsdecode(name)] = oid
        root = Path(workspace).resolve()
        present = []
        for name in paths:
            path = root / name
            if name in index:
                if not path.is_file() or path.resolve() != path:
                    return False
                present.append(name)
            elif os.path.lexists(path):
                return False
        if not present:
            return True
        raw = git("hash-object", "--no-filters", "--", *present).splitlines()
        return raw == [index[name] for name in present]
    except (OSError, UnicodeError, ValueError, subprocess.SubprocessError):
        return False
