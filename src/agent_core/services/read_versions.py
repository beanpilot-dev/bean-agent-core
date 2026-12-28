"""Short lived, non-authoritative validation results for identical read checkouts."""

from __future__ import annotations

import hashlib
import logging
import os
import stat
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Lock, Timer
from weakref import WeakValueDictionary

from beancount.core import data

from .beancount import Beancount, _Load, _ParsedLedger, decimal_context_key
from .ledger_tools.binding import checkout_revision
from .runtime_protocol import RuntimeProtocolError
from .types import LedgerConfig

logger = logging.getLogger(__name__)

# These are admission budgets for retained data. Larger workspaces still run
# through the normal, request-local loader and all the usual input policies.
_MAX_AGE = 120
_MAX_VERSIONS = 4
_MAX_PATHS = 2_048
_MAX_BYTES = 16_000_000
_MAX_RECORDS = 400_000


@dataclass(frozen=True)
class _Inputs:
    digest: bytes
    size: int
    files: frozenset[str]


def _inputs(workspace: str) -> _Inputs | None:
    """Prove the checkout, including untracked files and new glob matches.

    Git revisions, timestamps and the last include list are insufficient.
    Skip links, special files and complex trees instead of guessing.
    """
    digest = hashlib.sha256()
    files: set[str] = set()
    size = 0
    count = 0
    root = Path(workspace)
    pending = [root]
    try:
        if root.resolve() != root:
            return None
        while pending:
            parent = pending.pop()
            with os.scandir(parent) as children:
                entries: list[os.DirEntry[str]] = []
                for item in children:
                    count += 1
                    if count > _MAX_PATHS or item.is_symlink():
                        return None
                    if parent != root or item.name != ".git":
                        entries.append(item)
            # Native include globs follow directory enumeration. Entries on
            # the same date and source line may keep that order through
            # booking. Sorting here could reuse a differently booked ledger.
            for item in entries:
                path = Path(item.path)
                name = str(path.relative_to(root))
                digest.update(os.fsencode(name) + b"\0")
                info = item.stat(follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    digest.update(b"D")
                    pending.append(path)
                    continue
                size += info.st_size
                if size > _MAX_BYTES or not stat.S_ISREG(info.st_mode):
                    return None
                with path.open("rb") as stream:
                    digest.update(b"F" + hashlib.file_digest(stream, "sha256").digest())
                files.add(name)
    except OSError:
        return None
    return _Inputs(digest.digest(), size, frozenset(files))


def _weight(parsed: _ParsedLedger, inputs: _Inputs) -> int | None:
    """Admit clean, self-contained native loads only. Never cache diagnostics."""
    opts = parsed.options
    if (
        parsed.errors
        or opts.get("plugin_processing_mode") == "raw"
        or opts.get("plugin")
        or opts.get("documents")
        or not opts.get("include")
    ):
        return None
    for filename in opts["include"]:
        path = Path(filename)
        if not path.is_relative_to(parsed.source_root):
            return None
        if str(path.relative_to(parsed.source_root)) not in inputs.files:
            return None
    records = len(parsed.entries)
    for entry in parsed.entries:
        if isinstance(entry, data.Document):
            # External document availability is not covered by the proof.
            return None
        if isinstance(entry, data.Transaction):
            records += len(entry.postings)
    return records if records <= _MAX_RECORDS else None


@dataclass(frozen=True)
class _Version:
    owner_repo: bytes
    branch: str
    revision: str
    config: LedgerConfig
    inputs: _Inputs
    arithmetic: tuple[object, ...]


class _Generation:
    """Shared only by pending reads of an owner, until invalidation."""


@dataclass
class _Slot:
    lock: Lock = field(default_factory=Lock)
    snapshot: _ParsedLedger | None = None
    records: int = 0
    expires: float = 0
    timer: Timer | None = None


class ReadVersions:
    """Bounded by checkout bytes, native records, age and count per Core manager."""

    def __init__(self, ttl_seconds: int):
        self._ttl: int = min(_MAX_AGE, ttl_seconds) if ttl_seconds >= 0 else _MAX_AGE
        self._lock: Lock = Lock()
        self._slots: dict[_Version, _Slot] = {}
        self._pending: WeakValueDictionary[bytes, _Generation] = WeakValueDictionary()

    def bind(
        self, workspace: str, owner_repo: bytes, branch: str | None, config: LedgerConfig
    ) -> None:
        if not self._ttl or os.environ.get("BEANPILOT_BEANCOUNT_VALIDATE_MODE") == "cli":
            return
        # Invalidation can race the Git check, a delayed first read or its
        # input proof. No generation survives after its last pending reader.
        with self._lock:
            generation = self._pending.setdefault(owner_repo, _Generation())
        try:
            head, actual = checkout_revision(workspace)
        except RuntimeProtocolError:
            return
        if branch is not None and actual != branch:
            return
        # The request still checks out and scans its own copy. No grants, guide,
        # dates, credentials or account restrictions enter the parse cache.
        Beancount.bind_initial_read(
            workspace,
            config,
            partial(self._read, workspace, owner_repo, actual, head, config, generation),
        )

    def _read(
        self,
        workspace: str,
        owner_repo: bytes,
        branch: str,
        head: str,
        config: LedgerConfig,
        generation: _Generation,
        load: _Load,
    ) -> _ParsedLedger:
        inputs = _inputs(workspace)
        if inputs is None:
            return load()
        key = _Version(owner_repo, branch, head, config, inputs, decimal_context_key())
        with self._lock:
            slot = None
            if self._pending.get(owner_repo) is generation:
                slot = self._slots.get(key)
                if slot and slot.snapshot is not None and time.monotonic() >= slot.expires:
                    self._drop(key)
                    slot = None
                if slot is None:
                    slot = self._slots[key] = _Slot()
        if slot is None:
            return load()
        # Only identical inputs wait for one another. A request that arrived
        # during invalidation can finish on its own copy but cannot republish.
        with slot.lock:
            with self._lock:
                current = self._slots.get(key) is slot
                if current and slot.snapshot is not None:
                    if time.monotonic() < slot.expires:
                        logger.debug("read_version hit=true")
                        return slot.snapshot
                    self._drop(key)
                    current = False
            if not current:
                return load()
            retained = False
            try:
                parsed = load()
                records = _weight(parsed, inputs)
                if records is not None and inputs == _inputs(workspace):
                    with self._lock:
                        if self._slots.get(key) is slot:
                            retained = self._keep(key, slot, parsed, records)
                logger.debug("read_version hit=false retained=%s", retained)
                return parsed
            finally:
                if not retained:
                    self._expire(key, slot)

    def _keep(self, key: _Version, slot: _Slot, parsed: _ParsedLedger, records: int) -> bool:
        # Never evict another in-flight load. The ledger executor bounds them.
        ready = [k for k, s in self._slots.items() if s.snapshot is not None and k != key]
        while (
            len(ready) >= _MAX_VERSIONS
            or sum(k.inputs.size for k in ready) + key.inputs.size > _MAX_BYTES
            or sum(self._slots[k].records for k in ready) + records > _MAX_RECORDS
        ):
            self._drop(ready.pop(0))
        slot.snapshot = parsed
        slot.records = records
        slot.expires = time.monotonic() + self._ttl
        slot.timer = Timer(self._ttl, self._expire, args=(key, slot))
        slot.timer.daemon = True
        try:
            slot.timer.start()
        except RuntimeError:
            # Timer unavailable: the valid load is still good for this request.
            self._drop(key)
            return False
        return True

    def _drop(self, key: _Version) -> None:
        slot = self._slots.pop(key)
        if slot.timer:
            slot.timer.cancel()
            slot.timer = None
        slot.snapshot = None

    def _expire(self, key: _Version, slot: _Slot) -> None:
        with self._lock:
            if self._slots.get(key) is slot:
                self._drop(key)

    def invalidate(self, owner_repo: bytes | None = None) -> None:
        with self._lock:
            if owner_repo is None:
                self._pending.clear()
            else:
                _ = self._pending.pop(owner_repo, None)
            for key in list(self._slots):
                if owner_repo is None or key.owner_repo == owner_repo:
                    self._drop(key)
