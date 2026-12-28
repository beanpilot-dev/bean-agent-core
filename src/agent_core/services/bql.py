"""Bounded BeanQuery execution on already parsed, read-only snapshots."""

import atexit
import json
import logging
import os
import pickle
import select
import subprocess
import sys
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from threading import Condition, Timer
from typing import Any, Protocol

from beancount.core import data
from beancount.core.amount import Amount
from beancount.core.position import Cost

from ..context import worker_cancelled

logger = logging.getLogger(__name__)
WALL_SECONDS = 5
MAX_SNAPSHOT = 32 * 1024 * 1024
MAX_QUERY = 16 * 1024
MAX_REPLY = 1024 * 1024
_BATCH = 128
_MAX_AGE = 120


class QueryFailure(StrEnum):
    SNAPSHOT = "The ledger snapshot exceeds the BQL transfer limit."
    LIMIT = "BQL resource limit exceeded. Narrow the date range or aggregate fewer columns."


_ERRORS = {
    "statement": "Expected a single SELECT, JOURNAL or BALANCES statement",
    "limit": QueryFailure.LIMIT,
    "query": "BQL query failed",
    "columns": "Invalid BQL column names",
}


class _Writer(Protocol):
    def write(self, block: bytes, /) -> int: ...


@dataclass(frozen=True, eq=False)
class QuerySnapshot:
    """One load of one workspace. Never match workers by path, head or object id."""

    entries: Sequence[data.Directive]
    options: Mapping[str, Any]
    root: Path | None = None

    def query(self, bql: str) -> tuple[list[dict[str, str]], str | None]:
        return execute(self, bql)

    def send(self, sink: _Writer) -> None:
        # Metadata is queryable, including in expressions. Strip host paths
        # before transfer. Memoize filenames locally, never across workspaces.
        @lru_cache(maxsize=256)
        def relative(name: str) -> str:
            path = Path(name)
            if self.root and path.is_absolute() and ".." not in path.parts:
                if path.is_relative_to(self.root):
                    return str(path.relative_to(self.root))
            return "<generated>"

        def clean(meta: Mapping[str, object] | None):
            if not meta:
                return meta
            return {**meta, "filename": relative(str(meta.get("filename", "")))}

        # Reduce directly to native constructors. Building a second graph
        # of named tuples first makes the parent visit every posting twice.
        def directive(item: data.Directive):
            return type(item), (clean(item.meta), *item[1:])

        def posting(item: data.Posting):
            return data.Posting, (*item[:-1], clean(item.meta))

        def document(item: data.Document):
            return data.Document, (
                clean(item.meta),
                item.date,
                item.account,
                relative(item.filename),
                item.tags,
                item.links,
            )

        def fields(item: Amount | Cost):
            return type(item), tuple(item)

        reducers: dict[type, Any] = {kind: directive for kind in data.ALL_DIRECTIVES}
        reducers.update(
            {data.Document: document, data.Posting: posting, Amount: fields, Cost: fields}
        )
        options = dict(self.options)
        options.update(filename="<ledger>", include=[], documents=[], pythonpath=[])
        _ = sink.write(b"S")
        pickle.dump((options, len(self.entries)), sink, protocol=pickle.HIGHEST_PROTOCOL)
        # Each batch has its own pickle memo. Bound temporary object lifetime
        # and overlap projection with decoding instead of buffering a second ledger.
        for start in range(0, len(self.entries), _BATCH):
            rows = self.entries[start : start + _BATCH]
            if any(type(e) not in data.ALL_DIRECTIVES for e in rows):
                raise ValueError("Unexpected directive")
            encoder = pickle.Pickler(sink, protocol=pickle.HIGHEST_PROTOCOL)
            encoder.dispatch_table = reducers
            encoder.dump(rows)


def _remaining(deadline: float) -> float:
    cancelled = worker_cancelled.get()
    remaining = deadline - time.monotonic()
    if remaining <= 0 or (cancelled is not None and cancelled.is_set()):
        raise TimeoutError
    return min(0.05, remaining)


class _Transfer:
    """Cancellable, byte-bounded output for the parent's private pipe."""

    def __init__(self, fd: int, deadline: float) -> None:
        self.fd: int = fd
        self.deadline: float = deadline
        self.sent: int = 0
        self.ready: select.poll = select.poll()
        self.ready.register(fd, select.POLLOUT)

    def write(self, block: bytes, /) -> int:
        self.sent += len(block)
        if self.sent > MAX_SNAPSHOT:
            raise OverflowError
        payload = memoryview(block)
        while payload:
            if self.ready.poll(1000 * _remaining(self.deadline)):
                payload = payload[os.write(self.fd, payload[: select.PIPE_BUF]) :]
        return len(block)


class _Worker:
    def __init__(self, snapshot: QuerySnapshot) -> None:
        # A clean interpreter is permanently bound to one input. LC_ALL=C
        # avoids mapping the system locale archive into the address budget.
        script = Path(__file__).with_name("bql_worker.py")
        self.process: subprocess.Popen[bytes] = subprocess.Popen(
            [sys.executable, "-I", "-B", "-X", "utf8", str(script)],
            env={"LC_ALL": "C"},
            cwd="/",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.snapshot: weakref.ReferenceType[QuerySnapshot] = weakref.ref(snapshot)
        self.install_time: float = 0.0
        self.prefer_until: float = float("inf")
        self.snapshot_bytes: int = 0
        self.remaining: int = 32
        self.expires: float = time.monotonic() + _MAX_AGE
        self.timer: Timer | None = None

    def close(self) -> None:
        if self.timer:
            self.timer.cancel()
            self.timer = None
        with self.process:
            self.process.kill()

    def query(self, bql: str, deadline: float) -> tuple[int, dict[str, Any]]:
        source, sink = self.process.stdout, self.process.stdin
        assert source is not None and sink is not None
        transfer = _Transfer(sink.fileno(), deadline)
        if not self.snapshot_bytes:
            started = time.monotonic()
            snapshot = self.snapshot()
            assert snapshot is not None
            snapshot.send(transfer)
            self.snapshot_bytes = transfer.sent
            self.install_time = time.monotonic() - started
        self.prefer_until = time.monotonic() + self.install_time
        # The same input budget applies on a hit, even for a longer statement.
        command = b"Q" + pickle.dumps(bql, protocol=pickle.HIGHEST_PROTOCOL)
        if len(command) + self.snapshot_bytes > MAX_SNAPSHOT:
            raise OverflowError
        _ = transfer.write(command)
        ready = select.poll()
        ready.register(source, select.POLLIN)
        reply = bytearray()
        while not reply.endswith(b"\n"):
            if ready.poll(1000 * _remaining(deadline)):
                block = os.read(source.fileno(), 65536)
                if not block or len(reply) + len(block) > MAX_REPLY:
                    raise OSError
                reply.extend(block)
        self.remaining -= 1
        peak, body = reply.split(b" ", 1)
        return int(peak), json.loads(body)


class _Pool:
    """Exclusive leases. Prefer a warm worker over another full-ledger transfer."""

    def __init__(self, capacity: int) -> None:
        self.maxsize: int = capacity
        self._active: set[_Worker] = set()
        self._idle: list[_Worker] = []
        self._lock: Condition = Condition()

    def qsize(self) -> int:
        with self._lock:
            return self.maxsize - len(self._active)

    def take(self, snapshot: QuerySnapshot, deadline: float) -> _Worker:
        with self._lock:
            while True:
                timeout = _remaining(deadline)
                now = time.monotonic()
                for worker in reversed(self._idle):
                    if worker.expires <= now or worker.process.poll() is not None:
                        self._idle.remove(worker)
                        worker.close()
                        continue
                    if worker.snapshot() is snapshot:
                        self._idle.remove(worker)
                        worker.prefer_until = now + worker.install_time
                        self._active.add(worker)
                        return worker
                # Allow one installation of this snapshot at a time. Once the
                # statement runs, waiting longer than another upload costs more
                # than opening a parallel worker. Other snapshots never wait
                # for this preference, only for the hard global slot bound.
                prefer = any(
                    w.snapshot() is snapshot and w.prefer_until > now for w in self._active
                )
                if len(self._active) < self.maxsize and not prefer:
                    if len(self._active) + len(self._idle) == self.maxsize:
                        self._idle.pop(0).close()
                    worker = _Worker(snapshot)
                    self._active.add(worker)
                    return worker
                _ = self._lock.wait(timeout)

    def _expire(self, worker: _Worker) -> None:
        with self._lock:
            if worker in self._idle:
                self._idle.remove(worker)
                worker.close()

    def release(self, worker: _Worker, snapshot: QuerySnapshot) -> None:
        with self._lock:
            self._active.remove(worker)
            try:
                delay = worker.expires - time.monotonic()
                if delay <= 0 or worker.remaining <= 0:
                    worker.close()
                    return
                if worker.timer is None:
                    # Reap at the earlier of snapshot disposal and hard expiry.
                    worker.snapshot = weakref.ref(snapshot, lambda _: self._expire(worker))
                    worker.timer = Timer(delay, self._expire, args=(worker,))
                    worker.timer.daemon = True
                    try:
                        worker.timer.start()
                    except RuntimeError:
                        worker.close()
                        return
                self._idle.append(worker)
            finally:
                self._lock.notify_all()

    def close(self) -> None:
        with self._lock:
            while self._idle:
                self._idle.pop().close()


_slots = _Pool(4)


@atexit.register
def _shutdown() -> None:
    _slots.close()


def query_rows(
    entries: Sequence[data.Directive], options: Mapping[str, Any], bql: str
) -> tuple[list[dict[str, str]], str | None]:
    return execute(QuerySnapshot(entries, options), bql)


def execute(snapshot: QuerySnapshot, bql: str) -> tuple[list[dict[str, str]], str | None]:
    if len(bql) > MAX_QUERY or len(bql.encode()) > MAX_QUERY:
        return [], QueryFailure.LIMIT
    start = time.monotonic()
    deadline = start + WALL_SECONDS
    try:
        worker = _slots.take(snapshot, deadline)
    except OSError:
        return [], QueryFailure.LIMIT
    hit = bool(worker.snapshot_bytes)
    peak = None
    reusable = False
    try:
        peak, response = worker.query(bql, deadline)
        result: tuple[list[dict[str, str]], str | None]
        if error := response.get("error"):
            result = [], _ERRORS[error]
        else:
            result = response["rows"], None
        reusable = True
        return result
    except OverflowError:
        return [], QueryFailure.SNAPSHOT
    except OSError:
        return [], QueryFailure.LIMIT
    except Exception:
        return [], "BQL query failed"
    finally:
        if not reusable:
            worker.remaining = 0
        _slots.release(worker, snapshot)
        logger.info(
            "bql_worker elapsed_ms=%s peak_rss_kib=%s snapshot_hit=%s snapshot_bytes=%s",
            round((time.monotonic() - start) * 1000),
            peak,
            hit,
            worker.snapshot_bytes,
        )
