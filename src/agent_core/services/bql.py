"""Bounded BeanQuery execution on already parsed, read-only snapshots."""

import atexit
import io
import json
import logging
import os
import pickle
import queue
import select
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from beancount.core import data

from ..context import worker_cancelled

logger = logging.getLogger(__name__)
WALL_SECONDS = 5
MAX_SNAPSHOT = 32 * 1024 * 1024
MAX_QUERY = 16 * 1024
MAX_REPLY = 1024 * 1024


class QueryFailure(StrEnum):
    SNAPSHOT = "The ledger snapshot exceeds the BQL transfer limit."
    LIMIT = "BQL resource limit exceeded. Narrow the date range or aggregate fewer columns."


_ERRORS = {
    "statement": "Expected a single SELECT, JOURNAL or BALANCES statement",
    "limit": QueryFailure.LIMIT,
    "query": "BQL query failed",
    "columns": "Invalid BQL column names",
}


class _Payload(io.BytesIO):
    def __init__(self, deadline: float) -> None:
        super().__init__()
        self.deadline = deadline

    def write(self, value, /) -> int:
        _remaining(self.deadline)
        if self.tell() + len(value) > MAX_SNAPSHOT:
            raise OverflowError
        return super().write(value)


def _remaining(deadline: float) -> float:
    cancelled = worker_cancelled.get()
    remaining = deadline - time.monotonic()
    if remaining <= 0 or (cancelled is not None and cancelled.is_set()):
        raise TimeoutError
    return min(0.05, remaining)


class _Worker:
    def __init__(self) -> None:
        # Start a clean interpreter even from a multithreaded server. Pass
        # neither credentials nor workspace paths in the environment or argv.
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).with_name("bql_worker.py"))],
            env={},
            cwd="/",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self.remaining = 32

    def close(self) -> None:
        with self.process:
            self.process.kill()

    def query(self, payload: memoryview, deadline: float) -> tuple[int, dict[str, Any]]:
        source, sink = self.process.stdout, self.process.stdin
        assert source is not None and sink is not None
        # Poll cancellation even while sending a large snapshot. PIPE_BUF is
        # the amount guaranteed writable after poll reports readiness.
        ready = select.poll()
        ready.register(sink, select.POLLOUT)
        while payload:
            if ready.poll(1000 * _remaining(deadline)):
                payload = payload[os.write(sink.fileno(), payload[: select.PIPE_BUF]) :]
        ready.unregister(sink)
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


# The slots also bound direct synchronous callers outside the ledger executor.
_slots: queue.LifoQueue[_Worker | None] = queue.LifoQueue(maxsize=4)
for _ in range(_slots.maxsize):
    _slots.put(None)


@atexit.register
def _shutdown() -> None:
    while not _slots.empty():
        if worker := _slots.get_nowait():
            worker.close()


def query_rows(
    entries: Sequence[data.Directive], options: Mapping[str, Any], bql: str
) -> tuple[list[dict[str, str]], str | None]:
    if len(bql) > MAX_QUERY or len(bql.encode()) > MAX_QUERY:
        return [], QueryFailure.LIMIT
    start = time.monotonic()
    deadline = start + WALL_SECONDS
    try:
        while True:
            try:
                worker = _slots.get(timeout=_remaining(deadline))
                break
            except queue.Empty:
                continue
    except TimeoutError:
        return [], QueryFailure.LIMIT
    reusable = False
    peak = None
    try:
        payload = _Payload(deadline)
        payload.write(b"Q")
        pickle.dump((entries, dict(options), bql), payload, protocol=pickle.HIGHEST_PROTOCOL)
        _remaining(deadline)
        if worker is None:
            worker = _Worker()
        peak, response = worker.query(payload.getbuffer(), deadline)
        if error := response.get("error"):
            result = [], _ERRORS[error]
        else:
            result = response["rows"], None
        reusable = worker.remaining > 0
        return result
    except OverflowError:
        return [], QueryFailure.SNAPSHOT
    except OSError:
        return [], QueryFailure.LIMIT
    except Exception:
        return [], "BQL query failed"
    finally:
        if worker is not None and not reusable:
            worker.close()
            worker = None
        _slots.put_nowait(worker)
        logger.info(
            "bql_worker elapsed_ms=%s peak_rss_kib=%s",
            round((time.monotonic() - start) * 1000),
            peak,
        )
