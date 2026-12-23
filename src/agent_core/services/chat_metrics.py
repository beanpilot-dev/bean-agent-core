"""Per-attempt work counters. Never retain model inputs, tool payloads or ledger data."""

import json
import logging
import re
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ChatWork:
    model_rounds: int = 0
    model_ns: int = 0
    repeated_read_rounds: int = 0
    tool_results: int = 0
    tool_result_bytes: int = 0
    parse_count: int = 0
    parse_ns: int = 0
    worker_wait_ns: int = 0
    # Concurrent parsers in different workspaces share the request counter.
    lock: Lock = field(default_factory=Lock, repr=False)

    def record(self, run_id: str | None, outcome: str) -> None:
        with self.lock:
            fields = {
                "event": "chat.work",
                "agent_run_id": run_id if re.fullmatch(r"[0-9a-f]{32}", run_id or "") else None,
                "outcome": outcome,
                "model_rounds": self.model_rounds,
                "repeated_read_rounds": self.repeated_read_rounds,
                "model_ms": self.model_ns // 1_000_000,
                "tool_results": self.tool_results,
                "tool_result_bytes": self.tool_result_bytes,
                "parse_count": self.parse_count,
                "parse_ms": self.parse_ns // 1_000_000,
                "worker_wait_ms": self.worker_wait_ns // 1_000_000,
            }
        logger.info("%s", json.dumps(fields, separators=(",", ":")))


current_work: ContextVar[ChatWork | None] = ContextVar("chat_work", default=None)


@contextmanager
def model_round() -> Iterator[None]:
    work = current_work.get()
    if work is None:
        yield
        return
    work.model_rounds += 1
    start = time.monotonic_ns()
    try:
        yield
    finally:
        work.model_ns += time.monotonic_ns() - start


@contextmanager
def ledger_parse() -> Iterator[None]:
    work = current_work.get()
    if work is None:
        yield
        return
    start = time.monotonic_ns()
    try:
        yield
    finally:
        with work.lock:
            work.parse_count += 1
            work.parse_ns += time.monotonic_ns() - start


async def measure_chat(
    stream: AsyncGenerator[dict[str, Any], None], run_id: str | None
) -> AsyncGenerator[dict[str, Any], None]:
    """Bind counters only while advancing this stream, never across a caller yield."""
    work = ChatWork()
    outcome = "incomplete"
    saw_snapshot = False
    try:
        async with aclosing(stream):
            while True:
                token = current_work.set(work)
                try:
                    chunk = await anext(stream, None)
                finally:
                    current_work.reset(token)
                if chunk is None:
                    if saw_snapshot and outcome != "failed":
                        outcome = "completed"
                    break
                if chunk.get("type") == "fatal":
                    outcome = "failed"
                if chunk.get("type") == "history_snapshot":
                    saw_snapshot = True
                yield chunk
    except Exception:
        outcome = "failed"
        raise
    finally:
        work.record(run_id, outcome)
