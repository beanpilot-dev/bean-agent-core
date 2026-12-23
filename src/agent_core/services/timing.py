"""Payload-free timing for fixed preparation and publication stages."""

import logging
import time
from contextlib import contextmanager

from ..context import agent_request_id
from .chat_metrics import current_work

logger = logging.getLogger(__name__)


@contextmanager
def stage_timer(stage: str):
    started = time.monotonic_ns()
    try:
        yield
    finally:
        elapsed = time.monotonic_ns() - started
        if stage == "worker_wait" and (work := current_work.get()) is not None:
            with work.lock:
                work.worker_wait_ns += elapsed
        logger.info(
            "operation_stage completed stage=%s duration_ms=%s request_id=%s",
            stage,
            elapsed // 1_000_000,
            agent_request_id.get(),
        )
