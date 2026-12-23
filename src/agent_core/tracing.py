"""Explicit, metadata-only Langfuse observations scoped to one agent turn."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import Context
from dataclasses import dataclass, field
from functools import cache
from typing import Any
from urllib.parse import urlsplit

from agent_core.context import agent_request_id, agent_user_id
from agent_core.services.activity import public_tool_name

logger = logging.getLogger(__name__)

_ID = re.compile(r"(?!sk-|ghs_|ghp_|github_pat_)[a-z0-9][a-z0-9_.-]{0,199}", re.I)
_TRACE_ID = re.compile(r"(?!0{32})[a-f0-9]{32}")


def _identifier(value: object) -> str | None:
    return value if isinstance(value, str) and _ID.fullmatch(value) else None


def _read_env() -> dict[str, Any]:
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    enabled = os.getenv("LANGFUSE_ENABLED", "").lower() not in ("0", "false", "no")
    return {
        "enabled": enabled and bool(secret),
        "base_url": os.getenv("LANGFUSE_BASE_URL")
        or os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
        "public_key": os.getenv("LANGFUSE_PUBLIC_KEY", ""),
        "secret_key": secret,
        "trace_level": os.getenv("LANGFUSE_TRACE_LEVEL", "metadata"),
    }


def _trace_url(config: dict[str, Any], trace_id: str) -> str | None:
    # Langfuse.get_trace_url performs synchronous discovery over HTTP on a cache
    # miss. Keep network I/O off the SSE path, including on a broken exporter.
    project = _identifier(os.getenv("LANGFUSE_PROJECT_ID"))
    base = config["base_url"].rstrip("/")
    url = urlsplit(base)
    if (
        not project
        or url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
    ):
        return None
    return f"{base}/project/{project}/traces/{trace_id}"


def _start(parent: Any, metadata: dict[str, str], **kwargs: Any) -> Any:
    from langfuse import propagate_attributes

    # No inherited OTEL span or baggage. Link children only by explicit parent.
    with propagate_attributes(
        user_id=metadata.get("user_id"),
        session_id=metadata.get("conversation_id"),
        trace_name="agent-turn",
        metadata=metadata,
    ):
        return parent.start_observation(**kwargs)


@contextmanager
def _observation(parent: Any, metadata: dict[str, str], **kwargs: Any) -> Iterator[Any]:
    # SDK context managers can capture application exceptions including messages
    # and stack frames. End observations manually without passing exception data.
    span = None
    if parent is not None:
        try:
            span = Context().run(_start, parent, metadata, **kwargs)
        except Exception:
            logger.warning("Tracing observation unavailable")
    try:
        yield span
    except BaseException:
        if span is not None:
            try:
                span.update(level="ERROR", status_message="interrupted")
            except Exception:
                logger.warning("Tracing status unavailable")
        raise
    finally:
        if span is not None:
            try:
                span.end()
            except Exception:
                logger.warning("Tracing observation cleanup failed")


@dataclass
class AgentTrace:
    """Only correlation values survive the turn. No payloads or SDK callbacks."""

    trace_id: str | None = None
    trace_url: str | None = None
    _root: Any = field(default=None, repr=False)
    _metadata: dict[str, str] = field(default_factory=dict, repr=False)

    @contextmanager
    def tool(self, name: str) -> Iterator[None]:
        with _observation(self._root, self._metadata, name=public_tool_name(name), as_type="tool"):
            yield

    @contextmanager
    def generation(self, model: str) -> Iterator[None]:
        with _observation(
            self._root, self._metadata, name="model", as_type="generation", model=_identifier(model)
        ):
            yield


class TracingManager:
    """Only the exporter client and configuration are shared between requests."""

    def __init__(self) -> None:
        self._config = _read_env()
        self._client: Any = None
        if self._config["enabled"]:
            try:
                from langfuse import Langfuse
                from langfuse.span_filter import is_langfuse_span
                from opentelemetry.sdk.trace import TracerProvider

                # Isolate manual spans from automatic OpenAI/Pydantic AI OTEL
                # instrumentation. Their default exporters may capture content.
                self._client = Langfuse(
                    public_key=self._config["public_key"],
                    secret_key=self._config["secret_key"],
                    base_url=self._config["base_url"],
                    tracer_provider=TracerProvider(),
                    should_export_span=is_langfuse_span,
                )
            except Exception:
                logger.warning("Tracing unavailable")
        self._config.pop("secret_key")
        self._config.pop("public_key")

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def trace(
        self,
        *,
        request_id: str | None = None,
        user_id: str | None = None,
        agent_run_id: str | None = None,
        conversation_id: str | None = None,
        workflow_id: str | None = None,
        model: str | None = None,
    ) -> Iterator[AgentTrace]:
        fields = {
            "user_id": user_id or agent_user_id.get(),
            "request_id": request_id or agent_request_id.get(),
            "agent_run_id": agent_run_id,
            "conversation_id": conversation_id,
            "workflow_id": workflow_id,
            "model": model,
        }
        metadata = {k: v for k, value in fields.items() if (v := _identifier(value))}
        turn = AgentTrace()
        with _observation(self._client, metadata, name="agent-turn", as_type="span") as root:
            if root is not None:
                try:
                    trace_id = root.trace_id
                    if isinstance(trace_id, str) and _TRACE_ID.fullmatch(trace_id):
                        turn.trace_id = trace_id
                        turn.trace_url = _trace_url(self._config, trace_id)
                        if self._config["trace_level"] == "full":
                            turn._root = root
                            turn._metadata = metadata
                except Exception:
                    logger.warning("Tracing identity unavailable")
            try:
                yield turn
            finally:
                turn._root = None
                turn._metadata = {}

    def flush(self) -> None:
        if self.enabled:
            try:
                self._client.flush()
            except Exception:
                logger.warning("Tracing flush failed")

    def shutdown(self) -> None:
        if self.enabled:
            try:
                self._client.shutdown()
            except Exception:
                logger.warning("Tracing shutdown failed")


@cache
def get_tracing_manager() -> TracingManager:
    return TracingManager()
