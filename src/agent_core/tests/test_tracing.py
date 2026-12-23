"""Tests for the tracing module (LangFuse SDK v4, OTEL-native)."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent_core.tracing import (
    TracingManager,
    _read_env,
    get_tracing_manager,
)


class TestReadEnv:
    def test_disabled_when_false_string(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_ENABLED", "false")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
        assert _read_env()["enabled"] is False

    def test_disabled_when_no_secret_key(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_ENABLED", "true")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
        assert _read_env()["enabled"] is False

    def test_enabled_when_true_and_key_set(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_ENABLED", "true")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
        assert _read_env()["enabled"] is True

    def test_default_level_is_metadata(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_ENABLED", "true")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
        monkeypatch.delenv("LANGFUSE_TRACE_LEVEL", raising=False)
        assert _read_env()["trace_level"] == "metadata"

    def test_metadata_level(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_TRACE_LEVEL", "metadata")
        assert _read_env()["trace_level"] == "metadata"

    def test_base_url_default(self, monkeypatch):
        monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
        monkeypatch.delenv("LANGFUSE_HOST", raising=False)
        assert _read_env()["base_url"] == "http://localhost:3000"

    def test_base_url_from_langfuse_base_url(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_BASE_URL", "http://langfuse:3000")
        monkeypatch.delenv("LANGFUSE_HOST", raising=False)
        assert _read_env()["base_url"] == "http://langfuse:3000"

    def test_base_url_falls_back_to_langfuse_host(self, monkeypatch):
        monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
        monkeypatch.setenv("LANGFUSE_HOST", "http://old:4000")
        assert _read_env()["base_url"] == "http://old:4000"

    def test_base_url_prefers_langfuse_base_url(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_BASE_URL", "http://new:3000")
        monkeypatch.setenv("LANGFUSE_HOST", "http://old:4000")
        assert _read_env()["base_url"] == "http://new:3000"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://tracing.invalid")
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", "project-1")
    monkeypatch.setenv("LANGFUSE_TRACE_LEVEL", "full")
    with patch("langfuse.Langfuse") as constructor:
        yield constructor.return_value


def test_disabled_manager_does_not_retain_turn_state(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    get_tracing_manager.cache_clear()
    try:
        manager = get_tracing_manager()
        assert manager is get_tracing_manager() and not manager.enabled
        with manager.trace() as trace, trace.tool("attachment_read"):
            assert trace.trace_id is trace.trace_url is None
        manager.flush()
        manager.shutdown()
    finally:
        get_tracing_manager.cache_clear()


@pytest.mark.parametrize("level", ["metadata", "full", "unknown"])
async def test_concurrent_roots_do_not_mix_ids_or_payloads(client, monkeypatch, level, caplog):
    from agent_core.context import agent_request_id, agent_user_id

    monkeypatch.setenv("LANGFUSE_TRACE_LEVEL", level)
    manager = TracingManager()
    roots = [MagicMock(trace_id=c * 32) for c in "ab"]
    client.start_observation.side_effect = roots
    barrier = asyncio.Barrier(2)

    async def run(label, root):
        user = agent_user_id.set(f"user-{label}")
        request = agent_request_id.set(f"request-{label}")
        try:
            with manager.trace(
                conversation_id=f"conv-{label}",
                agent_run_id=f"run-{label}",
                workflow_id=f"flow-{label}",
                model="gpt-4o",
            ) as trace:
                await barrier.wait()
                with trace.generation(model="gpt-4o"):
                    await asyncio.sleep(0)
                with trace.tool("attachment_read" if label == "a" else "ledger_find_accounts"):
                    await asyncio.sleep(0)
                with trace.tool("privatecanary"):
                    pass
            assert trace.trace_id == root.trace_id
            assert (
                trace.trace_url
                == f"https://tracing.invalid/project/project-1/traces/{root.trace_id}"
            )
            with trace.tool("attachment_read"):
                pass
        finally:
            agent_request_id.reset(request)
            agent_user_id.reset(user)

    with patch("langfuse.propagate_attributes") as attributes:
        await asyncio.gather(run("a", roots[0]), run("b", roots[1]))
    for root, tool in zip(roots, ("attachment_read", "ledger_find_accounts"), strict=True):
        root.end.assert_called_once()
        if level == "full":
            assert [c.kwargs["name"] for c in root.start_observation.call_args_list] == [
                "model",
                tool,
                "unknown",
            ]
        else:
            root.start_observation.assert_not_called()
    for call in attributes.call_args_list:
        label = call.kwargs["user_id"][-1]
        assert call.kwargs["session_id"] == f"conv-{label}"
        assert call.kwargs["metadata"] == {
            "user_id": f"user-{label}",
            "request_id": f"request-{label}",
            "conversation_id": f"conv-{label}",
            "workflow_id": f"flow-{label}",
            "agent_run_id": f"run-{label}",
            "model": "gpt-4o",
        }
    calls = str([client.mock_calls, attributes.mock_calls, *(r.mock_calls for r in roots)])
    assert "privatecanary" not in calls + caplog.text
    assert "input=" not in calls and "output=" not in calls
    client.flush.assert_not_called()


@pytest.mark.parametrize("trace_id", [None, "0" * 32, "invalid"])
def test_missing_trace_identity_cannot_reuse_previous_turn(client, trace_id):
    manager = TracingManager()
    root = client.start_observation.return_value
    root.trace_id = "a" * 32
    with manager.trace() as first:
        assert first.trace_id == root.trace_id
    root.trace_id = trace_id
    with manager.trace() as second, second.tool("ledger_query"):
        assert second.trace_id is second.trace_url is None
    root.start_observation.assert_not_called()
    assert root.end.call_count == 2


def test_filtered_attributes_and_optional_project_url(client, monkeypatch):
    monkeypatch.delenv("LANGFUSE_PROJECT_ID")
    client.start_observation.return_value.trace_id = "a" * 32
    with patch("langfuse.propagate_attributes") as propagate:
        with TracingManager().trace(
            user_id="privatecanary@example.com",
            request_id="sk-privatecanary",
            agent_run_id="x" * 250,
            conversation_id="Assets:privatecanary",
            workflow_id="http://privatecanary",
            model="api/key/privatecanary",
        ) as trace:
            assert trace.trace_url is None
    assert propagate.call_args.kwargs["metadata"] == {}
    assert "privatecanary" not in str(client.mock_calls)
    client.get_trace_url.assert_not_called()


@pytest.mark.parametrize("error", [ValueError("privatecanary"), asyncio.CancelledError()])
def test_application_errors_propagate_unchanged_and_sdk_cleanup_never_leaks(client, caplog, error):
    root = client.start_observation.return_value
    root.trace_id = "a" * 32
    child = root.start_observation.return_value
    for span in (root, child):
        span.end.side_effect = span.update.side_effect = RuntimeError("privatecanary")
    with pytest.raises(type(error)) as raised:
        with TracingManager().trace() as trace, trace.tool("attachment_search"):
            raise error
    assert raised.value is error
    root.end.assert_called_once()
    child.end.assert_called_once()
    assert "privatecanary" not in str(client.mock_calls) + caplog.text


def test_sdk_setup_and_shutdown_failures_never_break_application(client, caplog):
    manager = TracingManager()
    root = client.start_observation.return_value
    root.trace_id = "a" * 32
    root.start_observation.side_effect = RuntimeError("privatecanary")
    with manager.trace() as trace, trace.generation(model="gpt-4o"):
        assert trace.trace_id == root.trace_id
    client.start_observation.side_effect = RuntimeError("privatecanary")
    with manager.trace() as trace:
        assert trace.trace_id is None
    client.flush.side_effect = client.shutdown.side_effect = RuntimeError("privatecanary")
    manager.flush()
    manager.shutdown()
    with patch("langfuse.Langfuse", side_effect=RuntimeError("privatecanary")):
        assert not TracingManager().enabled
    assert "privatecanary" not in caplog.text


def test_export_filter_rejects_automatic_agent_spans(client):
    from langfuse import Langfuse
    from langfuse.span_filter import is_langfuse_span

    TracingManager()
    assert isinstance(Langfuse, MagicMock)
    predicate = Langfuse.call_args.kwargs["should_export_span"]
    assert predicate is is_langfuse_span
    for scope in ("pydantic-ai", "opentelemetry.instrumentation.openai"):
        assert not predicate(SimpleNamespace(instrumentation_scope=SimpleNamespace(name=scope)))


def test_deterministic_imports_do_not_load_agent_sdk():
    import subprocess

    program = """
import sys
from agent_core.services.queries import LedgerQueryService
from agent_core.services.activity import ActivityEmitter
from agent_core.tracing import TracingManager
assert not {'langchain', 'langchain_core', 'langgraph', 'pydantic_ai'} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", program], check=True)


def test_sdk_export_isolated_from_ambient_context_and_exception_events(monkeypatch):
    from functools import partial

    from langfuse import Langfuse, propagate_attributes
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_TRACE_LEVEL", "full")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:1")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-offline")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-offline")
    exporter = InMemorySpanExporter()
    with patch("langfuse.Langfuse", partial(Langfuse, span_exporter=exporter)):
        manager = TracingManager()
    try:
        with propagate_attributes(user_id="privatecanary", metadata={"tag": "privatecanary"}):
            with pytest.raises(ValueError):
                with manager.trace(agent_run_id="run-1") as turn:
                    with turn.generation("gpt-4o"):
                        pass
                    with turn.tool("attachment_read"):
                        raise ValueError("privatecanary")
        manager.flush()
        generation, tool, root = exporter.get_finished_spans()
        assert root.parent is None
        assert generation.parent == tool.parent == root.context
        for span in (generation, tool, root):
            assert span.attributes is not None
            assert span.attributes["langfuse.trace.metadata.agent_run_id"] == "run-1"
            assert not span.events
            assert "privatecanary" not in span.to_json()
    finally:
        manager.shutdown()


async def test_expected_approval_pause_does_not_mark_tool_as_failed(client):
    client.start_observation.return_value.trace_id = "a" * 32
    from pydantic_ai import ApprovalRequired

    from agent_core.workflow.policy import TurnPolicy

    async def prepare(args):
        raise ApprovalRequired()

    manager = TracingManager()
    with manager.trace() as trace:
        policy = TurnPolicy(trace, "gpt-4o")
        call = MagicMock(tool_name="ledger_open_account")
        with pytest.raises(ApprovalRequired):
            await policy.wrap_tool_execute(
                MagicMock(), call=call, tool_def=MagicMock(), args={}, handler=prepare
            )
    tool = client.start_observation.return_value.start_observation.return_value
    tool.end.assert_called_once()
    tool.update.assert_not_called()
