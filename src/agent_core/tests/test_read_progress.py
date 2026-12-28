"""Offline SDK and provider checks for request-local ledger read loops."""

import asyncio
import json
import logging
from unittest.mock import Mock

import pytest
from pydantic_ai.messages import ModelRequest, ToolReturnPart
from pydantic_ai.tools import ToolDefinition

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.chat_metrics import current_work
from agent_core.services.ledger_tools import service
from agent_core.services.runtime_protocol import RuntimeProtocolError
from agent_core.services.types import PreflightResult
from agent_core.tests.runtime_fixtures import prepare_call, revision
from agent_core.tests.test_chat_metrics import reports
from agent_core.tests.test_runtime_contract import Provider, calls, stream
from agent_core.workflow.read_progress import ReadProgress

_MARKER = "private-progress-marker"
_HINT = "repeated unchanged evidence"
_LOOKUP = ("ledger_accounts", {"query": _MARKER})


def warnings(provider):
    return [
        n for n, body in enumerate(provider.sent, start=1) if _HINT in json.dumps(body["messages"])
    ]


@pytest.mark.parametrize("stop", [False, True])
async def test_reordered_parallel_repeat_gets_one_decision(
    ledger_workspace, monkeypatch, caplog, stop
):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    first = ("ledger_query", {"bql": _MARKER})
    second = ("ledger_query", {"bql": "other"})
    query = Mock(return_value={"rows": [], "count": 0})
    monkeypatch.setattr(service, "query", query)

    def reply(n, _):
        if n == 3 and not stop:
            return {"content": "Which account should I use?"}
        return calls(first, second) if n % 2 else calls(second, first)

    provider = Provider(monkeypatch, reply)
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) == 3
    assert warnings(provider) == [3]
    assert not any(e.get("type") == "approval_required" for e in events)
    assert events[-1]["type"] == ("fatal" if stop else "history_snapshot")
    assert _HINT not in json.dumps(events)
    (work,) = reports(caplog)
    assert work["outcome"] == ("failed" if stop else "completed")
    assert work["repeated_read_rounds"] == (2 if stop else 1)
    assert work["model_rounds"] == 3
    assert work["tool_results"] == query.call_count == (6 if stop else 4)
    assert _MARKER not in caplog.text
    assert current_work.get() is None


async def test_mixed_batch_changed_scope_and_recovery(ledger_workspace, monkeypatch):
    second = ("ledger_accounts", {"query": _MARKER, "status": "all"})
    replies = [
        calls(_LOOKUP, _LOOKUP),
        calls(_LOOKUP, second),
        calls(second, _LOOKUP),
        calls(("ledger_accounts", {"query": _MARKER, "limit": 2})),
        {"content": "done"},
    ]
    provider = Provider(monkeypatch, lambda n, _: replies[n - 1])
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert events[-1]["type"] == "history_snapshot"
    assert warnings(provider) == [4]


async def test_changed_result_and_error_start_fresh(ledger_workspace, monkeypatch):
    results = [
        {"count": 1},
        {"count": 2},
        RuntimeProtocolError("BQL_FAILED", "query failed"),
        {"count": 2},
    ]
    monkeypatch.setattr(service, "query", Mock(side_effect=results))
    provider = Provider(
        monkeypatch,
        lambda n, _: calls(("ledger_query", {"bql": _MARKER})) if n <= 4 else {"content": "done"},
    )
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert events[-1]["type"] == "history_snapshot"
    assert not warnings(provider)


async def test_restricted_turn_still_cannot_prepare_after_warning(ledger_workspace, monkeypatch):
    def reply(n, _):
        if n < 3:
            return calls(_LOOKUP)
        return calls(("apply_sealed_plan", {}))

    revision(ledger_workspace)
    provider = Provider(monkeypatch, reply)
    events = [
        e
        async for e in PersonalFinanceAgent().stream(
            "q",
            [],
            api_key="dummy",
            workspace=str(ledger_workspace),
            ledger_context=PreflightResult(status="ERROR", balance_errors_only=True),
        )
    ]
    assert warnings(provider) == [3]
    assert all("apply_sealed_plan" not in json.dumps(p["tools"]) for p in provider.sent)
    assert events[-1]["type"] == "fatal"
    assert not any(e.get("type") == "approval_required" for e in events)


def test_read_inputs_and_results_remain_scoped():
    definition = ToolDefinition(name="count", metadata={"ledger_read": True})
    first = ReadProgress()

    def classify(guard, page, result):
        guard.record(definition, "id", {"page": page}, result)
        message = ModelRequest(parts=[ToolReturnPart("count", result, tool_call_id="id")])
        return guard.finish_round(message)[0]

    assert not classify(first, 1, 0)
    assert not classify(first, 2, 0)
    assert classify(first, 1, 0)
    assert not classify(first, 1, 3)
    assert not classify(ReadProgress(), 1, 3)
    for status in ("ambiguous", "missing", "truncated"):
        assert not classify(first, 1, {"status": status})
        assert classify(first, 1, {"status": status})
    assert not classify(first, 1, {"status": "ERROR"})
    assert not classify(first, 1, 3)


@pytest.mark.parametrize("kind", ["inventory", "count"])
async def test_successful_read_variants_and_normal_approval(ledger_workspace, monkeypatch, kind):
    from agent_core.services.approvals.contracts import PendingActionService

    read = (
        ("ledger_directives", {"kind": "transaction", "account": "Expenses:Food:Dining"})
        if kind == "count"
        else ("ledger_inventory", {"before": "2026-06-01", "account": "Assets:Cash"})
    )
    opening = prepare_call(ledger_workspace, "2026-01-01 open Assets:Example")
    provider = Provider(monkeypatch, lambda n, _: calls(read if n < 3 else opening))
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert warnings(provider) == [3]
    assert events[-1]["type"] == "history_snapshot"
    (action,) = [e["pending_action"] for e in events if e.get("type") == "approval_required"]
    assert PendingActionService.verify_pending_action(action) is None


async def test_cancellation_during_decision_does_not_retry(ledger_workspace, monkeypatch, caplog):
    import httpx2 as httpx

    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    provider = Provider(monkeypatch, lambda n, _: calls(_LOOKUP))
    send = httpx.AsyncClient.send
    waiting = asyncio.Event()

    async def stall(client, request, **kwargs):
        if len(provider.sent) == 2:
            waiting.set()
            await asyncio.Future()
        return await send(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", stall)
    events = []

    async def consume():
        async for event in stream(PersonalFinanceAgent(), ledger_workspace):
            events.append(event)

    async with asyncio.timeout(4):
        task = asyncio.create_task(consume())
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not any(e.get("type") in {"approval_required", "history_snapshot"} for e in events)
    (work,) = reports(caplog)
    assert work["outcome"] == "incomplete"
    assert work["model_rounds"] == 3
    assert work["repeated_read_rounds"] == 1
    assert current_work.get() is None
