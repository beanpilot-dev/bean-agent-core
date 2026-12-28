"""Controlled comparison of the single-call account count with the lookup pair."""

import asyncio
import logging
import threading
from unittest.mock import Mock, patch

import pytest
from beancount import loader

from agent_core.agent import PersonalFinanceAgent
from agent_core.tests.runtime_fixtures import revision
from agent_core.tests.test_approval_artifacts import context
from agent_core.tests.test_runtime_contract import (
    Provider,
    calls,
    check_snapshot,
    stream,
    work_record,
)
from agent_core.workflow.tools import MODEL_TOOLS, invoke
from benchmark.compact_lookup import COMPACT_TOOLS, COMPOSED_TOOLS, count_hint, references, resolve


async def test_composed_count_on_wire(ledger_workspace, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    names = {t.name for t in MODEL_TOOLS}
    assert "count_hint" not in names
    assert [t.name for t in COMPACT_TOOLS] == ["resolve", "count_rows"]
    agent = PersonalFinanceAgent()
    agent.model_tools.extend(COMPOSED_TOOLS)
    provider = Provider(
        monkeypatch,
        lambda n, _: calls(("count_hint", {"hint": "Dining"})) if n == 1 else {"content": "2"},
    )
    with patch.object(loader, "_uncached_load_file", wraps=loader._uncached_load_file) as loads:
        events = [event async for event in stream(agent, ledger_workspace)]
    check_snapshot(events, "2")
    first, last = provider.sent
    tools = {t["function"]["name"]: t["function"] for t in first["tools"]}
    assert set(tools) == names | {"count_hint"}
    assert set(tools["count_hint"]["parameters"]["properties"]) == {"hint"}
    assert [m["content"] for m in last["messages"] if m["role"] == "tool"] == ["2"]
    work = work_record(caplog)
    assert (work["model_rounds"], work["tool_results"], work["parse_count"]) == (2, 1, 1)
    assert loads.call_count == 1


async def test_an_exact_count_preserves_filters_and_paging(ledger_workspace):
    revision(ledger_workspace)
    ctx = context(ledger_workspace)
    args = {"kind": "transaction", "account": "Expenses:Food:Dining", "limit": 1}
    page = await invoke(ctx, "ledger_directives", args)
    assert page["total"] == 2 and page["count"] == 1 and page["truncated"]
    for filter in ({"text": "Lunch"}, {"date_from": "2026-05-01"}, {"date_to": "2025-01-01"}):
        page = await invoke(ctx, "ledger_directives", {**args, **filter})
        assert page["total"] == page["count"] == 1
    assert (await invoke(ctx, "ledger_directives", {**args, "account": "Expenses:Food"}))[
        "total"
    ] == 0
    unsupported = await invoke(ctx, "ledger_directives", {**args, "count_by_hint": "Dining"})
    assert unsupported["error"] == "INVALID_ARGUMENTS"


async def test_benchmark_controls_never_run_in_scoped_conversations(ledger_workspace):
    ctx = context(ledger_workspace)
    ctx.deps.whitelist = ["Assets"]
    for tool in (count_hint, resolve):
        with pytest.raises(ValueError, match="unavailable"):
            await tool(ctx, "Cash")
    assert not references(ctx.deps)


@pytest.mark.parametrize(
    "total,truncated,expected",
    [
        (0, False, "missing"),
        (2, False, "ambiguous"),
        (120, True, "truncated"),
    ],
)
async def test_composition_stops_before_count(ledger_workspace, total, truncated, expected):
    ctx = context(ledger_workspace)
    ctx.deps.ledger = Mock()
    ctx.deps.ledger.invoke.return_value = {"rows": [], "total": total, "truncated": truncated}
    assert await count_hint(ctx, "Cash") == expected
    ctx.deps.ledger.invoke.assert_called_once_with("ledger_accounts", {"query": "Cash"})


async def test_cancel_during_lookup_prevents_dependent_read(ledger_workspace):
    ctx = context(ledger_workspace)
    ctx.deps.ledger = Mock()
    started = threading.Event()
    release = threading.Event()

    def wait(*args):
        started.set()
        release.wait(5)
        return {"rows": [{"account_name": "Assets:Cash"}], "total": 1, "truncated": False}

    ctx.deps.ledger.invoke.side_effect = wait
    task = asyncio.create_task(count_hint(ctx, "Cash"))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    ctx.deps.ledger.invoke.assert_called_once()
