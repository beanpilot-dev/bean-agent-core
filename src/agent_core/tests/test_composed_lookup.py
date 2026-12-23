"""Controlled comparison of the single-call account count with the lookup pair."""

import asyncio
import json
import logging
import threading
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from beancount import loader
from pydantic_ai import ModelRetry

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.types import AccountSearchResult, LedgerConfig, QueryResult
from agent_core.tests.test_approval_artifacts import context
from agent_core.tests.test_runtime_contract import (
    SCHEMAS,
    Provider,
    calls,
    check_snapshot,
    stream,
    work_record,
)
from agent_core.workflow.analysis import ledger_find_transactions
from agent_core.workflow.tools import MODEL_TOOLS
from benchmark.compact_lookup import COMPACT_TOOLS, COMPOSED_TOOLS, count_hint, references, resolve


async def test_composed_count_on_wire(ledger_workspace, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    assert len(MODEL_TOOLS) == 18
    assert {t.name for t in MODEL_TOOLS} == set(SCHEMAS)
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
    assert set(tools) == set(SCHEMAS) | {"count_hint"}
    assert set(tools["count_hint"]["parameters"]["properties"]) == {"hint"}
    assert [m["content"] for m in last["messages"] if m["role"] == "tool"] == ["2"]
    work = work_record(caplog)
    assert (work["model_rounds"], work["tool_results"], work["parse_count"]) == (2, 1, 1)
    assert loads.call_count == 1


async def test_count_in_default_catalog_only_returns_total(ledger_workspace, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    provider = Provider(
        monkeypatch,
        lambda n, _: (
            calls(("ledger_find_transactions", {"count_by_hint": "Dining"}))
            if n == 1
            else {"content": "2"}
        ),
    )
    with patch.object(loader, "_uncached_load_file", wraps=loader._uncached_load_file) as loads:
        events = [event async for event in stream(PersonalFinanceAgent(), ledger_workspace)]
    check_snapshot(events, "2")
    first, last = provider.sent
    assert {t["function"]["name"] for t in first["tools"]} == set(SCHEMAS)
    (reply,) = [m["content"] for m in last["messages"] if m["role"] == "tool"]
    assert json.loads(reply) == {"status": "SUCCESS", "total": 2}
    work = work_record(caplog)
    assert (work["model_rounds"], work["tool_results"], work["parse_count"]) == (2, 1, 1)
    assert loads.call_count == 1


@pytest.mark.parametrize(
    "extra",
    [
        {"account": ".*"},
        {"date_from": "2026-01-01"},
        {"date_to": "2026-01-01"},
        {"narration_contains": "sample"},
        {"limit": 1},
    ],
)
async def test_count_never_discards_search_filters(tmp_path, extra):
    ctx = context(tmp_path)
    queries = Mock()
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries)
    with pytest.raises(ModelRetry, match="count_by_hint alone"):
        await ledger_find_transactions(ctx, count_by_hint="test", **extra)
    assert not queries.mock_calls


async def test_count_requires_both_permissions_and_unrestricted_scope(tmp_path):
    ctx = context(tmp_path)
    queries = Mock()
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries)
    for tool in ("ledger_find_transactions", "ledger_find_accounts"):
        ctx.deps.allowed_tools = frozenset({tool})
        with pytest.raises(ValueError, match="unavailable"):
            await ledger_find_transactions(ctx, count_by_hint="test")
    ctx.deps.allowed_tools = frozenset({"ledger_find_transactions", "ledger_find_accounts"})
    ctx.deps.whitelist = ["Assets"]
    with pytest.raises(ModelRetry, match="unavailable"):
        await ledger_find_transactions(ctx, count_by_hint="test")
    assert not queries.mock_calls
    ctx.deps.whitelist = None
    for fields in ({"status": "closed"}, {"within_conversation_scope": False}):
        queries.find_accounts.return_value = AccountSearchResult(
            total=1, candidates=[{"account_name": "private-marker", **fields}]
        )
        result = await ledger_find_transactions(ctx, count_by_hint="test")
        assert result == {"status": "missing"}
    queries.find_transactions.assert_not_called()
    assert "_comparison_refs" not in vars(ctx.deps)


async def test_scoped_count_can_recover_without_leaking_results(ledger_workspace, monkeypatch):
    replies = [
        calls(("ledger_find_transactions", {"count_by_hint": "Dining"})),
        calls(("ledger_find_accounts", {"query": "Dining"})),
        {"content": "Which in-scope account should I use?"},
    ]
    provider = Provider(monkeypatch, lambda n, _: replies[n - 1])
    events = [
        event
        async for event in PersonalFinanceAgent().stream(
            "count", [], api_key="dummy", workspace=str(ledger_workspace), whitelist=["Assets"]
        )
    ]
    first, retry, last = provider.sent
    assert "do not use count_by_hint" in first["messages"][0]["content"]
    assert "unavailable in scoped conversations" in retry["messages"][-1]["content"]
    assert "total" not in retry["messages"][-1]["content"]
    (candidate,) = json.loads(last["messages"][-1]["content"])["candidates"]
    assert not candidate["within_conversation_scope"]
    assert events[-1]["type"] == "history_snapshot"
    assert all(event.get("type") != "approval_required" for event in events)


async def test_composition_counts_transactions_once_and_only_for_exact_account(tmp_path: Path):
    ctx = context(tmp_path)
    ctx.deps.ledger_config = LedgerConfig(entry_path="other.beancount")
    (tmp_path / "other.beancount").write_text(
        '2020-01-01 open Expenses:Travel CNY\n  name: "旅行"\n'
        "2020-01-01 open Expenses:Travel:Car CNY\n"
        "2020-01-01 open Assets:Cash CNY\n"
        "2020-01-01 open Assets:Unused CNY\n"
        "2020-01-01 open Assets:Old CNY\n"
        "2020-01-02 close Assets:Old\n"
        '2020-01-03 * "Split"\n'
        "  Expenses:Travel 1 CNY\n  Expenses:Travel 2 CNY\n  Assets:Cash -3 CNY\n"
        '2020-01-04 * "Child"\n  Expenses:Travel:Car 1 CNY\n  Assets:Cash -1 CNY\n'
    )
    initial_fields = set(vars(ctx.deps))
    assert await ledger_find_transactions(ctx, count_by_hint="旅行") == {
        "status": "SUCCESS",
        "total": 1,
    }
    assert await ledger_find_transactions(ctx, count_by_hint="Unused") == {
        "status": "SUCCESS",
        "total": 0,
    }
    for hint, reason in (("Old", "missing"), ("Travel", "ambiguous")):
        assert await ledger_find_transactions(ctx, count_by_hint=hint) == {"status": reason}
    assert set(vars(ctx.deps)) == initial_fields
    ref = await resolve(ctx, "Cash")
    assert await count_hint(ctx, "旅行") == 1
    assert await count_hint(ctx, "Unused") == 0
    assert await count_hint(ctx, "Old") == "missing"
    assert await count_hint(ctx, "Travel") == "ambiguous"
    assert references(ctx.deps) == {ref: "Assets:Cash"}


async def test_composition_stops_before_count_and_sanitizes_errors(tmp_path: Path):
    ctx = context(tmp_path)
    queries = Mock()
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries)
    ctx.deps.allowed_tools = frozenset({"ledger_find_accounts", "ledger_prepare_balance_update"})
    with pytest.raises(ValueError, match="unavailable"):
        await count_hint(ctx, "Test")
    ctx.deps.allowed_tools = frozenset({"count_hint"})
    ctx.deps.whitelist = ["Assets"]
    with pytest.raises(ValueError, match="unavailable"):
        await count_hint(ctx, "Test")
    queries.find_accounts.assert_not_called()
    ctx.deps.whitelist = None
    queries.find_accounts.return_value = AccountSearchResult(status="ERROR", error="private")
    with pytest.raises(ModelRetry, match="^Invalid account hint$"):
        await count_hint(ctx, "")
    matches = AccountSearchResult(total=21, truncated=True, candidates=[{"account_name": "A.B"}])
    queries.find_accounts.return_value = matches
    assert await count_hint(ctx, "Test") == "truncated"
    matches.truncated = False
    assert await count_hint(ctx, "Test") == "ambiguous"
    matches.total = 0
    assert await count_hint(ctx, "Test") == "missing"
    queries.find_transactions.assert_not_called()
    matches.total = 1
    queries.find_transactions.return_value = QueryResult(status="ERROR", error="private")
    with pytest.raises(ModelRetry, match="^Transaction lookup failed$"):
        await count_hint(ctx, "Test")
    queries.find_transactions.assert_called_once_with(
        str(tmp_path), r"^A\.B$", limit=1, ledger_config=None
    )
    assert not references(ctx.deps)


async def test_cancel_during_lookup_prevents_dependent_read(tmp_path):
    started, release = threading.Event(), threading.Event()

    def search(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return AccountSearchResult(total=1, candidates=[{"account_name": "fixture"}])

    ctx = context(tmp_path)
    queries = Mock()
    queries.find_accounts.side_effect = search
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries)
    task = asyncio.create_task(ledger_find_transactions(ctx, count_by_hint="fixture"))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    queries.find_transactions.assert_not_called()
