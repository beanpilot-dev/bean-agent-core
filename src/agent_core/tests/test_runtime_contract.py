"""Black-box migration controls. Replay this file against a clean archive of agent-core.

The pinned A run used SaaS 8f3a41d5e3aab11629e6585af9e082e4901f047b and
agent-core 0772e102e016e8f632c4b4284d64cf060fd45f13 on CPython 3.13.14.
Copy this file next to the archived conftest.py and run pytest after uv sync --locked
--extra dev. The same checks run on the current candidate. Only synthetic data is used.
"""

import json
import logging
import re
import secrets
from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.queries import LedgerQueryService

RUN_ID = "e" * 32
PRIOR = [{"role": "user", "content": "repeat"}, {"role": "assistant", "content": "previous"}]
# Required fields and defaulted fields. All string except limits and operations.
SCHEMAS = {
    "ledger_find_accounts": ("query", {"account_type": "", "status": "open", "limit": 20}),
    "ledger_account_balance": ("account", {"as_of_date": ""}),
    "ledger_calculate_balance_adjustment": (
        "observed_date account amount currency",
        {"cutoff": "end_of_day"},
    ),
    "ledger_find_transactions": (
        "",
        {
            "account": "",
            "date_from": "",
            "date_to": "",
            "narration_contains": "",
            "limit": 20,
            "count_by_hint": "",
        },
    ),
    "ledger_get_transaction": ("transaction_ref", {}),
    "ledger_query": ("bql", {}),
    "market_fetch_price": ("instrument", {}),
    "attachment_read": ("attachment_id", {"offset_line": 1, "limit_lines": 100}),
    "attachment_search": ("attachment_id query", {"max_matches": 20}),
    "ledger_prepare_transaction_update": (
        "transaction_ref revision_fingerprint new_transaction_text commit_message",
        {},
    ),
    "ledger_prepare_transaction_delete": (
        "transaction_ref revision_fingerprint commit_message",
        {},
    ),
    "ledger_prepare_price": (
        "price_date base_commodity price quote_commodity source effective_at commit_message",
        {},
    ),
    "ledger_import_transactions": (
        "", {"transactions_text": "", "commit_message": "", "adjustment_request": ""}
    ),
    "ledger_open_account": (
        "account_name",
        {"currency": "", "open_date": "", "display_name": ""},
    ),
    "ledger_prepare_account_close": ("account_name close_date", {"commit_message": ""}),
    "ledger_prepare_change_set": ("operations commit_message", {"adjustment_request": ""}),
    "ledger_prepare_balance_reconciliation": (
        "observed_date account amount currency adjustment_account",
        {"cutoff": "end_of_day", "commit_message": ""},
    ),
    "ledger_prepare_balance_update": (
        "assertion_date account currency adjustment_account",
        {"commit_message": ""},
    ),
}


class FixtureDate(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 23)


class FixtureTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 12, 23, 12, tzinfo=timezone.utc).astimezone(tz)


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    for module in (
        "tests.conftest",
        "services.inspection",
        "services.ledger_paths",
        "services.mutations.sidecar",
    ):
        monkeypatch.setattr(f"agent_core.{module}.date", FixtureDate)
    monkeypatch.setattr("agent_core.services.approvals.contracts.datetime", FixtureTime)


def test_archive_identity():
    if not hasattr(PersonalFinanceAgent, "_build_graph"):
        return  # The candidate intentionally has a different prompt and lock.
    source = Path(__file__).parents[1]
    for path, digest in (
        (
            source.parents[1] / "uv.lock",
            "2a543b8a090aa70948dedeec1a78cd30e919822f8e3dd607db0411517cd53b49",
        ),
        (
            source / "ledger/prompt.md",
            "1d145e880f288b5edccd12f09ff808740a090197968907500d569f9b443927dd",
        ),
        (
            source / "tests/conftest.py",
            "1e234bde7577cb6b00a79a4d7dcf5101d9d9dc3d2bf855ea0b697f2fb17bff0f",
        ),
    ):
        assert sha256(path.read_bytes()).hexdigest() == digest


def calls(*specs) -> dict[str, Any]:
    return {
        "tool_calls": [
            {
                "type": "function",
                "index": i,
                "id": f"call_{name}_{i}",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for i, (name, args) in enumerate(specs)
        ]
    }


class Provider:
    """Intercept SDK HTTP calls, including streaming, without opening sockets."""

    def __init__(self, monkeypatch, reply):
        if hasattr(PersonalFinanceAgent, "_build_graph"):
            import httpx
        else:
            import httpx2 as httpx
        self.sent = []
        monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid/v1")

        async def send(client, request, **kwargs):
            payload = json.loads(request.content)
            self.sent.append(payload)
            part = reply(len(self.sent), payload)
            if isinstance(part, dict):
                for call in part.get("tool_calls", []):
                    call["id"] += f"_{len(self.sent)}"
            if isinstance(part, int):
                return httpx.Response(part, request=request, json={"error": "private marker"})
            streaming = payload.get("stream", False)
            finish = "tool_calls" if "tool_calls" in part else "stop"
            choice = {
                "index": 0,
                "finish_reason": finish,
                "delta" if streaming else "message": {"role": "assistant", **part},
            }
            result = {
                "id": "chatcmpl-fixture",
                "model": "gpt-4o",
                "created": 1798027200,
                "object": "chat.completion.chunk" if streaming else "chat.completion",
                "choices": [choice],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            }
            if not streaming:
                return httpx.Response(200, request=request, json=result)
            body = f"data: {json.dumps(result)}\n\n" if part else ""
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=body + "data: [DONE]\n\n",
            )

        monkeypatch.setattr(httpx.AsyncClient, "send", send)


def stream(agent, workspace):
    return AgentOrchestrator(agent, Mock(), Mock()).run(
        workspace_path=str(workspace),
        repo_url="test",
        token=None,
        user_id="user",
        request_id="test",
        api_key="dummy",
        model="gpt-4o",
        agent_run_id=RUN_ID,
        query="repeat",
        messages=PRIOR,
        conversation_meta={},
    )


def check_snapshot(events, answer):
    (snapshot,) = [event for event in events if event.get("type") == "history_snapshot"]
    assert events[-1] is snapshot
    assert snapshot["run_id"] == RUN_ID
    assert snapshot["messages"] == [
        *PRIOR,
        {"role": "user", "content": "repeat"},
        {"role": "assistant", "content": answer},
    ]
    assert set(snapshot["usage"]) == {"tokens", "duration_ms"}


@pytest.mark.parametrize("repair", [True, False])
async def test_wire_contract(ledger_workspace, monkeypatch, repair):
    provider = Provider(monkeypatch, lambda *_: {"content": "done"})
    if repair:
        with (ledger_workspace / "data/main.beancount").open("a") as ledger:
            ledger.write("2026-10-01 balance Assets:Cash 0 CNY\n")
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    check_snapshot(events, "done")
    (body,) = provider.sent
    assert events[-1]["usage"]["tokens"] == 10
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    expected = {"ledger_find_accounts", "ledger_prepare_balance_update"} if repair else set(SCHEMAS)
    assert {t["function"]["name"] for t in body["tools"]} == expected
    for tool in body["tools"]:
        fn = tool["function"]
        schema = fn["parameters"]
        required, defaults = SCHEMAS[fn["name"]]
        if hasattr(PersonalFinanceAgent, "_build_graph"):
            # The frozen baseline predates these optional inputs.
            defaults = {
                k: v for k, v in defaults.items()
                if k not in {"count_by_hint", "adjustment_request"}
            }
        assert set(schema.get("required", [])) == set(required.split())
        fields = schema["properties"]
        assert set(fields) == set(required.split()) | set(defaults)
        assert {k: v["default"] for k, v in fields.items() if "default" in v} == defaults
        for field, prop in fields.items():
            if field == "operations":
                assert prop["type"] == "array" and prop["items"]["type"] == "object"
            else:
                assert prop["type"] == (
                    "integer" if isinstance(defaults.get(field), int) else "string"
                )


def enable_compact(agent, workspace):
    """A′ adds just two local projections via the archived graph's tool class."""
    if not hasattr(agent, "_build_graph"):
        from benchmark.compact_lookup import COMPACT_TOOLS

        agent.model_tools = [*agent.model_tools, *COMPACT_TOOLS]
        return
    refs = {}

    def resolve(hint: str) -> str:
        """Resolve one exact candidate to a current-request reference."""
        result = LedgerQueryService.find_accounts(str(workspace), hint)
        assert result.total == 1
        ref = secrets.token_hex(8)
        refs[ref] = result.candidates[0]["account_name"]
        return ref

    def count_rows(ref: str) -> int:
        """Count transactions for one exact candidate."""
        escaped = "^" + re.escape(refs[ref]) + "$"
        return LedgerQueryService.find_transactions(str(workspace), escaped, limit=1).total

    cls = type(agent.model_tools[0])
    agent.model_tools = [
        *agent.model_tools,
        cls.from_function(resolve),
        cls.from_function(count_rows),
    ]
    agent.graph = agent._build_graph(agent.model_tools)


def work_record(caplog):
    (record,) = [
        json.loads(r.getMessage())
        for r in caplog.records
        if r.name == "agent_core.services.chat_metrics"
    ]
    assert record["agent_run_id"] == RUN_ID
    assert "repeat" not in str(record.values())
    return record


@pytest.mark.parametrize("compact", [False, True])
async def test_two_dependent_reads(ledger_workspace, monkeypatch, caplog, compact):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    agent = PersonalFinanceAgent()
    if compact:
        enable_compact(agent, ledger_workspace)
    before = {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")}
    reads = []
    for name in ("find_accounts", "find_transactions"):
        method = getattr(LedgerQueryService, name)

        def record(*args, name=name, method=method, **kwargs):
            reads.append(name)
            return method(*args, **kwargs)

        monkeypatch.setattr(LedgerQueryService, name, staticmethod(record))

    def reply(n, body):
        if n == 1:
            return calls(
                ("resolve", {"hint": "Dining"})
                if compact
                else ("ledger_find_accounts", {"query": "Dining"})
            )
        content = body["messages"][-1]["content"]
        if n == 2:
            if compact:
                return calls(("count_rows", {"ref": content}))
            exact = json.loads(content)["candidates"][0]["account_name"]
            return calls(("ledger_find_transactions", {"account": "^" + re.escape(exact) + "$"}))
        if compact:
            assert int(content) == 2
        else:
            result = json.loads(content)
            assert result["total"] == 2
            assert all(row["transaction_ref"] for row in result["rows"])
        return {"content": "2"}

    provider = Provider(monkeypatch, reply)
    events = [e async for e in stream(agent, ledger_workspace)]
    check_snapshot(events, "2")
    assert len(provider.sent) == 3
    assert len(provider.sent[0]["tools"]) == (20 if compact else 18)
    assert reads == ["find_accounts", "find_transactions"]
    work = work_record(caplog)
    assert (work["model_rounds"], work["tool_results"], work["parse_count"]) == (3, 2, 1)
    assert before == {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")}


@pytest.mark.parametrize("failure", ["ledger", "provider", "cancel"])
async def test_failure_paths_without_success(ledger_workspace, monkeypatch, failure, caplog):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    provider = Provider(monkeypatch, lambda *_: 400)
    if failure == "ledger":
        with (ledger_workspace / "data/main.beancount").open("a") as ledger:
            ledger.write("invalid syntax\n")
    running = stream(PersonalFinanceAgent(), ledger_workspace)
    if failure == "cancel":
        async for event in running:
            if event.get("state") == "working":
                break
        await running.aclose()
        assert work_record(caplog)["outcome"] == "incomplete"
    else:
        events = [e async for e in running]
        assert events[-1]["type"] == "fatal"
        assert not any(e.get("type") == "history_snapshot" for e in events)
        assert "private marker" not in str(events)
        assert work_record(caplog)["outcome"] == "failed"
    assert len(provider.sent) == int(failure == "provider")


async def test_title(monkeypatch):
    if hasattr(PersonalFinanceAgent, "_build_graph"):
        from agent_core import agent as legacy
        generate_conversation_title = getattr(legacy, "generate_conversation_title")
    else:
        from agent_core.provider import generate_conversation_title
    provider = Provider(monkeypatch, lambda *_: {"content": "# Test!"})
    assert await generate_conversation_title("repeat", "dummy") == "Test"
    (body,) = provider.sent
    assert body["temperature"] == 0 and not body.get("tools")
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


@pytest.mark.parametrize("answer", ["", "ready"])
async def test_repair_and_approval(ledger_workspace, monkeypatch, answer):
    def reply(n, body):
        if n == 1:
            return calls(("ledger_open_account", {"account_name": "invalid"}))
        if n == 2:
            return {
                "content": answer,
                **calls(
                    (
                        "ledger_open_account",
                        {
                            "account_name": "Assets:Added",
                            "open_date": "2026-01-01",
                        },
                    )
                ),
            }
        return {"content": answer}

    provider = Provider(monkeypatch, reply)
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) in (2, 3)
    (approval,) = [e for e in events if e.get("type") == "approval_required"]
    assert PendingActionService.verify_pending_action(approval["pending_action"]) is None
    assert events.index(approval) < len(events) - 1
    check_snapshot(events, answer)
