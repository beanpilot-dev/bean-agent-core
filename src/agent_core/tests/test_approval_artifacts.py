"""Exercise real graph nodes and tool calls with a deterministic model."""

import json
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.queries import LedgerQueryService
from agent_core.services.types import PendingAction
from agent_core.workflow.approvals import mutation_response, pending_actions


class ScriptedModel:
    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = calls
        self.tools: set[str] = set()
        self.results: list[ToolMessage] = []

    def bind_tools(self, tools):
        self.tools = {tool.name for tool in tools}
        return self

    async def ainvoke(self, messages, config):
        self.results = [m for m in messages if isinstance(m, ToolMessage)]
        if self.results:
            return AIMessage(content="Done")
        return AIMessage(content="", tool_calls=self.calls)


async def _run(monkeypatch, workspace, model, context=None):
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_: model)
    return [
        chunk
        async for chunk in PersonalFinanceAgent().stream(
            query="test",
            prior=[],
            model="scripted",
            api_key="dummy",
            workspace=str(workspace),
            ledger_context=context,
        )
    ]


@pytest.mark.parametrize("count", [1, 100])
async def test_model_receives_bounded_summary_and_host_receives_exact_action(
    ledger_workspace: Path, monkeypatch, count: int
) -> None:
    text = "".join(
        f'2026-06-15 * "private-marker-{i}"\n'
        "  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY\n\n"
        for i in range(count)
    )
    model = ScriptedModel(
        [
            {
                "name": "ledger_import_transactions",
                "args": {"transactions_text": text, "commit_message": "synthetic"},
                "id": "batch",
            }
        ]
    )
    chunks = await _run(monkeypatch, ledger_workspace, model)
    (result,) = model.results
    assert result.artifact is None and isinstance(result.content, str)
    assert len(result.content.encode()) < 400
    assert json.loads(result.content)["transaction_count"] == count
    assert "private-marker" not in result.content
    (action,) = [c["pending_action"] for c in chunks if c.get("type") == "approval_required"]
    assert action["execution_spec"]["transactions_text"] == text
    assert action["display"]["diff"] == text
    assert PendingActionService.verify_pending_action(action) is None
    assert chunks[-1]["messages"] == [
        {"role": "user", "content": "test"},
        {"role": "assistant", "content": "Done"},
    ]


def test_missing_artifact_cannot_create_flag_only_approval() -> None:
    message = ToolMessage(content='{"status":"approval_required"}', tool_call_id="a")
    with pytest.raises(ValueError, match="Missing approval"):
        pending_actions({"messages": [message]})


async def test_same_turn_independent_reads_reach_tools_concurrently(
    ledger_workspace: Path,
    monkeypatch,
) -> None:
    # A serial executor would break this barrier before the second call.
    barrier = Barrier(2, timeout=5)
    find = LedgerQueryService.find_accounts

    def read(*args, **kwargs):
        barrier.wait()
        return find(*args, **kwargs)

    monkeypatch.setattr(LedgerQueryService, "find_accounts", staticmethod(read))
    model = ScriptedModel(
        [
            {"name": "ledger_find_accounts", "args": {"query": name}, "id": name}
            for name in ("Cash", "Dining")
        ]
    )
    chunks = await _run(monkeypatch, ledger_workspace, model)
    assert [m.tool_call_id for m in model.results] == ["Cash", "Dining"]
    assert chunks[-1]["type"] == "history_snapshot"


async def test_balance_repair_limits_binding_and_execution(ledger_workspace, monkeypatch):
    model = ScriptedModel(
        [
            {
                "name": "ledger_open_account",
                "args": {"account_name": "Assets:Other", "open_date": "2020-01-01"},
                "id": "forbidden",
            }
        ]
    )
    chunks = await _run(monkeypatch, ledger_workspace, model, {"balance_errors_only": True})
    assert model.tools == {"ledger_find_accounts", "ledger_prepare_balance_update"}
    assert model.results[0].status == "error"
    assert not any(c.get("type") == "approval_required" for c in chunks)


def test_direct_port_approval_keeps_execution_in_artifact():
    content, artifact = mutation_response(PendingAction(execution_spec={"private-marker": True}))
    assert "private-marker" not in content
    assert json.loads(content)["status"] == "approval_required"
    assert artifact and artifact["execution_spec"] == {"private-marker": True}
