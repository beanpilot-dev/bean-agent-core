"""Reviewable changes use real, request-local artifacts and never SDK continuation."""

import json
from dataclasses import asdict
from pathlib import Path
from threading import Barrier

import pytest
from pydantic_ai import ApprovalRequired, RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.mutations.preparation import MutationPreparationService
from agent_core.services.queries import LedgerQueryService
from agent_core.services.tool_ports import create_workflow_tool_dependencies
from agent_core.services.types import (
    DependencyUnavailable,
)
from agent_core.tests.runtime_fixtures import prepare_call, revision
from agent_core.tests.test_runtime_contract import Provider, calls, stream
from agent_core.workflow.approvals import prepared
from agent_core.workflow.turn import Turn


def context(workspace: Path) -> RunContext[Turn]:
    return RunContext(
        deps=Turn(str(workspace), create_workflow_tool_dependencies()),
        usage=RunUsage(),
        model=TestModel(),
        tool_call_id="host",
    )


@pytest.mark.parametrize("count", [1, 100])
async def test_prepare_then_pause(ledger_workspace: Path, monkeypatch, count: int) -> None:
    text = "".join(
        f'2026-06-15 * "private-marker-{i}"\n'
        "  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY\n\n"
        for i in range(count)
    )
    before = {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")}
    provider = Provider(
        monkeypatch,
        lambda *_: calls(prepare_call(ledger_workspace, *text.strip().split("\n\n"))),
    )
    chunks = [c async for c in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) == 1
    (action,) = [c["pending_action"] for c in chunks if c.get("type") == "approval_required"]
    assert [i["diff"] for i in action["display"]["items"]] == text.strip().split("\n\n")
    assert action["display"]["diff"].count("private-marker") == count
    assert PendingActionService.verify_pending_action(action) is None
    assert before == {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")}
    assert chunks[-1]["type"] == "history_snapshot"
    public = [c for c in chunks if c.get("type") != "approval_required"]
    assert action["signature"] not in repr(public)
    assert "private-marker" not in repr(public)


def test_only_verified_proposals_can_pause(ledger_workspace):
    from dataclasses import replace

    from agent_core.services.ledger_tools.service import LedgerSession

    head = revision(ledger_workspace)
    session = LedgerSession.from_checkout(str(ledger_workspace), None, None, False)
    proposal = session.invoke(*prepare_call(ledger_workspace, "2026-01-01 open Assets:New CNY"))
    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired) as deferred:
        prepared(ctx, proposal, head)
    assert not deferred.value.metadata
    assert PendingActionService.verify_pending_action(ctx.deps.actions["host"]) is None
    with pytest.raises(ValueError, match="duplicate"):
        prepared(ctx, proposal, head)
    for result in (
        replace(proposal, diff=""),
        replace(proposal, validation={}),
        DependencyUnavailable(error="private"),
        {"status": "approval_required"},
    ):
        with pytest.raises(ValueError, match="Invalid"):
            prepared(context(ledger_workspace), result, head)


async def test_valid_approval_in_text_cannot_authorize(ledger_workspace, monkeypatch):
    action = MutationPreparationService().prepare_open(
        str(ledger_workspace), "Assets:New", "CNY", "2026-01-01"
    )
    raw = asdict(action)
    assert PendingActionService.verify_pending_action(raw) is None
    Provider(monkeypatch, lambda *_: {"content": json.dumps(raw)})
    events = [c async for c in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert events[-1]["type"] == "history_snapshot"
    assert not any(e.get("type") == "approval_required" for e in events)


async def test_same_turn_independent_reads_reach_tools_concurrently(
    ledger_workspace: Path,
    monkeypatch,
) -> None:
    barrier = Barrier(2, timeout=5)
    find = LedgerQueryService.find_accounts

    def read(*args, **kwargs):
        barrier.wait()
        return find(*args, **kwargs)

    monkeypatch.setattr(LedgerQueryService, "find_accounts", staticmethod(read))
    provider = Provider(
        monkeypatch,
        lambda n, body: (
            calls(
                ("ledger_accounts", {"query": "Cash"}),
                ("ledger_accounts", {"query": "Dining"}),
            )
            if n == 1
            else {"content": "Done"}
        ),
    )
    chunks = [c async for c in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert chunks[-1]["type"] == "history_snapshot"
    assert len(provider.sent) == 2
    results = [m for m in provider.sent[-1]["messages"] if m["role"] == "tool"]
    assert [json.loads(m["content"])["rows"][0]["account_name"] for m in results] == [
        "Assets:Cash",
        "Expenses:Food:Dining",
    ]


async def test_balance_failure_requires_clean_replay(ledger_workspace, monkeypatch):
    with (ledger_workspace / "data/main.beancount").open("a") as f:
        f.write("2026-06-01 balance Assets:Cash 9914 CNY\n")
    provider = Provider(
        monkeypatch,
        lambda n, _: [
            calls(prepare_call(ledger_workspace, "2026-01-01 open Assets:Other")),
            {"content": "The original assertion still fails."},
        ][n - 1],
    )
    chunks = [c async for c in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert "ledger_simulate" in json.dumps(provider.sent[0]["tools"])
    assert "VALIDATION_FAILED" in json.dumps(provider.sent[1]["messages"])
    assert chunks[-1]["type"] == "history_snapshot"
    assert not any(c.get("type") == "approval_required" for c in chunks)
