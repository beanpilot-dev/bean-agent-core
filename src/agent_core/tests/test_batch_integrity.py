"""The approved unit is the complete group of host-prepared actions in model order."""

import asyncio
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from pydantic_ai import DeferredToolRequests
from pydantic_ai.messages import ToolCallPart

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.approvals.gateway import ToolExecutionGateway
from agent_core.services.transaction_index import TransactionIndex
from agent_core.services.types import ToolApprovalRequired
from agent_core.tests.test_approval_artifacts import context
from agent_core.tests.test_runtime_contract import Provider, calls, stream
from agent_core.workflow.policy import TurnPolicy


def opening(suffix):
    return ("ledger_open_account", {"account_name": f"Assets:{suffix}", "open_date": "2026-01-01"})


def files(workspace: Path):
    return {p: p.read_bytes() for p in workspace.rglob("*.beancount")}


async def review(workspace, monkeypatch, message):
    before = files(workspace)
    provider = Provider(monkeypatch, lambda *_: message)
    events = [e async for e in stream(PersonalFinanceAgent(), workspace)]
    assert len(provider.sent) == 1
    assert files(workspace) == before
    actions = [e["pending_action"] for e in events if e.get("type") == "approval_required"]
    for action in actions:
        assert PendingActionService.verify_pending_action(action) is None
    return events, actions


@pytest.mark.parametrize(
    "failure",
    [
        "invalid",
        "rejected",
        "duplicate",
        "missing",
        "missing_name",
        "empty_function",
        "reordered",
        "other_type",
    ],
)
async def test_incomplete_pair_never_transfers_valid_member(ledger_workspace, monkeypatch, failure):
    message = calls(opening("One"), opening("Two"))
    first, second = message["tool_calls"]
    if failure == "reordered":
        message["tool_calls"].reverse()
    if failure == "other_type":
        second["type"] = "unknown"
    if failure == "missing_name":
        del second["function"]["name"]
    if failure == "empty_function":
        second["function"] = {}
    if failure == "duplicate":
        second["id"] = first["id"]
    if failure == "invalid":
        second["function"]["arguments"] = "{}"
    if failure == "rejected":
        second["function"]["arguments"] = '{"account_name":"invalid"}'
    if failure == "missing":
        # A deferred SDK call without the corresponding gateway result.
        from pydantic_ai import ApprovalRequired

        original = ToolExecutionGateway.prepare_open

        def lose_one(self, workspace, name, *args):
            if name == "Assets:Two":
                raise ApprovalRequired()
            return original(self, workspace, name, *args)

        monkeypatch.setattr(ToolExecutionGateway, "prepare_open", lose_one)
    events, actions = await review(ledger_workspace, monkeypatch, message)
    assert not actions
    assert events[-1]["type"] == "fatal"


async def test_mixed_read_and_opens_merge_in_model_order(ledger_workspace, monkeypatch):
    prepared = Event()
    completion_order = []
    original = ToolExecutionGateway.prepare_open

    def reversed_opens(self, workspace, name, *args):
        if name == "Assets:One":
            assert prepared.wait(timeout=4)
        result = original(self, workspace, name, *args)
        completion_order.append(name)
        prepared.set()
        return result

    monkeypatch.setattr(ToolExecutionGateway, "prepare_open", reversed_opens)
    message = calls(opening("One"), ("ledger_find_accounts", {"query": "Cash"}), opening("Two"))
    events, actions = await review(ledger_workspace, monkeypatch, message)
    assert completion_order == ["Assets:Two", "Assets:One"]
    assert events[-1]["type"] == "history_snapshot"
    (joint,) = actions
    assert joint["action_type"] == "change_set"
    assert joint["validation"]["operation_count"] == 2
    one, two = joint["execution_spec"]["mutation_plan"]["operations"]
    assert "Assets:One" in one["text"] and "Assets:Two" in two["text"]


@pytest.mark.parametrize("checkpoint", [True, False])
async def test_joint_validation_rejects_individually_valid_members(
    ledger_workspace,
    monkeypatch,
    checkpoint,
):
    spec = opening("One")
    if checkpoint:
        spec = (
            "ledger_prepare_balance_reconciliation",
            {
                "observed_date": "2026-05-31",
                "account": "Assets:Bank:Checking",
                "amount": "5100",
                "currency": "CNY",
                "adjustment_account": "Equity:Opening-Balances",
            },
        )
    events, actions = await review(ledger_workspace, monkeypatch, calls(spec, spec))
    assert not actions
    assert events[-1]["type"] == "history_snapshot"
    assert "failed validation together" in events[-1]["messages"][-1]["content"]


async def test_historical_edits_remain_separate(ledger_workspace, monkeypatch):
    sidecar = ledger_workspace / "data/agent_inc"
    with (sidecar / "main.beancount").open("a") as ledger:
        ledger.write('\ninclude "history.beancount"\n')
    (sidecar / "history.beancount").write_text(
        '2026-05-10 * "Previous"\n  Expenses:Food:Dining  5 CNY\n  Assets:Cash  -5 CNY\n'
    )
    index = TransactionIndex.build(str(ledger_workspace))
    edits = [index.search(narration_contains=name)[0] for name in ["Lunch", "Previous"]]
    specs = [
        (
            "ledger_prepare_transaction_delete",
            {
                "transaction_ref": e.transaction_ref,
                "revision_fingerprint": e.revision_fingerprint,
                "commit_message": "fixture",
            },
        )
        for e in edits
    ]
    _, actions = await review(ledger_workspace, monkeypatch, calls(*specs))
    assert [a["execution_spec"]["transaction_ref"] for a in actions] == [
        e.transaction_ref for e in edits
    ]
    assert all(a["policy"]["requires_elevated_review"] for a in actions)


@pytest.mark.parametrize("mismatch", ["foreign", "retried", "duplicated", "wrong_tool"])
def test_deferred_ids_must_match_current_gateway_group(ledger_workspace, mismatch):
    turn = context(ledger_workspace).deps
    outcome = turn.ports.mutations.prepare_open(turn.workspace, "Assets:New", "CNY", "2026-01-01")
    assert isinstance(outcome, ToolApprovalRequired)
    action = outcome.pending_action
    assert PendingActionService.verify_pending_action(action) is None
    policy = TurnPolicy(Mock(), "scripted")
    policy.prepares = {"a": "ledger_open_account"}
    if mismatch != "foreign":
        turn.actions["a"] = action
    name = "ledger_import_transactions" if mismatch == "wrong_tool" else "ledger_open_account"
    call = ToolCallPart(name, {}, tool_call_id="old" if mismatch == "retried" else "a")
    deferred = DeferredToolRequests(approvals=[call] * (2 if mismatch == "duplicated" else 1))
    with pytest.raises(ValueError, match="Incomplete"):
        policy.verified_group(turn, deferred)


async def test_cancelled_group_emits_no_partial_review(ledger_workspace, monkeypatch):
    before = files(ledger_workspace)
    first = Event()
    release = Event()
    original = ToolExecutionGateway.prepare_open

    def delayed(self, workspace, name, *args):
        if name == "Assets:Two":
            assert release.wait(timeout=5)
        result = original(self, workspace, name, *args)
        first.set()
        return result

    monkeypatch.setattr(ToolExecutionGateway, "prepare_open", delayed)
    Provider(monkeypatch, lambda *_: calls(opening("One"), opening("Two")))
    events = []

    async def run():
        async for event in stream(PersonalFinanceAgent(), ledger_workspace):
            events.append(event)

    task = asyncio.create_task(run())
    try:
        assert await asyncio.to_thread(first.wait, 4)
        task.cancel()
        await asyncio.sleep(0)
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not any(e.get("type") in {"history_snapshot", "approval_required"} for e in events)
    assert files(ledger_workspace) == before


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
async def test_repeated_invalid_preparation_avoids_another_dry_run(
    ledger_workspace, monkeypatch, recover, grouped
):
    from agent_core.services.mutations.validator import MutationValidator

    dry_runs = []
    validate = MutationValidator.validate

    def spy(self, *args, **kwargs):
        dry_runs.append(1)
        return validate(self, *args, **kwargs)

    monkeypatch.setattr(MutationValidator, "validate", spy)
    before = files(ledger_workspace)

    def reply(n, body):
        if n > 1:
            last = body["messages"][-1]["content"]
            assert "private-marker" not in last
            assert "ASCII double quotes" in last
            if n == 3:
                assert "unchanged_rejected_input" in last
        header = '"Corrected"' if recover and n == 3 else "private-marker"
        text = f"2026-06-01 * {header}\n  Expenses:Food:Dining  2 CNY\n  Assets:Cash  -2 CNY"
        if grouped:
            return calls(
                (
                    "ledger_prepare_change_set",
                    {
                        "operations": [{"type": "commit_transaction", "transaction_text": text}],
                        "commit_message": f"sample {n}",
                        "adjustment_request": f"quote {n}",
                    },
                )
            )
        return calls(
            (
                "ledger_import_transactions",
                {
                    "transactions_text": text + ("\n" * n),
                    "commit_message": f"sample {n}",
                    "adjustment_request": f"quote {n}",
                },
            )
        )

    provider = Provider(monkeypatch, reply)
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) == 3
    assert files(ledger_workspace) == before
    assert len(dry_runs) == (2 if recover else 1)
    assert events[-1]["type"] == ("history_snapshot" if recover else "fatal")
    assert sum(e.get("type") == "approval_required" for e in events) == int(recover)
