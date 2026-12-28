"""Review only one complete snapshot transition per turn."""

import asyncio
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from pydantic_ai import DeferredToolRequests
from pydantic_ai.messages import ToolCallPart

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.ledger_tools import service
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.tests.runtime_fixtures import prepare_call, revision
from agent_core.tests.test_approval_artifacts import context
from agent_core.tests.test_runtime_contract import Provider, calls, stream
from agent_core.workflow.policy import TurnPolicy

ONE = "2026-01-01 open Assets:One"
TWO = "2026-01-01 open Assets:Two"


def files(workspace: Path):
    return {p: p.read_bytes() for p in workspace.rglob("*.beancount")}


async def review(workspace, monkeypatch, *replies):
    before = files(workspace)
    provider = Provider(monkeypatch, lambda n, _: replies[n - 1])
    events = [e async for e in stream(PersonalFinanceAgent(), workspace)]
    assert len(provider.sent) == len(replies)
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
        "missing_name",
        "empty_function",
        "reordered",
        "other_type",
    ],
)
async def test_incomplete_pair_never_transfers_valid_member(ledger_workspace, monkeypatch, failure):
    message = calls(prepare_call(ledger_workspace, ONE), prepare_call(ledger_workspace, TWO))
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
        second["function"]["arguments"] = '{"untrusted":"invalid"}'
    replies = [{"content": "Nothing written."}] if failure in {"rejected", "invalid"} else []
    events, actions = await review(ledger_workspace, monkeypatch, message, *replies)
    assert not actions
    assert events[-1]["type"] == ("history_snapshot" if replies else "fatal")


async def test_mixed_requests_require_one_fresh_complete_candidate(ledger_workspace, monkeypatch):
    spy = Mock(wraps=service.evaluate)
    monkeypatch.setattr(service, "evaluate", spy)
    mixed = calls(
        prepare_call(ledger_workspace, ONE),
        ("ledger_accounts", {"query": "Cash"}),
        prepare_call(ledger_workspace, TWO),
    )
    complete = calls(prepare_call(ledger_workspace, ONE, TWO))
    events, actions = await review(ledger_workspace, monkeypatch, mixed, complete)
    assert events[-1]["type"] == "history_snapshot"
    (joint,) = actions
    assert spy.call_count == 1
    assert joint["validation"]["operation_count"] == 2
    one, two = joint["execution_spec"]["mutation_plan"]["operations"]
    assert ONE == one["text"] and TWO == two["text"]


@pytest.mark.parametrize(
    "entries",
    [
        [ONE, ONE],
        [
            '2026-01-02 * "coffee"\n  Expenses:Food:Dining 1 CNY\n  Assets:Cash',
            "2026-01-03 balance Assets:Cash 10000 CNY",
        ],
    ],
)
async def test_individually_valid_members_can_fail_together(ledger_workspace, monkeypatch, entries):
    revision(ledger_workspace)
    session = LedgerSession.from_checkout(str(ledger_workspace), None, None, False)
    for entry in entries:
        assert (
            session.invoke(*prepare_call(ledger_workspace, entry)).validation["status"]
            == "validated"
        )
    events, actions = await review(
        ledger_workspace,
        monkeypatch,
        calls(prepare_call(ledger_workspace, *entries)),
        {"content": "Conflict."},
    )
    assert not actions
    assert events[-1]["type"] == "history_snapshot"


async def test_multiple_historical_edits_share_one_review(ledger_workspace, monkeypatch):
    head = revision(ledger_workspace)
    ledger = LedgerSession.from_checkout(str(ledger_workspace), None, None, False)
    rows = ledger.invoke("ledger_directives", {"kind": "transaction"})["rows"]
    edits = []
    for row in rows:
        item = ledger.invoke("ledger_get_directive", {"ref": row["ref"]})["entry"]
        edits.append(
            {
                "op": "delete",
                "ref": row["ref"],
                "revision": item["revision"],
                "reason": "Rebuilding the fixture",
            }
        )
    _, actions = await review(
        ledger_workspace,
        monkeypatch,
        calls(
            (
                "prepare_change_set",
                {"operations": edits, "expected_head_sha": head},
            )
        ),
    )
    (action,) = actions
    assert action["policy"]["requires_elevated_review"]
    assert action["validation"]["historical_edit_count"] == len(edits) == 2


@pytest.mark.parametrize("mismatch", ["foreign", "retried", "duplicated", "wrong_tool"])
def test_deferred_ids_must_match_current_gateway_group(ledger_workspace, mismatch):
    turn = context(ledger_workspace).deps
    policy = TurnPolicy(Mock(), "scripted")
    policy.prepares = {"a": "prepare_change_set"}
    if mismatch != "foreign":
        turn.actions["a"] = {"host": "synthetic"}
    name = "ledger_query" if mismatch == "wrong_tool" else "prepare_change_set"
    call = ToolCallPart(name, {}, tool_call_id="old" if mismatch == "retried" else "a")
    deferred = DeferredToolRequests(approvals=[call] * (2 if mismatch == "duplicated" else 1))
    with pytest.raises(ValueError, match="Incomplete"):
        policy.verified_group(turn, deferred)


async def test_cancelled_group_emits_no_partial_review(ledger_workspace, monkeypatch):
    before = files(ledger_workspace)
    first, release = Event(), Event()
    original = service.evaluate

    def delayed(*args):
        first.set()
        assert release.wait(timeout=4)
        return original(*args)

    monkeypatch.setattr(service, "evaluate", delayed)
    Provider(monkeypatch, lambda *_: calls(prepare_call(ledger_workspace, ONE, TWO)))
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
    spy = Mock(wraps=service.evaluate)
    monkeypatch.setattr(service, "evaluate", spy)
    before = files(ledger_workspace)

    def reply(n, body):
        if n > 1:
            last = body["messages"][-1]["content"]
            assert "private-marker" not in last
            if n == 3:
                assert "unchanged_rejected_input" in last
        header = '"Corrected"' if recover and n == 3 else "private-marker"
        text = f"2026-06-01 * {header}\n  Expenses:Food:Dining  2 CNY\n  Assets:Cash  -2 CNY"
        return calls(prepare_call(ledger_workspace, *([ONE] if grouped else []), text))

    provider = Provider(monkeypatch, reply)
    events = [e async for e in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) == 3
    assert files(ledger_workspace) == before
    assert spy.call_count == (2 if recover else 1)
    assert events[-1]["type"] == ("history_snapshot" if recover else "fatal")
    assert sum(e.get("type") == "approval_required" for e in events) == int(recover)
