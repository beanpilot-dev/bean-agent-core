"""A single model response and a whole conversation turn have different bounds."""

import logging

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import ModelFactory
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.tests.runtime_fixtures import prepare_call
from agent_core.tests.test_chat_metrics import reports
from agent_core.tests.test_runtime_contract import Provider, calls, stream


def reads(round_number, count):
    return calls(
        *[("ledger_accounts", {"query": f"fixture-{round_number}-{i}"}) for i in range(count)]
    )


@pytest.mark.parametrize("widths", [[4] * 7 + [1, 1, 2], [1] * 50], ids=["batch", "long"])
async def test_reads_can_finish_with_complete_preview(
    ledger_workspace, monkeypatch, caplog, widths
):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    before = {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")}
    entries = (
        '2026-06-15 * "Fixture one"\n  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY\n\n'
        '2026-06-16 * "Fixture two"\n  Expenses:Transport:Gas  20 CNY\n  Assets:Cash  -20 CNY\n'
    )

    def respond(n, _):
        if n <= len(widths):
            return reads(n, widths[n - 1])
        assert n == len(widths) + 1
        return calls(
            prepare_call(ledger_workspace, *entries.strip().split("\n\n"))
        )

    provider = Provider(monkeypatch, respond)
    events = [event async for event in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) == len(widths) + 1
    assert events[-1]["type"] == "history_snapshot"
    (action,) = [e["pending_action"] for e in events if e.get("type") == "approval_required"]
    assert PendingActionService.verify_pending_action(action) is None
    assert [i["diff"] for i in action["display"]["items"]] == entries.strip().split("\n\n")
    assert {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")} == before
    (work,) = reports(caplog)
    assert work["tool_results"] == sum(widths) + 1
    assert work["model_rounds"] == len(widths) + 1


@pytest.mark.parametrize("kind", ["requests", "fallback"])
async def test_demo_budget_stops_before_excess_batch(ledger_workspace, monkeypatch, caplog, kind):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")

    def respond(n, _):
        assert n <= 6
        if kind == "fallback" and n == 1:
            return {}
        return reads(n, 1)

    provider = Provider(monkeypatch, respond)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None, demo=True))
    events = [event async for event in stream(agent, ledger_workspace)]
    assert len(provider.sent) == 6
    assert events[-1]["code"] == "AGENT_USAGE_LIMIT"
    assert not any(e.get("type") in {"approval_required", "history_snapshot"} for e in events)
    (work,) = reports(caplog)
    assert work["outcome"] == "failed"
    assert work["tool_results"] == (5 if kind == "fallback" else 6)


@pytest.mark.parametrize("count", [1, 2])
async def test_demo_rejects_entire_over_budget_proposal(
    ledger_workspace, monkeypatch, caplog, count
):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    proposals = [
        prepare_call(ledger_workspace, f"2026-01-01 open Assets:{name}")
        for name in ("First", "Second")
    ]
    provider = Provider(
        monkeypatch, lambda n, _: reads(n, 31) if n == 1 else calls(*proposals[:count])
    )
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None, demo=True))
    events = [event async for event in stream(agent, ledger_workspace)]
    assert len(provider.sent) == 2
    actions = [e["pending_action"] for e in events if e.get("type") == "approval_required"]
    (work,) = reports(caplog)
    if count == 1:
        assert work["tool_results"] == 32
        assert events[-1]["type"] == "history_snapshot"
        assert len(actions) == 1
        assert PendingActionService.verify_pending_action(actions[0]) is None
    else:
        assert work["tool_results"] == 31
        assert events[-1]["code"] == "AGENT_USAGE_LIMIT"
        assert not actions
        assert not any(e.get("type") == "history_snapshot" for e in events)


@pytest.mark.parametrize("fallback", [True, False])
async def test_reject_oversized_single_response(ledger_workspace, monkeypatch, caplog, fallback):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    provider = Provider(monkeypatch, lambda n, _: {} if fallback and n == 1 else reads(n, 33))
    events = [event async for event in stream(PersonalFinanceAgent(), ledger_workspace)]
    assert len(provider.sent) == 1 + int(fallback)
    assert events[-1]["type"] == "fatal"
    (work,) = reports(caplog)
    assert work["tool_results"] == 0
