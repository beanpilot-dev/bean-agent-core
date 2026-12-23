"""Replay identical synthetic model decisions through either runtime without a network."""

import asyncio
import json
import logging
import re
import tempfile
import time
from pathlib import Path

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.tests.conftest import ledger_workspace
from agent_core.tests.test_runtime_contract import Provider, calls, check_snapshot, stream


def reply(scenario, n, body):
    if n == 1:
        if scenario == "preview":
            return calls(
                (
                    "ledger_open_account",
                    {
                        "account_name": "Assets:Added",
                        "open_date": "2026-01-01",
                    },
                )
            )
        if scenario in {"lookup", "parallel"}:
            hints = ["Dining"] if scenario == "lookup" else ["Dining", "Cash"]
            return calls(*[("ledger_find_accounts", {"query": hint}) for hint in hints])
    if scenario == "lookup":
        content = json.loads(body["messages"][-1]["content"])
        if n == 2:
            account = content["candidates"][0]["account_name"]
            return calls(("ledger_find_transactions", {"account": "^" + re.escape(account) + "$"}))
        assert content["total"] == 2
    return {"content": "done"}


async def measure():
    logging.disable(logging.CRITICAL)
    for index in range(21):
        scenarios = ["text", "lookup", "parallel", "preview"]
        for scenario in scenarios[:: -1 if index % 2 else 1]:
            with tempfile.TemporaryDirectory() as work, pytest.MonkeyPatch.context() as patch:
                workspace = ledger_workspace.__wrapped__(Path(work))
                provider = Provider(patch, lambda n, body: reply(scenario, n, body))
                agent = PersonalFinanceAgent()
                start = time.perf_counter_ns()
                events = [e async for e in stream(agent, workspace)]
                ms = (time.perf_counter_ns() - start) / 1e6
                actions = [
                    e["pending_action"] for e in events if e.get("type") == "approval_required"
                ]
                assert len(actions) == int(scenario == "preview")
                if actions:
                    assert PendingActionService.verify_pending_action(actions[0]) is None
                    check_snapshot(events, "" if len(provider.sent) == 1 else "done")
                else:
                    check_snapshot(events, "done")
                assert (
                    len(provider.sent)
                    in {
                        "text": (1,),
                        "lookup": (3,),
                        "parallel": (2,),
                        "preview": (1, 2),
                    }[scenario]
                )
                print(json.dumps(dict(i=index, scenario=scenario, ms=ms, calls=len(provider.sent))))


if __name__ == "__main__":
    asyncio.run(measure())
