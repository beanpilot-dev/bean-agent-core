"""The agent can read, simulate and prepare one complete, uncommitted candidate."""

from pathlib import Path

import pytest
from pydantic_ai import ApprovalRequired

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.ledger_tools import catalog
from agent_core.tests.runtime_fixtures import prepare_call
from agent_core.tests.test_approval_artifacts import context
from agent_core.workflow.tools import MODEL_TOOLS, invoke

TXN = '2026-06-15 * "Dinner"\n  Expenses:Food:Dining  100 CNY\n  Assets:Cash  -100 CNY'
TRANSFER = '2026-06-16 * "Transfer"\n  Assets:Bank:Savings  100 CNY\n  Assets:Cash  -100 CNY'


def test_default_agent_uses_one_manifest_without_execution_tools():
    agent = PersonalFinanceAgent()
    assert agent.model_tools == MODEL_TOOLS
    names = {t.name for t in MODEL_TOOLS}
    assert names == {
        *catalog.LEDGER_TOOLS,
        "market_fetch_price",
        "attachment_read",
        "attachment_search",
    }
    assert not any("apply" in n or "commit" in n or "confirm" in n for n in names)
    prompt = (Path(__file__).parents[1] / "ledger/prompt.md").read_text()
    assert all(n in prompt for n in names if n != "market_fetch_price")
    assert "prepare_change_set exactly once and alone" in prompt
    assert "Never alter assertions" in prompt


@pytest.mark.parametrize(
    "directives",
    [
        [TXN],
        ["2026-06-15 open Assets:Bank:Savings CNY"],
        ["2026-06-15 open Assets:Bank:Savings CNY", TRANSFER],
        [TXN, "2026-06-16 balance Assets:Cash 9815 CNY"],
    ],
)
async def test_only_prepare_can_pause_and_neither_call_publishes(ledger_workspace, directives):
    ctx = context(ledger_workspace)
    name, args = prepare_call(ledger_workspace, *directives)
    before = {p: p.read_bytes() for p in ledger_workspace.rglob("*.beancount")}
    trial = await invoke(ctx, "ledger_simulate", args)
    assert not ctx.deps.actions and "execution_spec" not in trial
    assert trial["validation"]["status"] == "validated"
    with pytest.raises(ApprovalRequired):
        await invoke(ctx, name, args)
    action = ctx.deps.actions["host"]
    assert action["action_type"] == "change_set"
    assert action["policy"]["requires_approval"] is True
    assert action["status"] == "PENDING_ACTION"
    assert action["display"]["impact"] == trial["impact"]
    assert action["execution_spec"]["base_head_sha"] == trial["head_sha"]
    assert action["validation"] == trial["validation"]
    assert [i["diff"] for i in action["display"]["items"]] == directives
    assert all(p.read_bytes() == text for p, text in before.items())


@pytest.mark.parametrize(
    "invalid", [TXN.replace("100 CNY", "99 CNY", 1), TRANSFER, TXN + '\nplugin "forbidden"']
)
async def test_one_error_blocks_the_entire_set(ledger_workspace, invalid):
    ctx = context(ledger_workspace)
    result = await invoke(ctx, *prepare_call(ledger_workspace, TXN, invalid))
    assert result["status"] == "repairable_error"
    assert result["error"] in {"VALIDATION_FAILED", "INVALID_DIRECTIVE"}
    assert "execution_spec" not in result and "Dinner" not in str(result)
    assert not ctx.deps.actions
