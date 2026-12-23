from datetime import date
from pathlib import Path

import pytest
from pydantic_ai import ApprovalRequired

from agent_core.agent import PersonalFinanceAgent
from agent_core.tests.test_approval_artifacts import context
from agent_core.workflow.proposals import (
    ledger_open_account,
    ledger_prepare_balance_reconciliation,
    ledger_prepare_change_set,
)
from agent_core.workflow.tools import MODEL_TOOLS

TXN = '2026-06-15 * "Dinner"\n  Expenses:Food:Dining  100 CNY\n  Assets:Cash          -100 CNY'
DEPENDENT_TXN = (
    '2026-06-16 * "Savings transfer"\n'
    "  Assets:Bank:Savings   100 CNY\n"
    "  Assets:Cash          -100 CNY"
)
PROMPT = Path(__file__).parents[1] / "ledger" / "prompt.md"


def _tool_name(tool) -> str:
    return getattr(tool, "name", "")


def test_model_tool_manifest_excludes_execution_tools() -> None:
    model_names = {_tool_name(tool) for tool in MODEL_TOOLS}

    assert "ledger_commit_transaction" not in model_names
    assert "ledger_prepare_transaction_update" in model_names
    assert "ledger_update_transaction" not in model_names
    assert "ledger_import_transactions" in model_names
    assert "ledger_open_account" in model_names
    assert "ledger_prepare_change_set" in model_names
    assert "ledger_prepare_balance_reconciliation" in model_names
    assert "ledger_prepare_reconciliation" not in model_names
    assert "ledger_preflight" not in model_names
    assert "prepare_commit" not in model_names
    assert "prepare_open" not in model_names
    assert "confirm_commit" not in model_names
    assert "confirm_bulk" not in model_names


def test_default_agent_uses_single_loop_manifest() -> None:
    agent = PersonalFinanceAgent()

    assert agent.model_tools == MODEL_TOOLS
    assert not hasattr(agent, "graph")


def test_system_prompt_requires_complete_change_sets_before_approval() -> None:
    prompt = " ".join(PROMPT.read_text().split())

    assert "prepare all clear mutations in the same run" in prompt
    assert "Prefer one change set when operations are mechanically dependent" in prompt
    assert "cannot safely be prepared until an earlier action is approved" in prompt
    assert "continuation summary" in prompt


async def test_one_transaction_change_set_returns_approval_required_without_write(
    ledger_workspace: Path,
) -> None:
    target = ledger_workspace / "data" / "agent_inc" / f"{date.today():%Y-%m}.beancount"
    original = target.read_text()

    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired):
        await ledger_prepare_change_set(
            ctx,
            [{"type": "commit_transaction", "transaction_text": TXN}],
            "record dinner",
        )
    action = ctx.deps.actions["host"]
    assert action["action_type"] == "commit_transaction"
    assert action["policy"]["requires_approval"] is True
    assert action["status"] == "PENDING_ACTION"
    assert action["execution_spec"]["transaction_text"] == TXN
    assert target.read_text() == original


async def test_ledger_open_account_returns_approval_required_without_write(
    ledger_workspace: Path,
) -> None:
    target = ledger_workspace / "data" / "agent_inc" / "main.beancount"
    original = target.read_text()

    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired):
        await ledger_open_account(
            ctx,
            "Assets:Bank:Savings",
            "CNY",
            "2026-06-15",
            "Savings",
        )
    action = ctx.deps.actions["host"]
    assert action["action_type"] == "open_account"
    assert action["status"] == "PENDING_ACTION"
    assert action["execution_spec"]["account_name"] == "Assets:Bank:Savings"
    assert action["display"]["diff"].startswith("2026-06-15 open Assets:Bank:Savings")
    assert target.read_text() == original


async def test_ledger_prepare_change_set_returns_approval_required_without_write(
    ledger_workspace: Path,
) -> None:
    sidecar_main = ledger_workspace / "data" / "agent_inc" / "main.beancount"
    month_file = ledger_workspace / "data" / "agent_inc" / f"{date.today():%Y-%m}.beancount"
    original_main = sidecar_main.read_text()
    original_month = month_file.read_text()

    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired):
        await ledger_prepare_change_set(
            ctx,
            [
                {
                    "type": "open_account",
                    "account_name": "Assets:Bank:Savings",
                    "currency": "CNY",
                    "open_date": "2026-06-16",
                },
                {
                    "type": "commit_transaction",
                    "transaction_text": DEPENDENT_TXN,
                },
            ],
            "record savings transfer",
        )
    action = ctx.deps.actions["host"]
    assert action["action_type"] == "change_set"
    assert action["status"] == "PENDING_ACTION"
    assert action["execution_spec"]["commit_message"] == "record savings transfer"
    assert len(action["display"]["items"]) == 2
    assert sidecar_main.read_text() == original_main
    assert month_file.read_text() == original_month


async def test_ledger_prepare_balance_reconciliation_returns_approval_required_without_write(
    ledger_workspace: Path,
) -> None:
    target = ledger_workspace / "data" / "agent_inc" / f"{date.today():%Y-%m}.beancount"
    original = target.read_text()

    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired):
        await ledger_prepare_balance_reconciliation(
            ctx,
            "2026-05-31",
            "Assets:Bank:Checking",
            "5120",
            "CNY",
            "Equity:Opening-Balances",
        )
    action = ctx.deps.actions["host"]
    assert action["action_type"] == "balance_reconciliation"
    assert action["display"]["kind"] == "balance_reconciliation_preview"
    assert target.read_text() == original


async def test_one_transaction_change_set_returns_repairable_validation_failure(
    ledger_workspace: Path,
) -> None:
    target = ledger_workspace / "data" / "agent_inc" / f"{date.today():%Y-%m}.beancount"
    original = target.read_text()

    ctx = context(ledger_workspace)
    payload = await ledger_prepare_change_set(
        ctx,
        [
            {
                "type": "commit_transaction",
                "transaction_text": '2026-06-15 * "Bad"\n  Expenses:Food:Dining  100 CNY',
            }
        ],
        "bad",
    )
    assert not ctx.deps.actions
    assert payload["status"] == "repairable_error"
    assert payload["error_type"] == "VALIDATION_FAILED"
    assert payload["error"] == "transaction_not_balanced"
    assert payload["remediation"]
    assert target.read_text() == original
