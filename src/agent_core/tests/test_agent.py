"""Model-independent prompt and tool manifest invariants."""

from pathlib import Path

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import normalize_conversation_title
from agent_core.services.types import PreflightResult
from agent_core.workflow.language import detect_preferred_language, response_language_instruction
from agent_core.workflow.prompt import SYSTEM_PROMPT, _format_ledger_context, build_prompt


def test_response_language_instruction_preserves_ledger_literals():
    instruction = response_language_instruction("zh-CN")

    assert "Simplified Chinese" in instruction
    assert "Beancount syntax" in instruction
    assert "account names" in instruction
    assert "machine-readable codes" in instruction


def test_pending_action_prompt_avoids_duplicate_preview_code_blocks():
    assert "do not reproduce proposal-card contents" in SYSTEM_PROMPT
    assert "do not repeat its directives, postings, accounts, amounts" in SYSTEM_PROMPT
    assert "do not use Markdown code fences to restate a pending mutation" in SYSTEM_PROMPT
    assert "include the exact Beancount" not in SYSTEM_PROMPT


def test_single_loop_prompt_uses_ledger_as_of_as_its_only_current_date():
    prompt = build_prompt(
        conversation_context="",
        ledger_context=PreflightResult(ledger_meta={"as_of": "2026-07-17"}),
        preferred_language="en",
    )

    assert '"as_of":"2026-07-17"' in prompt
    assert "TODAY:" not in prompt
    assert "RUNTIME POLICY:" not in prompt


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("How much cash can I spend from Assets:现金 and Assets:Bank:Checking?", "en"),
        ("帮我看看 Assets:Bank:Checking 还有多少钱可以花", "zh-CN"),
        (
            "请用 Expenses:Food:Dining 记录 2026-06-29 coffee 12.50 USD",
            "zh-CN",
        ),
        ("Assets:现金 USD 2026-06-29", "auto"),
    ],
)
def test_detect_preferred_language_uses_latest_user_prose_not_ledger_literals(
    prompt,
    expected,
):
    assert detect_preferred_language(prompt) == expected


def test_ledger_context_prompt_preserves_false_zero_and_empty_values():
    prompt = _format_ledger_context(
        PreflightResult(
            ledger_meta={"current_month_is_partial": False, "account_counts": {"Assets": 0}},
            prompt_accounts={"Income": [], "Expenses": []},
            accounts_complete=True,
            balance_snapshot={
                "scope": "nonzero_assets_liabilities_equity",
                "complete": True,
                "accounts": [],
            },
            flow_summary={"current_partial_month": {"income": [], "expenses": []}},
            recent_activity={"transactions": []},
            recent_ledger_text={"text": ""},
        )
    )

    assert '"current_month_is_partial":false' in prompt
    assert '"transactions":[]' in prompt
    assert '"accounts_complete":true' in prompt
    assert '"scope":"nonzero_assets_liabilities_equity"' in prompt
    assert '"accounts":{"Income":[],"Expenses":[]}' in prompt
    assert '"Assets":[]' not in prompt
    assert "recent_ledger_text" not in prompt
    assert '"accounts_omitted":0' not in prompt


def test_ledger_context_uses_only_the_bounded_catalog():
    prompt = _format_ledger_context(
        PreflightResult(
            ledger_meta={"as_of": "2026-07-18"},
            accounts=["private-flat"],
            accounts_by_type={"Income": ["private-grouped"]},
            prompt_accounts={
                "Assets": ["private-other"],
                "Expenses": ["Expenses:Food"],
                "Income": ["Income:Salary"],
            },
            recent="private-text",
            errors="private-error",
        )
    )
    assert "private" not in prompt
    assert "Expenses:Food" in prompt
    assert "Income:Salary" in prompt


def test_ledger_context_prompt_omits_unavailable_optional_context():
    assert _format_ledger_context(PreflightResult()) == ""
    assert _format_ledger_context(None) == ""


def test_single_loop_prompt_analysis_contract_has_no_global_cny_default():
    prompt_path = Path(__file__).parents[1] / "ledger" / "prompt.md"
    prompt = prompt_path.read_text()

    assert "There is no global default currency" in prompt
    assert "Always use primary currency CNY" not in prompt
    assert "spendable cash separate from net worth" in prompt
    assert "do not silently combine cash, credit capacity, investments" in prompt


def test_normalize_conversation_title_strips_markup_and_punctuation():
    title = normalize_conversation_title(' "**Trip budget planning!**" ')

    assert title == "Trip budget planning"


def test_normalize_conversation_title_rejects_table_like_output():
    assert normalize_conversation_title("| title |") == ""


def test_default_model_manifest_excludes_confirm_tools():
    agent = PersonalFinanceAgent()
    tool_names = [tool.name for tool in agent.model_tools]

    assert "ledger_preflight" not in tool_names
    assert "confirm_commit" not in tool_names
    assert "confirm_open" not in tool_names
    assert "confirm_update" not in tool_names
    assert "confirm_bulk" not in tool_names
    assert "ledger_commit_transaction" not in tool_names
    assert "ledger_prepare_transaction_update" in tool_names
    assert "ledger_update_transaction" not in tool_names
    assert "ledger_import_transactions" in tool_names
    assert "ledger_open_account" in tool_names
    assert "ledger_prepare_balance_reconciliation" in tool_names
    assert "ledger_prepare_reconciliation" not in tool_names
    assert "prepare_commit" not in tool_names


def test_system_prompt_documents_reference_based_attachments() -> None:
    assert "## Attachments" in SYSTEM_PROMPT
    assert "attachment_read" in SYSTEM_PROMPT
    assert "attachment_search" in SYSTEM_PROMPT
    assert "unread sections" in SYSTEM_PROMPT
