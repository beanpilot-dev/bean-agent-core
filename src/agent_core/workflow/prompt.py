"""Model instructions and bounded preflight facts."""

import json
from pathlib import Path
from typing import Any

from beancount.core.account_types import DEFAULT_ACCOUNT_TYPES

from ..services.types import PreflightResult
from .language import response_language_instruction

SYSTEM_PROMPT = (Path(__file__).parents[1] / "ledger" / "prompt.md").read_text()


def _format_ledger_context(report: PreflightResult | None) -> str:
    """Project bounded facts only. Keep raw errors and the full catalog in the host."""
    if report is None:
        return ""
    facts = {
        "ledger_meta": report.ledger_meta,
        "balance_snapshot": report.balance_snapshot,
        "flow_summary": report.flow_summary,
        "recent_activity": report.recent_activity,
    }
    if not any(facts.values()) and not report.prompt_accounts and not report.validation_unchecked:
        return ""
    context: dict[str, Any] = {
        "status": "UNCHECKED" if report.validation_unchecked else report.status
    }
    context.update({key: value for key, value in facts.items() if value is not None})
    if report.ledger_meta is not None:
        context["ledger_meta"] = {
            key: value for key, value in report.ledger_meta.items() if key != "bean_check_passed"
        }
    context["accounts_scope"] = report.accounts_scope
    context["accounts_complete"] = report.accounts_complete
    if report.prompt_accounts_omitted:
        context["prompt_accounts_omitted"] = report.prompt_accounts_omitted
    if report.accounts_truncated:
        context["accounts_truncated"] = True
    if report.accounts_omitted:
        context["accounts_omitted"] = report.accounts_omitted
    roots = (report.ledger_meta or {}).get("account_types", DEFAULT_ACCOUNT_TYPES._asdict())
    accounts = {
        root: report.prompt_accounts[root]
        for root in (roots["income"], roots["expenses"])
        if root in report.prompt_accounts
    }
    if accounts or report.accounts_complete:
        context["accounts"] = accounts
    payload = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
    return f"\nLEDGER CONTEXT:\n{payload}\n"


def build_prompt(
    conversation_context: str,
    ledger_context: PreflightResult | None,
    preferred_language: str,
) -> str:
    return (
        SYSTEM_PROMPT
        + _format_ledger_context(ledger_context)
        + (f"\nCONVERSATION CONTEXT:\n{conversation_context}\n" if conversation_context else "")
        + "\nRESPONSE LANGUAGE:\n"
        + response_language_instruction(preferred_language)
    )


def conversation_context(meta: dict[str, Any], repair: bool) -> str:
    parts = []
    if meta.get("tag"):
        parts.append(
            f"Conversation tag: {meta['tag']} — append this tag to EVERY transaction you record."
        )
    if meta.get("account_whitelist"):
        parts.append(
            f"Account whitelist: {', '.join(meta['account_whitelist'])} — "
            "restrict account selection to these prefixes only."
        )
    if repair:
        parts.append(
            "The original ledger has failing balance assertions. Flag all derived facts as "
            "unreconciled. Inspect the assertions and affected postings. Only propose a "
            "correction supported by the owner. The entire result must validate."
        )
    return "\n".join(parts)
