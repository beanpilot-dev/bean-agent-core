"""Pause only after a trusted preparation has produced a verified host artifact."""

import re
from dataclasses import asdict
from typing import Any

from pydantic_ai import ApprovalRequired, RunContext

from agent_core.services.mutations.batches import check_independent_batch
from agent_core.services.types import (
    ApprovalRequired as PendingApproval,
)
from agent_core.services.types import (
    InvariantViolation,
    ServiceResult,
    ToolApprovalRequired,
    ToolRepairableError,
    ValidationFailed,
)

from .turn import Turn

# Only fixed remediation text crosses back to the model. Gateway diagnostics
# can contain raw draft text, repository paths or the entire account list.
_REPAIR_HINTS = {
    "syntax_error": (
        'Use YYYY-MM-DD * "Payee" "Narration" or YYYY-MM-DD * "Narration". '
        'Quote each string separately with ASCII double quotes. Put tags after the quotes. '
        'Use a new indented line per posting, exact account, signed number then currency.'
    ),
    "transaction_not_balanced": (
        "Check posting signs, units, costs and prices. Do not add a balancing account."
    ),
    "balance_assertion_failed": "Check date and cutoff. Do not alter an existing assertion.",
    "ACCOUNT_WHITELIST": "Use ledger_find_accounts for exact existing names. Never invent one.",
    "CONVERSATION_SCOPE": "Use accounts within the allowed prefixes only.",
    "MISSING_INPUT": "Provide the complete inline transactions_text.",
}


def repair_guidance(result: ServiceResult) -> dict[str, Any]:
    """Return a short corrective code without echoing ledger or exception details."""
    if isinstance(result, ToolRepairableError):
        kind, code = result.error_type, result.message
    elif isinstance(result, (InvariantViolation, ValidationFailed)):
        kind = result.status
        code = result.invariant if isinstance(result, InvariantViolation) else result.error
    else:
        # Infrastructure failures and unexpected successful writes are terminal.
        raise ValueError("Unexpected preparation result")
    if kind not in {"VALIDATION_FAILED", "INVARIANT_VIOLATION"}:
        raise ValueError("Unknown preparation failure")
    if not re.fullmatch(r"[A-Za-z0-9_]{1,80}", code):
        code = kind
    return {
        "status": "repairable_error",
        "error_type": kind,
        "error": code,
        "remediation": _REPAIR_HINTS.get(
            code, "Correct the input and retry, or ask for clarification."
        ),
    }


def prepared(ctx: RunContext[Turn], result: ServiceResult) -> dict[str, Any]:
    """Only the direct return value of the current gateway call can enter this map."""
    if isinstance(result, PendingApproval):
        action = asdict(result)
    elif isinstance(result, ToolApprovalRequired):
        action = result.pending_action
    else:
        return repair_guidance(result)

    call = ctx.tool_call_id
    if not call or call in ctx.deps.actions or ctx.tool_call_approved:
        raise ValueError("Missing or duplicate approval call")
    if (
        action.get("status") != "PENDING_ACTION"
        or action.get("action_type") != result.action_type
        or not action.get("pending_action_id")
        or action.get("validation", {}).get("status") != "validated"
        or action.get("policy", {}).get("requires_approval") is not True
        or check_independent_batch([action], ctx.deps.ledger_config)
    ):
        raise ValueError("Invalid prepared approval")
    ctx.deps.actions[call] = action
    raise ApprovalRequired()
