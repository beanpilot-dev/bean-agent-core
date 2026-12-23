"""Native proposals tools using the current request’s service ports."""

from collections.abc import Callable
from typing import Any

from pydantic_ai import ModelRetry, RunContext, Tool

from agent_core.services.mutations.handlers.transaction_commit import has_expense_reclassification
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.types import ServiceResult

from .approvals import prepared
from .turn import Turn


async def _prepare(
    ctx: RunContext[Turn], operation: Callable[..., ServiceResult], *args: Any
) -> dict[str, Any]:
    """Run the bound gateway operation against this turn's workspace and configuration."""
    turn = ctx.deps
    result = await run_blocking(operation, turn.workspace, *args, turn.ledger_config)
    return prepared(ctx, result)


async def ledger_prepare_transaction_update(
    ctx: RunContext[Turn],
    transaction_ref: str,
    revision_fingerprint: str,
    new_transaction_text: str,
    commit_message: str,
) -> dict[str, Any]:
    """Validate and prepare replacement of one authoritative transaction.

    Args:
        transaction_ref: Unchanged opaque reference returned by
            ledger_find_transactions and ledger_get_transaction.
        revision_fingerprint: Exact fingerprint returned by
            ledger_get_transaction for this directive revision.
        new_transaction_text: Complete replacement Beancount transaction.
        commit_message: Git commit message used if later approved.
    """
    turn = ctx.deps
    turn.require_tool("ledger_prepare_transaction_update")
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_transaction_update,
        transaction_ref,
        revision_fingerprint,
        new_transaction_text,
        commit_message,
        turn.whitelist,
    )


async def ledger_prepare_transaction_delete(
    ctx: RunContext[Turn], transaction_ref: str, revision_fingerprint: str, commit_message: str
) -> dict[str, Any]:
    """Prepare high-risk deletion of one exact sidecar transaction.

    Use only the unchanged reference and revision fingerprint returned by the
    authoritative transaction read tools; never use fuzzy search or replacement.
    """
    turn = ctx.deps
    turn.require_tool("ledger_prepare_transaction_delete")
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_transaction_delete,
        transaction_ref,
        revision_fingerprint,
        commit_message,
    )


async def ledger_prepare_price(
    ctx: RunContext[Turn],
    price_date: str,
    base_commodity: str,
    price: str,
    quote_commodity: str,
    source: str,
    effective_at: str,
    commit_message: str,
) -> dict[str, Any]:
    """Prepare one reviewed native price directive; never fetch a quote."""
    turn = ctx.deps
    turn.require_tool("ledger_prepare_price")
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_price,
        price_date,
        base_commodity,
        price,
        quote_commodity,
        source,
        effective_at,
        commit_message,
    )


async def _check_adjustment(ctx: RunContext[Turn], drafts: list[str], quote: str) -> None:
    # This checks evidence provenance only. No quote can authorize execution.
    turn = ctx.deps
    step = turn.adjustment_review_step
    if step is not None and ctx.run_step > step and quote.strip() and quote.strip() in turn.query:
        return
    if await run_blocking(has_expense_reclassification, drafts):
        turn.adjustment_review_step = ctx.run_step
        raise ModelRetry(
            "This moves expenses between categories. Stop and ask what the user wants "
            "done. Only retry if you can quote their current explicit instruction "
            "to create or preview an adjustment in adjustment_request. Confirming a fact "
            "or declining an edit is not such an instruction."
        )


async def ledger_import_transactions(
    ctx: RunContext[Turn],
    transactions_text: str = "",
    commit_message: str = "",
    adjustment_request: str = "",
) -> dict[str, Any]:
    """Preview one or more new transactions without saving them.

    Use for a concrete preview once all facts are known, including details
    supplied on earlier turns. Skip educational examples and requests for text only.

    For a historical adjustment, require an explicit request for that new
    entry. Never call this tool in response to confirmation of an existing
    entry or a restriction on editing its file. Ask what action is wanted.

    Args:
        adjustment_request: Omit unless the tool explicitly asks for a user quote.
        transactions_text: Raw Beancount transaction blocks separated by blank lines.
        commit_message: Git commit message used if later approved.
    """
    turn = ctx.deps
    turn.require_tool("ledger_import_transactions")
    await _check_adjustment(ctx, [transactions_text], adjustment_request)
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_bulk,
        transactions_text,
        commit_message,
        None,
        turn.whitelist,
    )


async def ledger_open_account(
    ctx: RunContext[Turn],
    account_name: str,
    currency: str = "",
    open_date: str = "",
    display_name: str = "",
) -> dict[str, Any]:
    """Validate and prepare opening a Beancount account for approval.

    Args:
        account_name: Full path beginning with a Beancount root account type.
        currency: Optional commodity constraint; empty means none.
        open_date: ISO account opening date.
        display_name: Optional human-readable metadata label.
    """
    turn = ctx.deps
    turn.require_tool("ledger_open_account")
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_open,
        account_name,
        currency or None,
        open_date,
        display_name or None,
    )


async def ledger_prepare_account_close(
    ctx: RunContext[Turn], account_name: str, close_date: str, commit_message: str = ""
) -> dict[str, Any]:
    """Prepare one exact open-account close after lifecycle and balance checks."""
    turn = ctx.deps
    turn.require_tool("ledger_prepare_account_close")
    return await _prepare(
        ctx, turn.ports.mutations.prepare_account_close, account_name, close_date, commit_message
    )


async def ledger_prepare_change_set(
    ctx: RunContext[Turn],
    operations: list[dict[str, Any]],
    commit_message: str,
    adjustment_request: str = "",
) -> dict[str, Any]:
    """Validate and prepare ordered, dependent mutations as one change set.

    Never use a change set to bypass missing consent for an adjustment.

    Supported operations:
      {"type": "open_account", "account_name": "...", "currency": "CNY",
       "open_date": "2026-01-01", "display_name": "..."}
      {"type": "commit_transaction", "transaction_text": "..."}

    Args:
        adjustment_request: Omit unless the tool explicitly asks for a user quote.
        operations: Ordered open_account and commit_transaction operation objects.
        commit_message: One Git commit message for the whole change set.
    """
    turn = ctx.deps
    turn.require_tool("ledger_prepare_change_set")
    # Operation dictionaries become part of a sealed plan. Evidence stays local.
    if any(
        "adjustment_request" in item or any(isinstance(v, (dict, list)) for v in item.values())
        for item in operations
    ):
        raise ModelRetry("Use flat operations. Supply any requested quote at tool level only.")
    drafts = [str(item.get("transaction_text") or "") for item in operations]
    await _check_adjustment(ctx, drafts, adjustment_request)
    return await _prepare(
        ctx, turn.ports.mutations.prepare_change_set, operations, commit_message, turn.whitelist
    )


async def ledger_prepare_balance_reconciliation(
    ctx: RunContext[Turn],
    observed_date: str,
    account: str,
    amount: str,
    currency: str,
    adjustment_account: str,
    cutoff: str = "end_of_day",
    commit_message: str = "",
) -> dict[str, Any]:
    """Validate and prepare an explicit balance adjustment and assertion.

    adjustment_account must already exist and is never inferred.
    """
    turn = ctx.deps
    turn.require_tool("ledger_prepare_balance_reconciliation")
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_balance_reconciliation,
        observed_date,
        account,
        amount,
        currency,
        adjustment_account,
        cutoff,
        commit_message,
    )


async def ledger_prepare_balance_update(
    ctx: RunContext[Turn],
    assertion_date: str,
    account: str,
    currency: str,
    adjustment_account: str,
    commit_message: str = "",
) -> dict[str, Any]:
    """Validate and prepare an adjustment for a failed balance checkpoint.

    The original transaction and assertion remain unchanged.
    """
    turn = ctx.deps
    turn.require_tool("ledger_prepare_balance_update")
    return await _prepare(
        ctx,
        turn.ports.mutations.prepare_balance_update,
        assertion_date,
        account,
        currency,
        adjustment_account,
        commit_message,
    )


TRANSACTION_TOOLS: list[Tool[Turn]] = [
    Tool(ledger_prepare_transaction_update),
    Tool(ledger_prepare_transaction_delete),
    Tool(ledger_prepare_price),
    Tool(ledger_import_transactions),
    Tool(ledger_open_account),
    Tool(ledger_prepare_account_close),
    Tool(ledger_prepare_change_set),
    Tool(ledger_prepare_balance_reconciliation),
    Tool(ledger_prepare_balance_update),
]
