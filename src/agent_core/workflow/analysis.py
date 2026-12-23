"""Native analysis tools using the current request’s service ports."""

import re
from dataclasses import asdict
from typing import Any

from pydantic_ai import ModelRetry, RunContext, Tool

from agent_core.services.operations.blocking import run_blocking
from agent_core.services.types import (
    DependencyUnavailable,
    InvariantViolation,
    ToolRepairableError,
    ValidationFailed,
)

from .approvals import repair_guidance
from .read_results import balance_result, bql_result, transaction_detail, transaction_page
from .turn import Turn


async def ledger_find_accounts(
    ctx: RunContext[Turn], query: str, account_type: str = "", status: str = "open", limit: int = 20
) -> dict[str, Any]:
    """Resolve a human account hint to exact ledger names and lifecycle facts.

    Includes open accounts without postings. Use declared currencies and
    lifecycle here. For counts use ledger_find_transactions(count_by_hint=...)
    directly.

    Args:
        query: Non-empty account name, component, or display-name hint.
        account_type: Native root filter: Assets, Liabilities, Equity, Income, or Expenses.
        status: Lifecycle filter: open, closed, or all.
        limit: Maximum candidates; hard-capped at 100.
    """
    turn = ctx.deps
    turn.require_tool("ledger_find_accounts")
    result = await run_blocking(
        turn.ports.queries.find_accounts,
        turn.workspace,
        query,
        account_type,
        status,
        min(limit, 100),
        turn.whitelist,
        turn.ledger_config,
    )
    return asdict(result)


async def ledger_account_balance(
    ctx: RunContext[Turn], account: str, as_of_date: str = ""
) -> dict[str, Any]:
    """Query one account's balance, optionally as of an ISO date.

    Args:
        account: Exact account name.
        as_of_date: ISO date; empty means latest.
    """
    turn = ctx.deps
    turn.require_tool("ledger_account_balance")
    result = await run_blocking(
        turn.ports.queries.get_balance,
        turn.workspace,
        account,
        as_of_date or None,
        turn.ledger_config,
    )
    return balance_result(result)


async def ledger_calculate_balance_adjustment(
    ctx: RunContext[Turn],
    observed_date: str,
    account: str,
    amount: str,
    currency: str,
    cutoff: str = "end_of_day",
) -> dict[str, Any]:
    """Calculate ledger balance and signed unexplained difference without writing.

    end_of_day includes postings through observed_date and dates a future
    assertion the following day; start_of_day includes only earlier postings.
    """
    turn = ctx.deps
    turn.require_tool("ledger_calculate_balance_adjustment")
    result = await run_blocking(
        turn.ports.mutations.calculate_balance_adjustment,
        turn.workspace,
        observed_date,
        account,
        amount,
        currency,
        cutoff,
        turn.ledger_config,
    )
    if isinstance(
        result, (ToolRepairableError, ValidationFailed, InvariantViolation, DependencyUnavailable)
    ):
        return repair_guidance(result)
    return asdict(result)


def open_account_match(turn: Turn, hint: str) -> tuple[str, str | None]:
    """Resolve only a unique, complete, in-scope match for an exact count."""
    matches = turn.ports.queries.find_accounts(
        turn.workspace, hint, ledger_config=turn.ledger_config
    )
    if matches.status != "SUCCESS":
        raise ModelRetry("Invalid account hint")
    if matches.truncated:
        return "truncated", None
    if matches.total == 0:
        return "missing", None
    if matches.total != 1 or len(matches.candidates) != 1:
        return "ambiguous", None
    candidate = matches.candidates[0]
    if candidate.get("status", "open") != "open" or not candidate.get(
        "within_conversation_scope", True
    ):
        return "missing", None
    return "SUCCESS", candidate["account_name"]


def count_transactions(turn: Turn, account: str) -> int:
    rows = turn.ports.queries.find_transactions(
        turn.workspace, "^" + re.escape(account) + "$", limit=1, ledger_config=turn.ledger_config
    )
    if rows.status != "SUCCESS":
        raise ModelRetry("Transaction lookup failed")
    return rows.total


async def count_open_account(turn: Turn, hint: str) -> dict[str, Any]:
    status, account = await run_blocking(open_account_match, turn, hint)
    if account is None:
        return {"status": status}
    total = await run_blocking(count_transactions, turn, account)
    return {"status": status, "total": total}


async def ledger_find_transactions(
    ctx: RunContext[Turn],
    account: str = "",
    date_from: str = "",
    date_to: str = "",
    narration_contains: str = "",
    limit: int = 20,
    count_by_hint: str = "",
) -> dict[str, Any]:
    """Search newest first for edit references or count by account hint.

    Args:
        account: Account regex; empty matches all accounts.
        date_from: Inclusive ISO start date.
        date_to: Inclusive ISO end date.
        narration_contains: Narration substring.
        limit: Maximum results; capped at 100.
        count_by_hint: Use alone for a count. Resolves the original hint first
            to one open account and counts all exact matches. No prior lookup.
    """
    turn = ctx.deps
    turn.require_tool("ledger_find_transactions")
    if count_by_hint:
        turn.require_tool("ledger_find_accounts")
        if turn.whitelist:
            raise ModelRetry(
                "count_by_hint is unavailable in scoped conversations. Resolve the account "
                "first and use only a unique in-scope account, or ask for clarification."
            )
        if account or date_from or date_to or narration_contains or limit != 20:
            raise ModelRetry("Use count_by_hint alone or omit it for a filtered search.")
        return await count_open_account(turn, count_by_hint)
    result = await run_blocking(
        turn.ports.queries.find_transactions,
        turn.workspace,
        account or None,
        date_from or None,
        date_to or None,
        narration_contains or None,
        min(limit, 100),
        turn.ledger_config,
    )
    return transaction_page(result)


async def ledger_get_transaction(ctx: RunContext[Turn], transaction_ref: str) -> dict[str, Any]:
    """Return one exact transaction directive and its source facts.

    Args:
        transaction_ref: Opaque reference returned by ledger_find_transactions.
            Do not construct or alter references.
    """
    turn = ctx.deps
    turn.require_tool("ledger_get_transaction")
    result = await run_blocking(
        turn.ports.queries.get_transaction, turn.workspace, transaction_ref, turn.ledger_config
    )
    return transaction_detail(result)


async def ledger_query(ctx: RunContext[Turn], bql: str) -> dict[str, Any]:
    """Run a read-only BQL query. Postings cannot identify unused open accounts.

    BQL reference:
        columns: date, flag, payee, narration, account, position, balance
        filters: WHERE account ~ "regex", date >= YYYY-MM-DD, date < YYYY-MM-DD
        aggregates: sum(position), count(*), first(date), last(date)
        clauses: GROUP BY, ORDER BY, LIMIT

    Args:
        bql: Complete BQL SELECT statement.
    """
    turn = ctx.deps
    turn.require_tool("ledger_query")
    result = await run_blocking(
        turn.ports.queries.query_bql, turn.workspace, bql, turn.ledger_config
    )
    return bql_result(result)


async def market_fetch_price(ctx: RunContext[Turn], instrument: str) -> dict[str, Any]:
    """Fetch an external market quote without reading or changing the ledger.

    Args:
        instrument: FX pair such as EUR/CNY, or an equity ticker such as AAPL.
    """
    turn = ctx.deps
    turn.require_tool("market_fetch_price")
    result = await run_blocking(turn.ports.prices.fetch_market_price, instrument)
    return asdict(result)


ANALYTICS_TOOLS: list[Tool[Turn]] = [
    Tool(ledger_find_accounts, metadata={"ledger_read": True}),
    Tool(ledger_account_balance, metadata={"ledger_read": True}),
    Tool(ledger_calculate_balance_adjustment, metadata={"ledger_read": True}),
    Tool(ledger_find_transactions, metadata={"ledger_read": True}),
    Tool(ledger_get_transaction, metadata={"ledger_read": True}),
    Tool(ledger_query, metadata={"ledger_read": True}),
    Tool(market_fetch_price),
]
