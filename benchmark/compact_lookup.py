"""Experimental lookup controls used only by synthetic benchmark runs."""

import secrets

from pydantic_ai import ModelRetry, RunContext, Tool

from agent_core.services.operations.blocking import run_blocking
from agent_core.workflow.turn import Turn


def open_account_match(turn: Turn, hint: str) -> tuple[str, str | None]:
    assert turn.ledger
    match = turn.ledger.invoke("ledger_accounts", {"query": hint})
    assert isinstance(match, dict)
    if match["truncated"]:
        return "truncated", None
    if match["total"] != 1:
        return "ambiguous" if match["total"] else "missing", None
    return "ok", match["rows"][0]["account_name"]


def count_transactions(turn: Turn, account: str) -> int:
    assert turn.ledger
    result = turn.ledger.invoke("ledger_directives", {
        "account": account, "kind": "transaction", "limit": 1,
    })
    assert isinstance(result, dict)
    return result["total"]


def references(turn: Turn) -> dict[str, str]:
    """Store comparison references only on a participating request."""
    return vars(turn).setdefault("_comparison_refs", {})


async def resolve(ctx: RunContext[Turn], hint: str) -> str:
    """First step for a count. Look up the original user hint directly.

    Return a request-local open account ref, or missing/ambiguous/truncated.
    No prior ledger_accounts lookup is needed.
    """
    ctx.deps.require_tool("resolve")
    turn = ctx.deps
    if turn.whitelist:
        raise ValueError("Compact lookup unavailable")
    status, account = await run_blocking(open_account_match, turn, hint)
    if account is None:
        return status
    ref = secrets.token_hex(8)
    references(turn)[ref] = account
    return ref


async def count_rows(ctx: RunContext[Turn], ref: str) -> int:
    """Count all transactions matching the account ref returned by resolve."""
    ctx.deps.require_tool("count_rows")
    turn = ctx.deps
    if turn.whitelist or ref not in references(turn):
        raise ModelRetry("Unknown account reference")
    return await run_blocking(count_transactions, turn, references(turn)[ref])


async def count_hint(ctx: RunContext[Turn], hint: str) -> int | str:
    """Look up the original hint first, then count all matching transactions.

    Use this alone for a transaction count by account hint. It performs both
    reads in order. Return missing/ambiguous/truncated if the match is not unique.
    """
    turn = ctx.deps
    turn.require_tool("count_hint")
    if turn.whitelist:
        raise ValueError("Compact lookup unavailable")
    status, account = await run_blocking(open_account_match, turn, hint)
    if account is None:
        return status
    return await run_blocking(count_transactions, turn, account)


COMPACT_TOOLS: list[Tool[Turn]] = [Tool(resolve), Tool(count_rows)]
COMPOSED_TOOLS: list[Tool[Turn]] = [Tool(count_hint)]
