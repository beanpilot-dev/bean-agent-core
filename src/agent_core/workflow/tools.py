"""One adapter for every tool in the ledger catalog, plus current-turn resources."""

from dataclasses import asdict
from typing import Any

from pydantic_ai import RunContext, Tool

from agent_core.services.ledger_tools import catalog
from agent_core.services.ledger_tools.candidate import Proposal
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.runtime_protocol import RuntimeProtocolError

from .approvals import prepared
from .attachments import ATTACHMENT_TOOLS
from .turn import Turn


async def invoke(ctx: RunContext[Turn], name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The same validated input, result and candidate evaluation as the private runtime."""
    turn = ctx.deps
    turn.require_tool(name)
    if name not in catalog.LEDGER_TOOLS:
        raise ValueError("Unknown ledger tool")
    try:
        if turn.ledger is None:
            turn.ledger = await run_blocking(
                turn.ports.open_ledger,
                turn.workspace,
                turn.ledger_config,
                turn.whitelist,
                bool(turn.guide_head),
            )
        session = turn.ledger
        if session is None:
            raise RuntimeProtocolError("LEDGER_UNAVAILABLE", "Cannot open the ledger snapshot")
        result = await run_blocking(session.invoke, name, arguments)
        if isinstance(result, Proposal):
            if name != "prepare_change_set":
                raise ValueError("Unexpected approval from a read")
            prepared(ctx, result, session.head_sha)
        return result
    except RuntimeProtocolError as exc:
        # The shared service exposes only fixed diagnostics and bounded field locations.
        return {
            "status": "repairable_error",
            "error": exc.code,
            "remediation": str(exc),
            **({"details": exc.details} if exc.details else {}),
        }


def _tool(name: str, definition: dict[str, Any]) -> Tool[Turn]:
    async def dispatch(ctx: RunContext[Turn], /, **arguments: Any) -> dict[str, Any]:
        return await invoke(ctx, name, arguments)

    read = name in catalog.READ_TOOLS
    tool = Tool.from_schema(
        dispatch,
        name,
        definition["description"],
        definition["inputSchema"],
        takes_ctx=True,
        sequential=not read,
    )
    tool.metadata = {"ledger_read": read}
    return tool


async def market_fetch_price(ctx: RunContext[Turn], instrument: str) -> dict[str, Any]:
    """Fetch an external market quote for a symbol or currency pair. No ledger access."""
    ctx.deps.require_tool("market_fetch_price")
    return asdict(await run_blocking(ctx.deps.ports.prices.fetch_market_price, instrument))


LEDGER_TOOLS = [
    _tool(name, schema)
    for name, schema in catalog.manifest().items()
    if name in catalog.LEDGER_TOOLS
]
MODEL_TOOLS = [*LEDGER_TOOLS, *ATTACHMENT_TOOLS, Tool(market_fetch_price)]
