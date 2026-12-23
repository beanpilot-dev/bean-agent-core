"""Native attachments tools using the current request’s service ports."""

from typing import Any

from pydantic_ai import RunContext, Tool

from agent_core.services.operations.blocking import run_blocking

from .turn import Turn


async def attachment_read(
    ctx: RunContext[Turn], attachment_id: str, offset_line: int = 1, limit_lines: int = 100
) -> dict[str, Any]:
    """Read a bounded line range from a current-turn text attachment.

    Args:
        attachment_id: Opaque ID from the attachment manifest (e.g. att_0).
        offset_line: 1-based starting line number.
        limit_lines: Lines to read; capped at 200.
    """
    turn = ctx.deps
    turn.require_tool("attachment_read")
    return await run_blocking(
        turn.ports.attachments.read_lines,
        attachment_id,
        offset_line=offset_line,
        limit_lines=limit_lines,
    )


async def attachment_search(
    ctx: RunContext[Turn], attachment_id: str, query: str, max_matches: int = 20
) -> dict[str, Any]:
    """Search a current-turn text attachment for a literal substring.

    Args:
        attachment_id: Opaque ID from the attachment manifest (e.g. att_0).
        query: Case-insensitive literal text to find.
        max_matches: Maximum matches; capped at 50.
    """
    turn = ctx.deps
    turn.require_tool("attachment_search")
    return await run_blocking(
        turn.ports.attachments.search, attachment_id, query, max_matches=max_matches
    )


ATTACHMENT_TOOLS: list[Tool[Turn]] = [Tool(attachment_read), Tool(attachment_search)]
