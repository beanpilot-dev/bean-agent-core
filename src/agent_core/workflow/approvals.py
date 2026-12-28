"""Defer one validated ledger proposal to the current chat host."""

from typing import NoReturn

from pydantic_ai import ApprovalRequired, RunContext

from agent_core.services.ledger_tools.review import chat_preview

from .turn import Turn


def prepared(ctx: RunContext[Turn], proposal: object, head: str) -> NoReturn:
    """The model gets a control exception. The host keeps the sole executable artifact."""
    call = ctx.tool_call_id
    if not call or ctx.deps.actions or ctx.deps.guide_call or ctx.tool_call_approved:
        raise ValueError("Missing or duplicate approval call")
    ctx.deps.actions[call] = chat_preview(proposal, head, ctx.deps.ledger_config)
    raise ApprovalRequired()
