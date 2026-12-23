"""Synthetic benchmark only. Never mount this capability on a live request.

Harness 1.0.0 collects up to 10 MiB of stdout before a public tool hook can inspect
it. The 16 KiB filter below therefore protects the next model call but cannot
enforce our pre-materialization limit. This is a stop condition for variant C.
"""

import asyncio
import time
from dataclasses import dataclass

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ToolReturn
from pydantic_ai_harness import CodeMode

from agent_core.workflow.turn import Turn
from benchmark.compact_lookup import COMPACT_TOOLS

READS = frozenset(t.name for t in COMPACT_TOOLS)
MAX_RETURN = 16 * 1024
REJECTED = "CODE_REJECTED"


def sandbox(
    turn: Turn,
    *,
    enabled: bool,
    demo: bool = False,
    repair: bool = False,
    attachments: bool = False,
    snippet_calls: int = 12,
) -> CodeMode | None:
    if (
        not enabled
        or demo
        or repair
        or attachments
        or turn.whitelist
        or not READS.issubset(turn.allowed_tools or ())
    ):
        return None
    return CodeMode(
        tools=sorted(READS),
        eager=False,
        speculate=None,
        dynamic_catalog=False,
        max_tool_calls=snippet_calls,
        max_retries=0,
        resource_limits={
            "max_duration_seconds": 10,
            "max_memory": 128 * 1024 * 1024,
            "max_recursion_depth": 100,
            "max_suspensions": 1000,
        },
    )


@dataclass
class ReadBudget(AbstractCapability[Turn]):
    """One instance per run. Reject over-limit work before host dispatch."""

    limit: int = 32
    timeout: float = 10
    remaining: float = 30
    remaining_bytes: int = MAX_RETURN
    attempts: int = 0
    active: int = 0
    peak: int = 0
    snippets: int = 0
    largest_materialized: int = 0
    stopped: bool = False

    async def wrap_tool_execute(self, ctx: RunContext[Turn], *, call, tool_def, args, handler):
        if self.stopped:
            return REJECTED
        if call.tool_name in READS:
            if self.attempts >= self.limit or self.active >= 4:
                self.stopped = True
                raise ValueError(REJECTED)
            self.attempts += 1
            self.active += 1
            self.peak = max(self.active, self.peak)
            try:
                return await handler(args)
            finally:
                self.active -= 1

        if call.tool_name != "run_code":
            # This isolated probe never runs an ordinary host function.
            raise ValueError(REJECTED)
        self.snippets += 1
        code = call.args_as_dict().get("code")
        if self.remaining <= 0 or not isinstance(code, str) or len(code.encode()) > MAX_RETURN:
            self.stopped = True
            return REJECTED
        start = time.monotonic()
        try:
            async with asyncio.timeout(min(self.timeout, self.remaining)):
                wrapped = await handler(args)
            # Never send nested arguments or metadata back to the model.
            raw = wrapped.return_value if isinstance(wrapped, ToolReturn) else wrapped
            if isinstance(raw, dict) and set(raw) == {"output"}:
                raw = raw["output"]
            if type(raw) not in (str, int) or self.stopped:
                self.stopped = True
                return REJECTED
            size = len(str(raw).encode())
            self.largest_materialized = max(self.largest_materialized, size)
            if size > self.remaining_bytes:
                self.stopped = True
                return REJECTED
            self.remaining_bytes -= size
            return raw
        except Exception:
            self.stopped = True
            return REJECTED
        finally:
            self.remaining -= time.monotonic() - start
