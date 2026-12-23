# /// script
# requires-python = ">=3.11"
# dependencies = ["pydantic-ai-harness[codemode]==1.0.0"]
# ///
"""Offline SDK experiment. Run with uv run --no-project benchmark/probe_code_mode.py.

No provider, ledger, credentials, file access or production tools are registered.
A scripted model sends the same program twice in separate runs with different budgets.
"""

import asyncio
from typing import TypedDict

from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_harness import CodeMode

PROGRAM = """import asyncio
a, b = await asyncio.gather(lookup(index=10), lookup(index=13))
print(a["n"] + b["n"])"""


class Reading(TypedDict):
    n: int
    unused: str


async def probe(limit: int) -> None:
    active = peak = calls = rounds = 0
    both_started = asyncio.Event()

    async def lookup(index: int) -> Reading:
        """Return a synthetic observation."""
        nonlocal active, peak, calls
        calls += 1
        active += 1
        peak = max(peak, active)
        try:
            if active == 2:
                both_started.set()
            if limit == 2:
                await asyncio.wait_for(both_started.wait(), timeout=3)
            return {"n": index, "unused": "private_fragment" * 1024}
        finally:
            active -= 1

    async def scripted_model(messages, info):
        nonlocal rounds
        rounds += 1
        assert [tool.name for tool in info.function_tools] == ["run_code"]
        if rounds == 1:
            return ModelResponse(parts=[ToolCallPart("run_code", {"code": PROGRAM})])
        part = messages[-1].parts[0]
        response = part.content
        # Log booleans only. Probe both the visible response and SDK-local history.
        visible = "private_fragment" in str(response)
        metadata = "private_fragment" in repr(getattr(part, "metadata", None))
        print(f"cap={limit} intermediate_in_result={visible} intermediate_in_metadata={metadata}")
        if limit == 2:
            assert response == {"output": "23\n"}
        else:
            assert "1 nested tool calls" in str(response)
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(
        FunctionModel(scripted_model),
        tools=[lookup],
        capabilities=[CodeMode(tools=["lookup"], max_tool_calls=limit)],
    )
    await agent.run("Run the two synthetic lookups")
    assert rounds == 2 and calls == peak == limit
    print(f"cap={limit} model_calls={rounds} host_calls={calls} peak_concurrency={peak}")


async def main() -> None:
    await probe(2)
    await probe(1)


if __name__ == "__main__":
    asyncio.run(main())
