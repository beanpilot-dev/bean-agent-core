"""Run from agent-core only in an isolated candidate environment.

uv run --locked --extra dev --with 'pydantic-ai-harness[codemode]==1.0.0' \
    python -m pytest -q benchmark/test_scoped_code_mode.py

Offline scripted model, synthetic fixtures, no live providers or operating-system access.
"""

import asyncio
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import pytest
from pydantic_ai import Agent, RunContext, Tool
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from scoped_code_mode import MAX_RETURN, READS, REJECTED, ReadBudget, sandbox

from agent_core.services.queries import LedgerQueryService
from agent_core.services.tool_ports import create_workflow_tool_dependencies
from agent_core.tests.conftest import ledger_workspace  # noqa: F401
from agent_core.workflow.tools import MODEL_TOOLS
from agent_core.workflow.turn import Turn
from benchmark.compact_lookup import COMPACT_TOOLS, count_rows, references, resolve

DEPENDENT = 'ref = await resolve(hint="Dining")\nawait count_rows(ref=ref)'
INDEPENDENT = (
    'import asyncio\na, b = await asyncio.gather(resolve(hint="Dining"), resolve(hint="Cash"))'
    "\nint(a != b)"
)


@pytest.fixture
def turn(ledger_workspace):  # noqa: F811
    return Turn(str(ledger_workspace), create_workflow_tool_dependencies(), allowed_tools=READS)


async def run(turn, programs, budget=None, *, snippet_calls=12):
    outputs = []
    budget = budget or ReadBudget()

    async def choose(messages, info):
        if len(messages) > 1:
            outputs.append(messages[-1].parts[-1].content)
        if len(outputs) == len(programs):
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart("run_code", {"code": programs[len(outputs)]})])

    mode = sandbox(turn, enabled=True, snippet_calls=snippet_calls)
    assert mode
    agent = Agent(
        FunctionModel(choose),
        deps_type=Turn,
        tools=[*MODEL_TOOLS, *COMPACT_TOOLS],
        capabilities=[budget, mode],
    )
    try:
        async with asyncio.timeout(45):
            result = await agent.run("fixture", deps=turn)
        assert result.usage.requests == len(programs) + 1
        assert "Expenses:Food:Dining" not in repr(result.all_messages())
        return outputs
    finally:
        references(turn).clear()


def test_disabled_scopes(turn):
    assert not sandbox(turn, enabled=False)
    for scope in ["demo", "repair", "attachments"]:
        assert not sandbox(turn, enabled=True, **{scope: True})
    assert not sandbox(replace(turn, whitelist=["Assets"]), enabled=True)
    assert not sandbox(replace(turn, allowed_tools=frozenset()), enabled=True)


@pytest.mark.parametrize(
    "program",
    [
        'await ledger_open_account(account_name="Assets:Test")',
        'fn = ledger_open_account\nawait fn(account_name="Assets:Test")',
        'await market_fetch_price(instrument="AAPL")',
        'await attachment_read(attachment_id="att_0")',
        'await ledger_query(bql="SELECT account")',
        'await count_rows(ref=".*")',
    ],
)
async def test_forbidden_paths_never_dispatch(turn, program):
    ports = Mock()
    turn.ports = ports
    assert await run(turn, [program]) == [REJECTED]
    assert ports.mock_calls == []


async def test_isolation_and_dependencies(turn):
    left, right = await asyncio.gather(
        run(turn, [DEPENDENT, "await count_rows(ref=ref)"]),
        run(replace(turn), ['await resolve(hint="Assets")', "await count_rows(ref=ref)"]),
    )
    assert left == [2, 2]
    assert right == ["ambiguous", REJECTED]
    assert await run(replace(turn), ["await count_rows(ref=ref)"]) == [REJECTED]


async def test_attempt_and_snippet_caps(turn):
    budget = ReadBudget(limit=2)
    assert await run(turn, [DEPENDENT], budget) == [2]
    assert (budget.snippets, budget.attempts) == (1, 2)
    budget = ReadBudget(limit=1)
    assert await run(turn, [INDEPENDENT], budget) == [REJECTED]
    assert budget.attempts == 1
    budget = ReadBudget(limit=1)
    assert await run(
        turn, ["ref = await resolve(hint='Dining')\n1", "await count_rows(ref=ref)"], budget
    ) == [1, REJECTED]
    assert budget.attempts == 1
    budget = ReadBudget()
    assert await run(turn, [DEPENDENT], budget, snippet_calls=1) == [REJECTED]
    assert budget.attempts == 1


async def test_stdout_materialization_prevents_qualification(turn):
    budget = ReadBudget()
    assert await run(turn, ["print('数' * 5500)"], budget) == [REJECTED]
    # A smaller public capture limit would change this finding and warrant re-evaluation.
    assert budget.largest_materialized > MAX_RETURN
    budget = ReadBudget()
    assert await run(turn, ["'a' * 16384", "'b'"], budget) == ["a" * 16384, REJECTED]


@pytest.mark.parametrize("cancel", [True, False])
async def test_drain_dispatched_worker(turn, monkeypatch, cancel):
    entered, finished = Event(), Event()
    release = Event()
    original = LedgerQueryService.find_accounts

    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(timeout=3)
        finished.set()
        return original(*args, **kwargs)

    monkeypatch.setattr(LedgerQueryService, "find_accounts", staticmethod(slow))
    budget = ReadBudget(timeout=0.25)
    task = asyncio.create_task(run(turn, [DEPENDENT], budget))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if cancel:
            task.cancel()
        await asyncio.sleep(0.35)
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await task == [REJECTED]
    assert finished.is_set() and budget.attempts == 1 and budget.active == 0


async def test_compare_ordinary_and_fixed_lookup(turn):
    async def count_hint(ctx: RunContext[Turn], hint: str) -> int:
        """Count exact transactions by unique hint, with the same two reads."""
        return await count_rows(ctx, await resolve(ctx, hint))

    async def compare(fixed):
        async def choose(messages, info):
            if len(messages) == 1:
                key = "count_hint" if fixed else "resolve"
                return ModelResponse(parts=[ToolCallPart(key, {"hint": "Dining"})])
            value = messages[-1].parts[-1].content
            if isinstance(value, str):
                return ModelResponse(parts=[ToolCallPart("count_rows", {"ref": value})])
            assert value == 2
            return ModelResponse(parts=[TextPart("2")])

        agent = Agent(
            FunctionModel(choose), deps_type=Turn, tools=[*COMPACT_TOOLS, Tool(count_hint)]
        )
        result = await agent.run("fixture", deps=replace(turn))
        return result.usage.requests

    assert await compare(False) == 3
    assert await compare(True) == 2
    assert await run(turn, [DEPENDENT]) == [2]
    assert await run(turn, [INDEPENDENT]) == [1]
    assert await run(turn, []) == []


@pytest.mark.parametrize("quota", [1, 2])
async def test_next_wire_and_sdk_metadata_exclude_internal_fields(turn, monkeypatch, quota, caplog):
    from agent_core.provider import ModelFactory
    from agent_core.tests.test_runtime_contract import Provider, calls

    def reply(n, body):
        if n == 1:
            return calls(("run_code", {"code": DEPENDENT}))
        return {"content": "done"}

    provider = Provider(monkeypatch, reply)
    budget = ReadBudget(limit=quota)
    mode = sandbox(turn, enabled=True)
    assert mode
    async with ModelFactory.from_environment().open("gpt-4o", "synthetic") as model:
        result = await Agent(
            model,
            deps_type=Turn,
            tools=[*MODEL_TOOLS, *COMPACT_TOOLS],
            capabilities=[budget, mode],
        ).run("fixture", deps=turn, timeout=45)
    assert len(provider.sent) == 2
    assert provider.sent[-1]["messages"][-1]["content"] == (REJECTED if quota == 1 else "2")
    for marker in ("Expenses:Food:Dining", "txn_v1_", *references(turn)):
        assert marker not in repr(provider.sent)
        assert marker not in repr(result.all_messages())
        assert marker not in caplog.text


async def test_timeout_while_waiting_for_worker(turn):
    from agent_core.services.operations.blocking import run_blocking

    release = Event()
    ready = [Event() for _ in range(4)]

    def occupied(entered):
        entered.set()
        assert release.wait(timeout=5)

    tasks = [asyncio.create_task(run_blocking(occupied, event)) for event in ready]
    turn.ports = Mock()
    try:
        for entered in ready:
            assert await asyncio.to_thread(entered.wait, 2)
        budget = ReadBudget(timeout=0.15)
        assert await run(turn, [DEPENDENT], budget) == [REJECTED]
        assert budget.attempts == 1 and budget.active == 0
        turn.ports.queries.find_accounts.assert_not_called()
    finally:
        release.set()
        await asyncio.gather(*tasks)
