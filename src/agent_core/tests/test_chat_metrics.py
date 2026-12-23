"""Metadata-only performance budgets using a real graph and disposable ledgers."""

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent_core.agent import PersonalFinanceAgent, _single_agent_node
from agent_core.services.chat_metrics import current_work, measure_chat, model_round
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.timing import stage_timer
from agent_core.tests.test_approval_artifacts import ScriptedModel

RUN = "f" * 32


def reports(caplog: pytest.LogCaptureFixture) -> list[dict[str, int | str | None]]:
    return [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "agent_core.services.chat_metrics"
    ]


@pytest.mark.parametrize("bulk", [True, False])
async def test_graph_work_budget(
    ledger_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    bulk: bool,
):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    calls = [
        {"name": "ledger_find_accounts", "args": {"query": name}, "id": name}
        for name in ("Cash", "Dining")
    ]
    if bulk:
        calls = [
            {
                "name": "ledger_import_transactions",
                "args": {
                    "transactions_text": (
                        '2026-06-15 * "private-ledger"\n'
                        "  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY\n\n"
                    )
                    * 100,
                    "commit_message": "private-commit",
                },
                "id": "batch",
            }
        ]
    model = ScriptedModel(calls)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_: model)
    host = AgentOrchestrator(PersonalFinanceAgent(), Mock(), Mock())
    stream = host.run(
        workspace_path=str(ledger_workspace),
        repo_url="private-repo",
        token=None,
        user_id="test",
        request_id="test",
        api_key="private-key",
        model="scripted",
        agent_run_id=RUN,
        query="private-prompt",
        messages=[],
        conversation_meta={"attachment_blocks": [{"type": "text", "text": "private-file"}]},
    )
    chunks = [chunk async for chunk in stream]
    assert chunks[-1]["type"] == "history_snapshot"
    assert any(c.get("type") == "approval_required" for c in chunks) is bulk
    (record,) = reports(caplog)
    assert "private" not in json.dumps(record)
    assert record["agent_run_id"] == RUN
    assert record["outcome"] == "completed"
    assert record["model_rounds"] == 2
    assert record["parse_count"] == (2 if bulk else 1)
    assert record["tool_results"] == len(calls)
    size = sum(len(str(m.content).encode()) for m in model.results)
    assert record["tool_result_bytes"] == size
    assert 0 < size < (400 if bulk else 4096)
    assert current_work.get() is None


async def test_isolation_failure_and_early_close(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")

    async def source(count: int):
        for _ in range(count):
            with model_round():
                await asyncio.sleep(0)
        yield {"content": "private-reply"}
        yield {"type": "fatal", "message": "private-exception"}

    async def consume(count: int):
        async for _ in measure_chat(source(count), str(count) * 32):
            assert current_work.get() is None

    await asyncio.gather(consume(1), consume(3))
    stream = measure_chat(source(2), "private-invalid-id")
    await anext(stream)
    await stream.aclose()
    records = reports(caplog)
    assert len(records) == 3
    assert {r["agent_run_id"]: (r["model_rounds"], r["outcome"]) for r in records} == {
        "1" * 32: (1, "failed"),
        "3" * 32: (3, "failed"),
        None: (2, "incomplete"),
    }
    assert "private" not in json.dumps(records)


async def test_empty_stream_retry_and_replayed_tool_history(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")

    class Model:
        async def astream(self, *args, **kwargs):
            for chunk in ():
                yield chunk

        async def ainvoke(self, *args, **kwargs):
            return AIMessage(content="private-result")

    async def attempt():
        with stage_timer("worker_wait"):
            await asyncio.sleep(0.003)
        await _single_agent_node(
            {
                "preferred_language": "auto",
                "messages": [
                    ToolMessage(content="old", tool_call_id="old"),
                    HumanMessage(content="private-prompt"),
                    ToolMessage(content="新", tool_call_id="new", artifact={"private": True}),
                ],
            },
            {"configurable": {"single_loop_llm": Model()}},
        )
        raise RuntimeError("private-failure")
        yield {}

    with pytest.raises(RuntimeError):
        await anext(measure_chat(attempt(), RUN))
    (record,) = reports(caplog)
    assert record["outcome"] == "failed"
    assert record["model_rounds"] == 2
    assert record["tool_result_bytes"] == 3
    assert record["tool_results"] == 1
    assert int(str(record["worker_wait_ms"])) >= 2
    assert "private" not in json.dumps(record)


def test_report_has_separate_outcomes_and_omits_missing_or_private_values():
    import subprocess
    import sys

    path = Path(__file__).resolve().parents[3] / "benchmark/summarize_chat_metrics.py"
    encoded = [
        'INFO:chat:{"event":"chat.work","outcome":"completed","model_rounds":2}',
        '{"event":"chat.delivery","outcome":"succeeded","first_text_ms":null}',
        '{"event":"chat.delivery","outcome":"succeeded","first_text_ms":0}',
        '{"event":"chat.delivery","outcome":"succeeded","first_text_ms":95,"query":"private"}',
        '{"event":"chat.delivery","outcome":"failed","duration_ms":7}',
        '{"event":"chat.work","outcome":"private","model_rounds":3}',
        '{"event":"chat.work","outcome":"completed","model_rounds":true}',
        "not json",
    ]
    proc = subprocess.run(
        [sys.executable, str(path)],
        input="\n".join(encoded),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == {
        "chat.work.completed": {"model_rounds": {"n": 1, "p50": 2, "p95": 2}},
        "chat.delivery.succeeded": {"first_text_ms": {"n": 2, "p50": 0, "p95": 95}},
        "chat.delivery.failed": {"duration_ms": {"n": 1, "p50": 7, "p95": 7}},
    }


async def test_closing_orchestrator_finalizes_incomplete_work_before_return(
    ledger_workspace: Path, caplog: pytest.LogCaptureFixture
):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    git = Mock()
    host = AgentOrchestrator(Mock(), Mock(), git)
    stream = host.run(
        workspace_path=str(ledger_workspace),
        repo_url="repo",
        token=None,
        user_id="user",
        request_id="request",
        api_key="key",
        model="scripted",
        agent_run_id=RUN,
        query="test",
        messages=[],
        conversation_meta={},
    )
    async for chunk in stream:
        if chunk.get("state") == "working":
            break
    git.destroy.assert_not_called()
    await stream.aclose()
    git.destroy.assert_called_once_with(str(ledger_workspace))
    (record,) = reports(caplog)
    assert record["outcome"] == "incomplete"
    assert record["parse_count"] == 1
    assert current_work.get() is None
