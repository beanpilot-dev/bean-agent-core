"""Metadata-only performance budgets using a real SDK loop and disposable ledgers."""

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.chat_metrics import current_work, measure_chat, model_round
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.timing import stage_timer
from agent_core.tests.test_runtime_contract import Provider
from agent_core.tests.test_runtime_contract import calls as tool_calls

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
    from agent_core.tests.runtime_fixtures import revision
    head = revision(ledger_workspace)
    calls = [
        {"name": "ledger_accounts", "args": {"query": name}, "id": name}
        for name in ("Cash", "Dining")
    ]
    if bulk:
        calls = [
            {
                "name": "prepare_change_set",
                "args": {
                    "expected_head_sha": head,
                    "operations": [{
                        "op": "insert",
                        "directive": f'2026-06-15 * "private-ledger-{i}"\n'
                           "  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY",
                    } for i in range(100)],
                },
                "id": "batch",
            }
        ]

    def reply(n, body):
        if n == 1:
            return tool_calls(*[(c["name"], c["args"]) for c in calls])
        return {"content": "done"}

    provider = Provider(monkeypatch, reply)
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
    assert record["model_rounds"] == (1 if bulk else 2)
    assert record["repeated_read_rounds"] == 0
    assert record["parse_count"] in ({2, 3} if bulk else {1})
    assert record["tool_results"] == len(calls)
    size = sum(
        len(m["content"].encode()) for m in provider.sent[-1]["messages"] if m["role"] == "tool"
    )
    assert record["tool_result_bytes"] == size
    assert size == 0 if bulk else 0 < size < 4096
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


async def test_empty_initial_stream_retry(caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="agent_core.services.chat_metrics")
    provider = Provider(monkeypatch, lambda n, _: {} if n == 1 else {"content": "done"})

    async def attempt():
        with stage_timer("worker_wait"):
            await asyncio.sleep(0.003)
        async for event in PersonalFinanceAgent().stream("query", [], api_key="dummy"):
            yield event

    events = [e async for e in measure_chat(attempt(), RUN)]
    assert events[-1]["type"] == "history_snapshot"
    assert [bool(r.get("stream")) for r in provider.sent] == [True, False]
    (record,) = reports(caplog)
    assert record["model_rounds"] == 2
    assert record["tool_results"] == record["tool_result_bytes"] == 0
    assert int(str(record["worker_wait_ms"])) >= 2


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
        '{"event":"chat.work","outcome":"completed","repeated_read_rounds":1}',
        '{"event":"chat.work","outcome":"private","model_rounds":3}',
        '{"event":"chat.work","outcome":"completed","model_rounds":true}',
        '{"event":"chat.provider","outcome":"timeout","duration_ms":5}',
        '{"event":"chat.provider","outcome":"timeout","duration_ms":8}',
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
        "chat.provider.timeout": {
            "duration_ms": {"n": 2, "p50": 5, "p95": 8, "maximum": 8, "mean": 6.5},
            "timeout_count": 2,
        },
        "chat.work.completed": {
            "model_rounds": {"n": 1, "p50": 2, "p95": 2},
            "repeated_read_rounds": {"n": 1, "p50": 1, "p95": 1},
        },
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
