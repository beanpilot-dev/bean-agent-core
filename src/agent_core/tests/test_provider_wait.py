"""A scripted localhost provider exercises the SDK's actual SSE decoder and sockets."""

import asyncio
import gzip
import json
import logging
from contextlib import asynccontextmanager

import httpx2 as httpx
import pytest

from agent_core import provider
from agent_core.agent import PersonalFinanceAgent
from agent_core.tests.test_agent_failure import chunk
from agent_core.tests.test_runtime_contract import calls


def frame(delta, reason=None):
    return f"data: {json.dumps(chunk(delta, reason=reason))}\n\n".encode()


@asynccontextmanager
async def scripted(scenario):
    connections = []
    reached = asyncio.Event()

    async def serve(reader, writer):
        closed = asyncio.Event()
        connections.append(closed)
        number = len(connections)
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            size = headers.lower().split(b"content-length: ")[1].splitlines()[0]
            await reader.readexactly(int(size))
            if number == 2 and scenario == "headers":
                await reader.read()
                return
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )
            if number == 1:
                if scenario != "fallback":
                    writer.write(frame(calls(("attachment_read", {"attachment_id": "x"}))))
                    writer.write(frame({}, "tool_calls"))
                writer.write(b"data: [DONE]\n\n")
                return
            if scenario in ("silent", "fallback"):
                await reader.read()
                return
            if scenario == "partial":
                writer.write(
                    frame(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "private",
                                    "type": "function",
                                    "function": {
                                        "name": "ledger_import_transactions",
                                        "arguments": "{",
                                    },
                                }
                            ]
                        }
                    )
                )
            reached.set()
            count = 0
            while not reader.at_eof():
                if scenario in ("long", "active"):
                    writer.write(frame({"content": "ok"}))
                    count += 1
                    if scenario == "long" and count == 6:
                        writer.write(frame({}, "stop") + b"data: [DONE]\n\n")
                        return
                elif scenario == "spaces":
                    writer.write(frame({"content": "  "}))
                elif scenario == "role":
                    writer.write(frame({"role": "assistant", "content": ""}))
                else:
                    writer.write(b": ping\n\n")
                await writer.drain()
                await asyncio.sleep(0.035)
        except ConnectionError:
            pass
        finally:
            writer.close()
            closed.set()

    async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
        endpoint = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        agent = PersonalFinanceAgent(model_factory=provider.ModelFactory(endpoint))

        async def consume():
            return [event async for event in agent.stream("test", [], api_key="dummy")]

        async with asyncio.timeout(4):
            yield consume, reached
            assert len(connections) == 2
            for closed in connections:
                await closed.wait()


@pytest.mark.parametrize(
    "scenario",
    ["headers", "silent", "ping", "role", "spaces", "partial", "active", "fallback", "long"],
)
async def test_followup_deadlines(monkeypatch, caplog, scenario):
    monkeypatch.setattr(provider, "PROGRESS_TIMEOUT", 0.14)
    monkeypatch.setattr(provider, "CALL_TIMEOUT", 0.25 if scenario == "active" else 2)
    caplog.set_level(logging.INFO, logger=provider.__name__)
    token = provider.agent_request_id.set("private\nhttps://private.invalid")
    try:
        async with scripted(scenario) as (consume, _):
            events = await consume()
    finally:
        provider.agent_request_id.reset(token)
    metrics = [json.loads(r.getMessage()) for r in caplog.records if r.name == provider.__name__]
    assert len(metrics) == 2
    assert "private" not in str(metrics)
    assert metrics[-1]["duration_ms"] >= 125
    if scenario == "long":
        assert events[-1]["type"] == "history_snapshot"
        assert metrics[-1]["outcome"] == "completed"
    else:
        assert [event["type"] for event in events if "type" in event] == ["fatal"]
        assert "private" not in str(events)
        assert metrics[-1]["outcome"] == "timeout"
    assert (metrics[-1]["first_usable_ms"] is not None) == (
        scenario in ("long", "active", "partial")
    )


async def test_user_cancellation_closes_followup():
    async with scripted("ping") as (consume, reached):
        task = asyncio.create_task(consume())
        await reached.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_turn_deadline_survives_round_change(monkeypatch):
    monkeypatch.setattr(provider, "TURN_TIMEOUT", 0.28)
    async with scripted("active") as (consume, _):
        events = await consume()
    assert events[-1]["type"] == "fatal"


@pytest.mark.parametrize("compressed", [True, False])
@pytest.mark.parametrize(
    "prefix,tail,accepted",
    [
        (False, b'data: {"choices":[{"delta":{"tool_calls":[', False),
        (True, b'data: {"choices":[{"delta":{"tool_calls":[', False),
        (True, b'data: {"tool_calls":[\n: ping\n', False),
        (True, b"data: [DONE]\n", True),
        (True, b": ping\n", True),
        (True, b"data:[DONE]\r\n", True),
        (True, b": ping\r\n", True),
    ],
)
async def test_split_tail_and_transport_outcome(
    monkeypatch, caplog, compressed, prefix, tail, accepted
):
    caplog.set_level(logging.INFO, logger=provider.__name__)
    attempts = []

    class CutOff(httpx.AsyncByteStream):
        async def __aiter__(self):
            body = (frame({"content": "ok"}, "stop") if prefix else b"") + tail
            if compressed:
                body = gzip.compress(body)
            for index in range(0, len(body), 9):
                yield body[index : index + 9]

    async def send(client, request, **kwargs):
        attempts.append(1)
        headers = {"content-type": "text/event-stream"}
        if compressed:
            headers["content-encoding"] = "gzip"
        return httpx.Response(200, request=request, stream=CutOff(), headers=headers)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    events = [e async for e in PersonalFinanceAgent().stream("test", [], api_key="dummy")]
    assert [event["type"] for event in events if "type" in event] == [
        "history_snapshot" if accepted else "fatal"
    ]
    assert len(attempts) == 1
    (metric,) = [json.loads(r.getMessage()) for r in caplog.records if r.name == provider.__name__]
    assert metric["outcome"] == ("completed" if accepted else "incomplete")
