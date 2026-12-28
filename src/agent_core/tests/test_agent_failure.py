"""A partial message must never be promoted to a successful action or snapshot."""

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import ModelFactory
from agent_core.services.activity import ActivityEmitter
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.types import LedgerConfig
from agent_core.tests.test_runtime_contract import Provider, calls


class Reply(httpx.AsyncByteStream):
    def __init__(self, parts, failure=None):
        self.parts = parts
        self.failure = failure
        self.closed = False

    async def aclose(self):
        self.closed = True

    async def __aiter__(self):
        for part in self.parts:
            yield f"data: {json.dumps(part)}\n\n".encode()
        if self.failure == "bad_frame":
            yield b"data: {bad\n\n"
        elif self.failure == "timeout":
            raise httpx.ReadTimeout("private marker")
        elif self.failure == "stall":
            await asyncio.Event().wait()
        elif self.failure == "partial_frame":
            yield b"data: {"
            raise httpx.ReadTimeout("private marker")
        yield b"data: [DONE]\n\n"


def chunk(delta, *, reason=None, usage=None, model="gpt-4o") -> dict[str, Any]:
    return {
        "id": "script",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": reason}] if not usage else [],
        "usage": usage,
    }


def sse(request, stream):
    return httpx.Response(
        200, request=request, stream=stream, headers={"content-type": "text/event-stream"}
    )


@pytest.mark.parametrize("fault", ["connect", "timeout", "stall"])
async def test_t1_18_recover_before_first_byte_only(monkeypatch, tmp_path, fault):
    fixture = Path(__file__).parents[3] / "benchmark/fixtures/investments-us-v1"
    workspace = shutil.copytree(fixture, tmp_path / "ledger")
    before = {p: p.read_bytes() for p in workspace.rglob("*.beancount")}
    purchase = (
        '2026-06-23 * "IBKR" "buy VTI" #invest\n'
        "  Assets:Investments:IBKR:VTI       2 VTI {250.00 USD}\n"
        "  Assets:Investments:IBKR:Cash   -500.00 USD\n"
    )
    from agent_core.tests.runtime_fixtures import prepare_call
    pending = calls(prepare_call(workspace, purchase))
    failed = Reply([], fault)
    success = Reply(
        [
            chunk(pending),
            chunk({}, reason="tool_calls"),
            chunk({}, usage={"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}),
        ]
    )
    sent = []

    async def send(client, request, **kwargs):
        sent.append(request.content)
        if len(sent) == 1:
            if fault == "connect":
                raise httpx.ConnectTimeout("private marker")
            return sse(request, failed)
        assert fault == "connect" or failed.closed
        return sse(request, success)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr("agent_core.provider.FIRST_BYTE_TIMEOUT", 0.05)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None))
    async with asyncio.timeout(3):
        events = [
            e
            async for e in agent.stream(
                "Record buying 2 shares of VTI at IBKR on 2026-06-23, "
                "cost basis $250 per share, paid from IBKR cash.",
                [],
                api_key="dummy",
                workspace=str(workspace),
                ledger_config=LedgerConfig(entry_path="main.beancount"),
            )
        ]
    assert len(sent) == 2 and sent[0] == sent[1]
    assert success.closed
    assert events[-1]["usage"]["tokens"] is None
    (action,) = [e["pending_action"] for e in events if e.get("type") == "approval_required"]
    assert PendingActionService.verify_pending_action(action) is None
    assert action["display"]["items"][0]["diff"] == purchase.strip()
    assert events[-1]["type"] == "history_snapshot"
    assert before == {p: p.read_bytes() for p in workspace.rglob("*.beancount")}


@pytest.mark.parametrize(
    ("fault", "attempts"),
    [
        ("timeout", 2),
        ("empty_after_timeout", 2),
        ("demo", 1),
        ("role", 1),
        ("partial_frame", 1),
        ("tool", 2),
    ],
)
async def test_timeout_replay_boundary(monkeypatch, fault, attempts):
    streams = []

    async def send(client, request, **kwargs):
        if fault == "role":
            reply = Reply([chunk({"role": "assistant"})], "timeout")
        elif fault == "partial_frame":
            reply = Reply([], "partial_frame")
        elif fault == "empty_after_timeout" and streams:
            reply = Reply([])
        elif fault == "tool" and not streams:
            read = calls(("attachment_read", {"attachment_id": "x"}))
            reply = Reply([chunk(read), chunk({}, reason="tool_calls")])
        else:
            reply = Reply([], "timeout")
        streams.append(reply)
        return sse(request, reply)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None, demo=fault == "demo"))
    events = [e async for e in agent.stream("query", [], api_key="dummy")]
    assert len(streams) == attempts
    assert all(stream.closed for stream in streams)
    assert [e["type"] for e in events if "type" in e] == ["fatal"]
    assert "private marker" not in str(events)


async def test_first_byte_deadline_includes_connection(monkeypatch):
    cancelled = []

    async def send(client, request, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr("agent_core.provider.FIRST_BYTE_TIMEOUT", 0.01)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None))
    async with asyncio.timeout(3):
        events = [e async for e in agent.stream("query", [], api_key="dummy")]
    assert len(cancelled) == 2
    assert [e["type"] for e in events if "type" in e] == ["fatal"]


async def test_cancellation_before_first_byte_closes_without_retry(monkeypatch):
    started = asyncio.Event()
    streams = []

    async def send(client, request, **kwargs):
        streams.append(Reply([], "stall"))
        started.set()
        return sse(request, streams[-1])

    async def consume():
        agent = PersonalFinanceAgent(model_factory=ModelFactory(None))
        return [e async for e in agent.stream("query", [], api_key="dummy")]

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with asyncio.timeout(3):
        task = asyncio.create_task(consume())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(streams) == 1 and streams[0].closed


async def test_initial_timeout_retry_allows_more_than_thirteen_sends(monkeypatch):
    def respond(n, payload):
        if n == 1:
            raise httpx.ReadTimeout("private marker")
        if n == 15:
            return {"content": "finished"}
        return calls(("attachment_read", {"attachment_id": f"missing-{n}"}))

    provider = Provider(monkeypatch, respond)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None))
    events = [e async for e in agent.stream("query", [], api_key="dummy")]
    assert len(provider.sent) == 15
    assert events[-1]["type"] == "history_snapshot"
    assert events[-1]["usage"]["tokens"] is None


@pytest.mark.parametrize("failure", [400, 401, 429, "bad_frame", "timeout", "length"])
async def test_failure_after_streaming(monkeypatch, failure):
    sent = []

    async def send(client, request, **kwargs):
        sent.append(request)
        if isinstance(failure, int):
            return httpx.Response(failure, request=request, json={"error": "private marker"})
        parts = [chunk({"role": "assistant", "content": "partial"})]
        if failure == "length":
            parts.append(chunk({}, reason="length"))
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=Reply(parts, failure),
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    agent = PersonalFinanceAgent()
    events = [
        c
        async for c in agent.stream(
            "new question",
            [{"role": "assistant", "content": "previous answer"}],
            api_key="dummy",
            activity_emitter=ActivityEmitter(run_id="synthetic"),
        )
    ]
    assert len(sent) == 1
    assert [e.get("type") for e in events].count("fatal") == 1
    expected = "MODEL_TIMEOUT" if failure == "timeout" else "INTERNAL_ERROR"
    assert events[-1]["code"] == expected
    assert all(e.get("type") not in {"history_snapshot", "approval_required"} for e in events)
    assert "previous answer" not in str(events)
    assert "private marker" not in str(events)


@pytest.mark.parametrize(
    ("endpoint", "model", "usage", "thinking"),
    [
        (None, "gpt-4o", True, False),
        ("api.deepseek.com", "deepseek-v4-flash", True, True),
        ("api.deepseek.com", "deepseek-v4-pro", True, False),
        ("api.deepseek.com", "deepseek-chat", True, True),
        ("proxy.invalid", "deepseek-v4-flash", False, False),
        ("proxy.invalid", "custom", False, False),
    ],
)
async def test_wire_profiles(monkeypatch, endpoint, model, usage, thinking):
    sent = []

    async def send(client, request, **kwargs):
        assert request.url.host == (endpoint or "api.openai.com")
        payload = json.loads(request.content)
        sent.append(payload)
        assert payload["model"] == model
        assert ("stream_options" in payload) == usage
        parts = [chunk({"role": "assistant"})]
        if len(sent) == 1:
            if thinking:
                parts.append(chunk({"reasoning_content": "private marker"}))
            parts.append(chunk({"content": "checking"}))
            parts.append(
                chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "attachment_read",
                                    "arguments": '{"attachment_id":"x"}',
                                },
                            }
                        ]
                    }
                )
            )
            parts.append(chunk({}, reason="tool_calls"))
        else:
            parts.extend([chunk({"content": "ans"}), chunk({"content": "wer"}, reason="stop")])
        if usage:
            parts.append(
                chunk({}, usage={"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23})
            )
        return httpx.Response(
            200, request=request, stream=Reply(parts), headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    factory = ModelFactory(f"https://{endpoint}/v1" if endpoint else None)
    agent = PersonalFinanceAgent(model_factory=factory)
    events = [e async for e in agent.stream("question", [], api_key="dummy", model=model)]
    assert len(sent) == 2
    if thinking:
        previous = next(m for m in sent[1]["messages"] if m["role"] == "assistant")
        assert previous["reasoning_content"] == "private marker"
    assert "private marker" not in str(events)
    assert events[-1]["messages"][-1]["content"] == "answer"
    assert "checking" not in str(events[-1])
    assert events[-1]["usage"]["tokens"] == (46 if usage else None)


async def test_client_separation_and_missing_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    seen = []

    async def send(client, request, **kwargs):
        seen.append((request.url.host, request.headers["authorization"]))
        await asyncio.sleep(0)
        return httpx.Response(400, request=request, json={"error": "unavailable"})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)

    async def run(domain, key):
        agent = PersonalFinanceAgent(model_factory=ModelFactory(f"https://{domain}/v1"))
        events = [e async for e in agent.stream("query", [], api_key=key)]
        assert events[-1]["type"] == "fatal"
        assert domain not in str(events)

    await asyncio.gather(
        run("a.invalid", "first"), run("b.invalid", "second"), run("c.invalid", "")
    )
    assert sorted(seen) == [("a.invalid", "Bearer first"), ("b.invalid", "Bearer second")]


@pytest.mark.parametrize("tool", [False, True])
@pytest.mark.parametrize("host", ["api.openai.com", "api.deepseek.com", "proxy.invalid"])
async def test_truncated_provider_never_dispatches_even_complete_arguments(
    monkeypatch, host, tool, ledger_workspace
):
    from unittest.mock import Mock

    from agent_core.services.ledger_tools.service import LedgerSession
    from agent_core.tests.runtime_fixtures import prepare_call

    name, args = prepare_call(ledger_workspace, "2026-06-01 open Assets:New CNY")
    prepare = Mock()
    monkeypatch.setattr(LedgerSession, "invoke", prepare)
    sent = []

    async def send(client, request, **kwargs):
        sent.append(request)
        delta = {"role": "assistant", "content": "partial"}
        if tool:
            delta = {
                "tool_calls": [
                    {
                        "id": "call-one",
                        "index": 0,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args),
                        },
                    }
                ]
            }
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            content=f"data: {json.dumps(chunk(delta))}\n\n",
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(f"https://{host}/v1"))
    events = [
        e async for e in agent.stream("open", [], workspace=str(ledger_workspace), api_key="dummy")
    ]
    assert len(sent) == 1
    prepare.assert_not_called()
    assert events[-1]["type"] == "fatal"
    assert not any(e.get("type") in {"history_snapshot", "approval_required"} for e in events)


async def test_http_transport_never_logs_url(monkeypatch, caplog):
    import logging

    from agent_core.provider import configure_provider_logging

    async def handle(transport, request):
        return httpx.Response(
            200,
            request=request,
            stream=Reply([chunk({"content": "ok"}, reason="stop")]),
            headers={"content-type": "text/event-stream"},
        )

    caplog.set_level(logging.INFO)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    configure_provider_logging()
    agent = PersonalFinanceAgent(model_factory=ModelFactory("https://hidden.invalid/private"))
    events = [e async for e in agent.stream("query", [], api_key="dummy")]
    assert events[-1]["type"] == "history_snapshot"
    assert "hidden.invalid" not in caplog.text
    for url in ("https://host.invalid/?key=x", "https://host.invalid/#x", "https://u@host.invalid"):
        with pytest.raises(ValueError):
            async with ModelFactory(url).open("gpt-4o", "dummy"):
                pytest.fail("Unsafe endpoint")


@pytest.mark.parametrize("version", ["2.3", "2.4"])
async def test_asgi_disconnect_closes_generator_in_owner_task(version, monkeypatch):
    from starlette.requests import ClientDisconnect

    monkeypatch.setenv("AGENT_MODE", "cloud")
    from agent_core import main
    from agent_core.context import agent_request_id

    before = agent_request_id.get()
    closed = []
    started = asyncio.Event()

    class Source:
        async def run(self, **kwargs):
            try:
                yield {"type": "activity"}
            finally:
                await asyncio.sleep(0)
                closed.append(agent_request_id.get())

    async def send(message):
        if message["type"] == "http.response.body":
            started.set()
            if version == "2.4":
                raise BrokenPipeError()
            await asyncio.Event().wait()

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    monkeypatch.setattr(main, "_orchestrator", Source())
    response = await main.agent_chat(
        main.ChatRequest(
            repo=main.RepoInfo(
                url="ignored", token="ignored", branch="main", github_repository_id="42",
            ),
            user_id="user",
            request_id="sample",
            api_key="key",
            model="gpt-4o",
            query="query",
            conversation=main.ChatConversationMeta(),
        )
    )
    scope = {"type": "http", "asgi": {"spec_version": version}}
    assert isinstance(response, main.ChatStreamResponse)
    try:
        await response(scope, receive, send)
    except ClientDisconnect:
        assert version == "2.4"
    assert closed == ["sample"]
    assert agent_request_id.get() == before


@pytest.mark.parametrize("id_value", ["", None, "call-1"])
async def test_split_tool_call_needs_provider_id(monkeypatch, ledger_workspace, id_value):
    from agent_core.tests.runtime_fixtures import prepare_call
    arguments = json.dumps(prepare_call(ledger_workspace, "2026-01-01 open Assets:New")[1])
    async def send(client, request, **kwargs):
        header = {
            "index": 0,
            "id": id_value,
            "type": "function",
            "function": {"name": "prepare_change_set", "arguments": ""},
        }
        args = {
            "index": 0,
            "function": {"arguments": arguments},
        }
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=Reply(
                [
                    chunk({"tool_calls": [header]}),
                    chunk({"tool_calls": [args]}),
                    chunk({}, reason="tool_calls"),
                ]
            ),
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    agent = PersonalFinanceAgent()
    events = [
        e async for e in agent.stream("open", [], workspace=str(ledger_workspace), api_key="dummy")
    ]
    assert any(e.get("type") == "approval_required" for e in events) == bool(id_value)
    assert events[-1]["type"] == ("history_snapshot" if id_value else "fatal")


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize(
    "fault", ["choices", "legacy", "missing_finish", "stop", "missing_id", None]
)
async def test_original_wire_group_verified_before_dispatch(
    monkeypatch, ledger_workspace, fallback, fault
):
    from agent_core.tests.runtime_fixtures import prepare_call
    arguments = json.dumps(prepare_call(ledger_workspace, "2026-01-01 open Assets:New")[1])
    attempts = []

    async def send(client, request, **kwargs):
        attempts.append(request)
        if fallback and len(attempts) == 1:
            return httpx.Response(
                200,
                request=request,
                stream=Reply([]),
                headers={"content-type": "text/event-stream"},
            )
        call: dict[str, Any] = {
            "type": "function",
            "id": "" if fault == "missing_id" else "one",
            "function": {
                "name": "prepare_change_set",
                "arguments": arguments,
            },
        }
        message: dict[str, Any] = {"role": "assistant", "tool_calls": [call]}
        if fault == "legacy":
            message["function_call"] = call["function"]
        response = chunk(message)
        choice = response["choices"][0]
        finish = {"stop": "stop", "missing_finish": None}.get(fault, "tool_calls")
        if fault == "choices":
            response["choices"].append(dict(choice))
        if fallback:
            response["object"] = "chat.completion"
            choice["message"] = choice.pop("delta")
            choice["finish_reason"] = finish
            if fault == "choices":
                response["choices"][1] = dict(choice)
            return httpx.Response(200, request=request, json=response)
        call["index"] = 0
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            stream=Reply([response, chunk({}, reason=finish)]),
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    events = [
        e
        async for e in PersonalFinanceAgent().stream(
            "open", [], workspace=str(ledger_workspace), api_key="dummy"
        )
    ]
    assert len(attempts) == (2 if fallback else 1)
    assert any(e.get("type") == "approval_required" for e in events) == (fault is None)
    assert events[-1]["type"] == ("fatal" if fault else "history_snapshot")


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        ([{"prompt_tokens": 8}, {"completion_tokens": 2, "total_tokens": 10}], 10),
        ([{"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}] * 2, 10),
        ([{"prompt_tokens": 8, "completion_tokens": 0}, {"completion_tokens": 2}], 10),
        ([{"prompt_tokens": 8}], None),
        ([{"prompt_tokens": 42}, {"prompt_tokens": None, "completion_tokens": 3}], 45),
        ([{"prompt_tokens": "private-marker", "completion_tokens": 2, "total_tokens": 10}], -1),
    ],
)
async def test_cumulative_usage_and_serializer_hygiene(monkeypatch, recwarn, usage, expected):
    async def send(client, request, **kwargs):
        parts = [chunk({"content": "ok"}, reason="stop"), *(chunk({}, usage=u) for u in usage)]
        return httpx.Response(
            200, request=request, stream=Reply(parts), headers={"content-type": "text/event-stream"}
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    events = [e async for e in PersonalFinanceAgent().stream("query", [], api_key="dummy")]
    if expected == -1:
        assert events[-1]["type"] == "fatal"
    else:
        assert events[-1]["usage"]["tokens"] == expected
    assert all("private-marker" not in str(w.message) for w in recwarn)


@pytest.mark.parametrize("disconnect", [False, True])
async def test_chat_heartbeat_without_events(monkeypatch, disconnect):
    monkeypatch.setenv("AGENT_MODE", "cloud")
    from agent_core.main import ChatStreamResponse

    released = asyncio.Event()
    closed = asyncio.Event()
    bodies = []

    async def events():
        try:
            await released.wait()
            yield "data: [DONE]\n\n"
        finally:
            closed.set()

    async def send(message):
        if body := message.get("body"):
            bodies.append(body)
            if disconnect:
                raise BrokenPipeError()
            released.set()

    response = ChatStreamResponse(events())
    response.heartbeat_seconds = 0.02
    async with asyncio.timeout(2):
        if disconnect:
            with pytest.raises(BrokenPipeError):
                await response.stream_response(send)
        else:
            await response.stream_response(send)
            assert bodies[-1] == b"data: [DONE]\n\n"
        assert bodies[0] == b": keep-alive\n\n"
        assert closed.is_set()


async def test_streaming_http_error_closes_before_read_without_retry(monkeypatch):
    attempts = []

    class ErrorBody(httpx.AsyncByteStream):
        closed = False
        read = False

        async def __aiter__(self):
            self.read = True
            yield b": heartbeat\n\n"
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True

    async def send(client, request, **kwargs):
        body = ErrorBody()
        attempts.append(body)
        return httpx.Response(429, request=request, stream=body)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    async with asyncio.timeout(2):
        events = [e async for e in PersonalFinanceAgent().stream("test", [], api_key="dummy")]
    assert len(attempts) == 1
    assert attempts[0].closed and not attempts[0].read
    assert events[-1]["type"] == "fatal"
    assert events[-1]["code"] == "INTERNAL_ERROR"
