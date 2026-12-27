"""Use the real SDK, isolated Git and synthetic responses for private chat."""

import asyncio
import json
import runpy
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock

import httpx
import httpx2 as sdk
import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import RELAY_MODELS, ModelFactory, relay_url
from agent_core.tests import test_standalone_runtime as local
from agent_core.tests import test_standalone_ssh as ssh
from agent_core.tests.test_runtime_contract import Provider, calls
from agent_core.tests.test_standalone_runtime import (
    BASE,
    BRANCH,
    PRIVATE,
    _approved,
    _git,
)

origin = local.origin
peer = ssh.peer

RELAY = "http://srv:9011/v1"
AUTH = {"x-agent-core-secret": "synthetic-service"}
TURN = {
    "user_id": BASE["user_id"],
    "request_id": "test-command",
    "query": "Synthetic input",
    "provider": "openai",
    "model": RELAY_MODELS["openai"],
    "grant": "private-chat-grant",
}


@asynccontextmanager
async def deployment(monkeypatch, *, enabled=True):
    monkeypatch.setenv("LEDGER_RUNTIME_SECRET", AUTH["x-agent-core-secret"])
    monkeypatch.setenv("AGENT_MODEL_RELAY_URL", RELAY if enabled else "")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: unwanted\nX-Private: unwanted")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unwanted.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "unwanted")
    monkeypatch.setenv("OPENAI_ORG_ID", "unwanted")
    service = runpy.run_path(str(Path(__file__).parents[1] / "main.py"))
    app = service["app"]
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


def collect(monkeypatch, reply):
    server = Provider(monkeypatch, reply)
    original = sdk.AsyncClient.send
    observed = []

    async def send(client, request, **kwargs):
        assert not kwargs["follow_redirects"]
        assert str(request.url) == RELAY + "/chat/completions"
        assert "unwanted" not in str(request.headers.items())
        assert b"private-chat-grant" not in request.content
        observed.append((request.headers["authorization"], request.headers["x-request-id"]))
        return await original(client, request, **kwargs)

    monkeypatch.setattr(sdk.AsyncClient, "send", send)
    return observed, server.sent


def events(response):
    assert response.status_code == 200 and response.text.endswith("data: [DONE]\n\n")
    return [
        json.loads(line[6:]) for line in response.text.splitlines()
        if line.startswith("data: {")
    ]


async def test_bound_chat_requires_opt_in_and_matching_binding(origin, monkeypatch):
    async with deployment(monkeypatch, enabled=False) as client:
        assert (await client.get("/agent/v1/capabilities", headers=AUTH)).status_code == 404
        assert (await client.post("/agent/v1/chat", headers=AUTH, json=TURN)).status_code == 404
    async with deployment(monkeypatch) as client:
        assert (await client.get("/agent/v1/capabilities")).status_code == 401
        capabilities = await client.get("/agent/v1/capabilities", headers=AUTH)
        assert capabilities.json() == {"version": 1, "standalone": True}
        assert (await client.post("/agent/chat", json=TURN)).status_code == 404
        binding = (await client.post(
            PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"}
        )).json()["binding"]
        chat = {**TURN, "conversation": {}, "binding": binding}
        assert (await client.post("/agent/v1/chat", json=chat)).status_code == 401
        assert (await client.post("/agent/v1/conversation-title", json=TURN)).status_code == 401
        for extra in (
            {"repo": {"url": "private", "token": "private"}},
            {"ledger": None}, {"branch": BRANCH}, {"api_key": "private"},
            {"base_url": "https://unwanted.invalid"}, {"model": "unsupported"},
            {"uploaded_files": [{"filename": "private"}]},
            {"binding": {**binding, "branch": "other"}},
            {"binding": {**binding, "source_id": "sha256:" + "f" * 64}},
            {"binding": {**binding, "config_version": "sha256:" + "e" * 64}},
        ):
            res = await client.post("/agent/v1/chat", headers=AUTH, json={**chat, **extra})
            assert res.status_code in {409, 422}
            assert TURN["grant"] not in res.text and "unwanted" not in res.text
        title = await client.post("/agent/v1/conversation-title", headers=AUTH, json=chat)
        assert title.status_code == 422
        for extra in ({}, {"binding": {**binding, "branch": "other"}}):
            stale = await client.post(
                "/agent/v1/conversation-title", headers=AUTH, json={**TURN, **extra}
            )
            assert stale.status_code == 409
            assert TURN["grant"] not in stale.text


@pytest.mark.parametrize("transport", ["local", "ssh"])
async def test_private_grants_follow_tools_and_title_and_require_approval(
    origin, monkeypatch, caplog, request, transport,
):
    if transport == "ssh":
        request.getfixturevalue("peer")
    intercept = Mock(side_effect=AssertionError("Relay reached the tracing manager"))
    monkeypatch.setattr("agent_core.agent.get_tracing_manager", intercept)
    answers = [
        calls(("ledger_find_accounts", {"query": "Cash"})),
        calls(("ledger_open_account", {
            "account_name": "Expenses:Review", "open_date": "2026-05-01", "currency": "CNY",
        })),
        {"content": "Synthetic title"},
    ]
    observed, sent = collect(monkeypatch, lambda index, body: answers[index - 1])
    async with deployment(monkeypatch) as client:
        binding = (await client.post(
            PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"}
        )).json()["binding"]
        base = _git(origin, "rev-parse", BRANCH)
        chat = {**TURN, "conversation": {"id": "test-chat"}, "binding": binding}
        response = await client.post("/agent/v1/chat", headers=AUTH, json=chat)
        result = events(response)
        assert result[-1]["type"] == "history_snapshot"
        assert not result[-1]["trace_id"] and not result[-1]["trace_url"]
        assert TURN["grant"] not in response.text + caplog.text
        assert "unwanted" not in response.text + caplog.text
        assert sent[1]["messages"][-1]["role"] == "tool"
        [action] = [e["pending_action"] for e in result if e.get("type") == "approval_required"]
        assert action["execution_spec"]["runtime_binding"]["deployment"] == binding
        assert action["display"]["diff"] == action["display"]["review"]["diff"]
        assert "Expenses:Review" in action["display"]["diff"]
        assert _git(origin, "rev-parse", BRANCH) == base
        title = await client.post("/agent/v1/conversation-title", headers=AUTH, json={
            **TURN, "grant": "title-grant", "request_id": "title", "binding": binding,
        })
        assert title.json()["title"] == "Synthetic title"
        assert observed == [("Bearer " + TURN["grant"], TURN["request_id"])] * 2 + [
            ("Bearer title-grant", "title")
        ]
        assert "tools" not in sent[-1]
        assert "Expenses:Review" not in json.dumps(sent[-1])
        intercept.assert_not_called()
        approved = _approved(binding, {"action": action, "base_head_sha": base})
        body = approved.model_dump()
        applied = await client.post(PRIVATE, json=body, headers=AUTH)
        assert applied.json()["receipt"]["commit_sha"] == _git(origin, "rev-parse", BRANCH)
        replay = await client.post(PRIVATE, json=body, headers=AUTH)
        assert replay.json()["error"]["code"] == "CONCURRENT_REVISION"
        assert _git(origin, "rev-list", "--count", base + ".." + BRANCH) == "1"
        assert len(observed) == 3


async def test_hosted_relay_uses_explicit_target(monkeypatch, bare_ledger_repo, tmp_path):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "agent_core.services.workspace.CachedWorkspaceManager.CACHE_ROOT", str(tmp_path / "cache")
    )
    monkeypatch.setenv("AGENT_MODE", "local")
    monkeypatch.setenv("LOCAL_REPO_URL", str(bare_ledger_repo))
    async with deployment(monkeypatch, enabled=False) as client:
        info = await client.get("/agent/v1/capabilities", headers=AUTH)
        assert info.json() == {
            "version": 0, "standalone": False, "builtin_domain": "unwanted.invalid",
        }
        assert (await client.post("/agent/v1/chat", headers=AUTH, json={})).status_code == 404
    observed, sent = collect(monkeypatch, lambda *_: {"content": "Ready"})
    async with deployment(monkeypatch) as client:
        info = await client.get("/agent/v1/capabilities", headers=AUTH)
        assert info.json() == {
            "version": 1, "standalone": False, "builtin_domain": "unwanted.invalid",
        }
        chat = {
            **TURN, "conversation": {"id": "test-chat"},
            "repo": {"url": "local", "token": "ignored"},
            "ledger": {"entry_path": "data/main.beancount", "sidecar_write_dir": "data/agent_inc"},
            "messages": [{"role": "user", "content": "previous question"}],
        }
        for path in ("chat", "conversation-title"):
            blocked = await client.post(
                "/agent/v1/builtin/" + path, headers=AUTH,
                json={**chat, "api_key": "test-key", "builtin_domain": "previous.invalid"},
            )
            assert blocked.status_code == 409
        assert not observed
        response = await client.post("/agent/v1/chat", headers=AUTH, json=chat)
        assert events(response)[-1]["type"] == "history_snapshot"
        assert observed == [("Bearer " + TURN["grant"], TURN["request_id"])]
        assert "previous question" in json.dumps(sent[0])


@pytest.mark.parametrize("reply,code", [
    ({}, "MODEL_UNAVAILABLE"),
    (401, "MODEL_AUTH_FAILED"),
    (429, "MODEL_RATE_LIMITED"),
    (503, "MODEL_UNAVAILABLE"),
    (504, "MODEL_TIMEOUT"),
])
async def test_relay_failure_never_retries(reply, code, monkeypatch):
    observed, _ = collect(monkeypatch, lambda *_: reply)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(RELAY, relay_provider="openai"))
    result = [e async for e in agent.stream(
        "input", [], model=TURN["model"], api_key=TURN["grant"],
    )]
    assert result[-1]["code"] == code
    assert len(observed) == 1


async def test_concurrent_relay_targets(monkeypatch):
    observed, sent = collect(monkeypatch, lambda *_: {"content": "OK"})

    async def run(provider):
        agent = PersonalFinanceAgent(model_factory=ModelFactory(RELAY, relay_provider=provider))
        return [e async for e in agent.stream(
            "input", [], model=RELAY_MODELS[provider], api_key=provider + "-grant",
        )]

    results = await asyncio.gather(run("openai"), run("deepseek"))
    assert all(r[-1]["type"] == "history_snapshot" for r in results)
    assert len(sent) == 2
    for (auth, _), body in zip(observed, sent, strict=True):
        if auth == "Bearer deepseek-grant":
            assert body["model"] == RELAY_MODELS["deepseek"]
            assert body["thinking"] == {"type": "disabled"}
        else:
            assert auth == "Bearer openai-grant"
            assert body["model"] == RELAY_MODELS["openai"]
            assert "thinking" not in body


@pytest.mark.parametrize("address", [
    "https://external.invalid/v1", "http://srv:9000/v1", "http://srv:9011/v1?x=y",
    "http://srv:9011/v1/../../health", "http://user:token@srv:9011/v1",
])
def test_relay_rejects_non_private_addresses(monkeypatch, address):
    monkeypatch.setenv("AGENT_MODEL_RELAY_URL", address)
    with pytest.raises(ValueError):
        relay_url()

@pytest.mark.asyncio
async def test_builtin_clients_pin_recipient():
    factory = ModelFactory("https://builtin.invalid/v1")
    for title in (False, True):
        async with factory.open("gpt-4o-mini", "fixture-key", title=title) as model:
            assert model.provider is not None
            assert not model.provider.client._client.follow_redirects
