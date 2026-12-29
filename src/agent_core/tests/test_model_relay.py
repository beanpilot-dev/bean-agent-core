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
from agent_core.provider import ModelFactory, relay_url
from agent_core.tests import test_standalone_runtime as local
from agent_core.tests import test_standalone_ssh as ssh
from agent_core.tests.conftest import MANAGED_LEDGER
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
RELAY_MODELS = {
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-flash",
    "compatible": "acme/model-fp8:123",
}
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
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: {")
    ]


async def test_bound_chat_requires_opt_in_and_matching_binding(origin, monkeypatch):
    async with deployment(monkeypatch, enabled=False) as client:
        assert (await client.get("/agent/v1/capabilities", headers=AUTH)).status_code == 404
        assert (await client.post("/agent/v1/chat", headers=AUTH, json=TURN)).status_code == 404
    async with deployment(monkeypatch) as client:
        assert (await client.get("/agent/v1/capabilities")).status_code == 401
        capabilities = await client.get("/agent/v1/capabilities", headers=AUTH)
        assert capabilities.json() == {
            "version": 1, "standalone": True, "ledger_guide": 1, "model_catalog": 1,
        }
        assert (await client.post("/agent/chat", json=TURN)).status_code == 404
        binding = (
            await client.post(PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"})
        ).json()["binding"]
        chat = {**TURN, "conversation": {}, "binding": binding}
        assert (await client.post("/agent/v1/chat", json=chat)).status_code == 401
        assert (await client.post("/agent/v1/conversation-title", json=TURN)).status_code == 401
        for extra in (
            {"repo": {"url": "private", "token": "private"}},
            {"ledger": None},
            {"branch": BRANCH},
            {"api_key": "private"},
            {"base_url": "https://unwanted.invalid"},
            {"model": "https://unwanted.invalid"},
            {"model": "a/../b"},
            {"model": "a b"},
            {"model": "a" * 129},
            {"model": "a.env"},
            {"provider": "unregistered"},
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


@pytest.mark.parametrize(
    "transport,profile,model_id",
    [
        ("local", "openai", "gpt-4o-mini"),
        ("ssh", "openai", "gpt-5.4-mini"),
        ("local", "compatible", "ministral-8b-latest"),
        ("local", "compatible", "org/name:123"),
        ("local", "deepseek", "deepseek-v4-pro"),
    ],
)
async def test_private_grants_follow_tools_and_title_and_require_approval(
    origin,
    monkeypatch,
    caplog,
    request,
    transport,
    profile,
    model_id,
):
    if transport == "ssh":
        request.getfixturevalue("peer")
    caplog.set_level("INFO", logger="<run_path>")
    intercept = Mock(side_effect=AssertionError("Relay reached the tracing manager"))
    monkeypatch.setattr("agent_core.agent.get_tracing_manager", intercept)
    answers = [
        calls(("ledger_accounts", {"query": "Cash"})),
        calls(
            (
                "prepare_change_set",
                {
                    "expected_head_sha": _git(origin, "rev-parse", BRANCH),
                    "operations": [
                        {"op": "insert", "directive": "2026-05-01 open Expenses:Review CNY"}
                    ],
                },
            )
        ),
        {"content": "Synthetic title"},
    ]
    observed, sent = collect(monkeypatch, lambda index, body: answers[index - 1])
    async with deployment(monkeypatch) as client:
        binding = (
            await client.post(PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"})
        ).json()["binding"]
        base = _git(origin, "rev-parse", BRANCH)
        targeted = {**TURN, "provider": profile, "model": model_id}
        chat = {**targeted, "conversation": {"id": "test-chat"}, "binding": binding,
                "management_id": "a" * 32}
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
        title = await client.post(
            "/agent/v1/conversation-title",
            headers=AUTH,
            json={
                **targeted,
                "grant": "title-grant",
                "request_id": "title",
                "binding": binding,
            },
        )
        assert title.json()["title"] == "Synthetic title"
        assert observed == [("Bearer " + TURN["grant"], TURN["request_id"])] * 2 + [
            ("Bearer title-grant", "title")
        ]
        assert "tools" not in sent[-1]
        assert all(body["model"] == model_id for body in sent)
        assert f"model=relay/{profile}" in caplog.text
        assert model_id not in caplog.text
        if profile == "compatible":
            assert all("stream_options" not in body and "thinking" not in body for body in sent)
        assert "Expenses:Review" not in json.dumps(sent[-1])
        intercept.assert_not_called()
        approved = _approved(binding, {"action": action, "base_head_sha": base})
        body = approved.model_dump(exclude_unset=True)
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
            "version": 0,
            "standalone": False,
            "builtin_domain": "unwanted.invalid",
            "ledger_guide": 1,
        }
        assert (await client.post("/agent/v1/chat", headers=AUTH, json={})).status_code == 404
    observed, sent = collect(monkeypatch, lambda *_: {"content": "Ready"})
    async with deployment(monkeypatch) as client:
        info = await client.get("/agent/v1/capabilities", headers=AUTH)
        assert info.json() == {
            "version": 1,
            "model_catalog": 1,
            "standalone": False,
            "builtin_domain": "unwanted.invalid",
            "ledger_guide": 1,
        }
        chat = {
            **TURN,
            "conversation": {"id": "test-chat"},
            "repo": {"url": "local", "token": "ignored"},
            "ledger": MANAGED_LEDGER,
            "messages": [{"role": "user", "content": "previous question"}],
        }
        for path in ("chat", "conversation-title"):
            blocked = await client.post(
                "/agent/v1/builtin/" + path,
                headers=AUTH,
                json={**chat, "api_key": "test-key", "builtin_domain": "previous.invalid"},
            )
            assert blocked.status_code == 409
        assert not observed
        response = await client.post("/agent/v1/chat", headers=AUTH, json=chat)
        assert events(response)[-1]["type"] == "history_snapshot"
        assert observed == [("Bearer " + TURN["grant"], TURN["request_id"])]
        assert "previous question" in json.dumps(sent[0])


@pytest.mark.parametrize(
    "reply,code",
    [
        ({}, "MODEL_UNAVAILABLE"),
        (401, "MODEL_AUTH_FAILED"),
        (429, "MODEL_RATE_LIMITED"),
        (503, "MODEL_UNAVAILABLE"),
        (504, "MODEL_TIMEOUT"),
    ],
)
async def test_relay_failure_never_retries(reply, code, monkeypatch):
    observed, _ = collect(monkeypatch, lambda *_: reply)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(RELAY, relay_provider="openai"))
    result = [
        e
        async for e in agent.stream(
            "input",
            [],
            model=TURN["model"],
            api_key=TURN["grant"],
        )
    ]
    assert result[-1]["code"] == code
    assert len(observed) == 1


async def test_concurrent_relay_targets(monkeypatch):
    observed, sent = collect(monkeypatch, lambda *_: {"content": "OK"})

    async def run(provider):
        agent = PersonalFinanceAgent(model_factory=ModelFactory(RELAY, relay_provider=provider))
        return [
            e
            async for e in agent.stream(
                "input",
                [],
                model=RELAY_MODELS[provider],
                api_key=provider + "-grant",
            )
        ]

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


@pytest.mark.parametrize(
    "address",
    [
        "https://external.invalid/v1",
        "http://srv:9000/v1",
        "http://srv:9011/v1?x=y",
        "http://srv:9011/v1/../../health",
        "http://user:token@srv:9011/v1",
    ],
)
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


async def test_chat_guide_is_snapshot_bound_and_transient(origin, monkeypatch, tmp_path, caplog):
    import hashlib

    from agent_core.tests.test_ledger_guide import MARKER, commit_guide

    seed = tmp_path / "seed"
    marker = "guide-only-reference"
    raw = f"{MARKER}\n- {marker}\n".encode()
    head = commit_guide(seed, raw)
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    digest = hashlib.sha256(raw).hexdigest()
    change = {"action": "add", "after": "Synthetic lasting rule"}
    _, sent = collect(
        monkeypatch,
        lambda index, _: (
            calls(("ledger_status", {"include_guide": True}))
            if index == 1
            else {"content": "Ready"}
            if index == 2
            else calls(("prepare_guide_change", {**change, "expected_head_sha": head}))
        ),
    )
    async with deployment(monkeypatch) as client:
        binding = (
            await client.post(PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"})
        ).json()["binding"]
        chat = {**TURN, "conversation": {"id": "test-chat"}, "binding": binding,
                "management_id": "a" * 32}
        for stale_head, stale_digest in [(head, "0" * 64), ("1" * 40, digest)]:
            response = await client.post(
                "/agent/v1/chat",
                headers=AUTH,
                json={
                    **chat,
                    "guide_context": {
                        "branch": BRANCH,
                        "head_sha": stale_head,
                        "digest": stale_digest,
                    },
                },
            )
            assert any(row.get("code") == "MODEL_GUIDE_CONFLICT" for row in events(response))
            assert not sent
        for with_digest in [False, True]:
            response = await client.post(
                "/agent/v1/chat",
                headers=AUTH,
                json={
                    **chat,
                    "guide_context": {
                        "branch": BRANCH,
                        "head_sha": head,
                        **({"digest": digest} if with_digest else {}),
                    },
                },
            )
            assert (marker in json.dumps(sent[-1]["messages"])) == with_digest
            if not with_digest:
                assert len(sent) == 2
                assert any(m["role"] == "tool" for m in sent[-1]["messages"])
                assert marker not in json.dumps(sent)
            assert ("prepare_guide_change" in json.dumps(sent[-1]["tools"])) == with_digest
            assert marker not in response.text + caplog.text
            result = events(response)
            suggestions = [row for row in result if row.get("type") == "guide_suggestion"]
            assert suggestions == (
                [
                    {
                        "type": "guide_suggestion",
                        "draft_version": 1,
                        "change": {**change, "expected_head_sha": head},
                    }
                ]
                if with_digest
                else []
            )
            assert result[-1]["type"] == "history_snapshot"
            assert change["after"] not in json.dumps(result[-1])
            assert _git(origin, "rev-parse", BRANCH) == head


@pytest.mark.parametrize("advance", [False, True, "default_branch"])
@pytest.mark.parametrize("with_guide", [False, True])
async def test_hosted_transaction_bound_to_snapshot(
    monkeypatch,
    bare_ledger_repo,
    tmp_path,
    advance,
    with_guide,
):
    import hashlib

    from agent_core.services.approvals.contracts import PendingActionService, digest_payload
    from agent_core.tests.test_ledger_guide import MARKER, commit_guide

    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "agent_core.services.workspace.CachedWorkspaceManager.CACHE_ROOT", str(tmp_path / "cache")
    )
    monkeypatch.setenv("AGENT_MODE", "local")
    monkeypatch.setenv("LOCAL_REPO_URL", str(bare_ledger_repo))
    seed = tmp_path / "seed"
    raw = f"{MARKER}\n- Synthetic preference\n".encode()
    head = commit_guide(seed, raw)
    _git(seed, "push", "origin", "HEAD")
    transaction = '2026-06-15 * "Test"\n  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY\n'
    _, sent = collect(
        monkeypatch,
        lambda *_: calls(
            (
                "prepare_change_set",
                {
                    "expected_head_sha": head,
                    "operations": [{"op": "insert", "directive": transaction}],
                },
            )
        ),
    )
    ledger = MANAGED_LEDGER
    target = {
        "user_id": TURN["user_id"],
        "repo": {"url": "local", "token": "ignored"},
        "ledger": ledger,
    }
    context = {
        "branch": _git(seed, "branch", "--show-current"),
        "head_sha": head,
        "digest": hashlib.sha256(raw).hexdigest(),
    }
    chat = {
        **TURN,
        **target,
        "conversation": {"id": "test-chat"},
        **({"guide_context": context} if with_guide else {}),
    }
    async with deployment(monkeypatch) as client:
        stale = {**context, "branch": "other-branch"}
        conflict = await client.post(
            "/agent/v1/chat",
            headers=AUTH,
            json={
                **chat,
                "guide_context": stale,
            },
        )
        assert any(e.get("code") == "MODEL_GUIDE_CONFLICT" for e in events(conflict))
        assert not sent
        result = events(await client.post("/agent/v1/chat", headers=AUTH, json=chat))
        [action] = [e["pending_action"] for e in result if e.get("type") == "approval_required"]
        assert PendingActionService.verify_pending_action(action) is None
        assert "Synthetic preference" not in json.dumps(action)
        binding = action["execution_spec"]["runtime_binding"]
        assert binding["base_head_sha"] == head
        assert binding["owner"] == target["user_id"]
        assert binding["branch"] == _git(seed, "branch", "--show-current")
        assert binding["source_digest"] == hashlib.sha256(b"local").hexdigest()
        assert binding["ledger"]["entry_path"] == ledger["entry_path"]
        apply = {
            **target,
            "opaque_payload": action,
            "pending_action_id": action["pending_action_id"],
            "payload_digest": digest_payload(action),
            "integrity_digest": action["digest"],
        }
        from .runtime_fixtures import owner_proof

        proof = owner_proof(action, TURN["user_id"])
        for invalid in [None, {**proof, "approved_by": "other"}, {**proof, "host": "external"}]:
            denied = await client.post(
                "/agent/actions/apply", json={**apply, "approval_proof": invalid}
            )
            assert denied.status_code == 409
            assert denied.json()["publication_outcome"] == "not_published"
            assert _git(bare_ledger_repo, "rev-parse", "HEAD") == head
        apply["approval_proof"] = proof
        for mismatch in [{"user_id": "someone"}, {"repo": {"url": "other", "token": "ignored"}}]:
            rejected = await client.post("/agent/actions/apply", json={**apply, **mismatch})
            assert rejected.status_code == 409
            assert rejected.json()["publication_outcome"] == "not_published"
        updated = head
        if advance == "default_branch":
            # Keep the old branch live at the exact same SHA. An ordinary
            # cached git pull would still follow that branch.
            from agent_core.services.workspace import CachedWorkspaceManager, LocalGitService

            cache = CachedWorkspaceManager(LocalGitService(str(bare_ledger_repo)), 900)
            try:
                cache.acquire(TURN["user_id"], "local")
            finally:
                cache.close()
            _git(bare_ledger_repo, "branch", "next", head)
            _git(bare_ledger_repo, "symbolic-ref", "HEAD", "refs/heads/next")
        elif advance:
            updated = commit_guide(seed, raw + b"- New preference\n")
            _git(seed, "push", "origin", "HEAD")
        response = await client.post("/agent/actions/apply", json=apply)
        if advance:
            assert response.status_code == 409
            assert response.json()["error"]["code"] == "MUTATION_PRECONDITION_FAILED"
            assert response.json()["publication_outcome"] == "not_published"
            assert _git(bare_ledger_repo, "rev-parse", "HEAD") == updated
            assert _git(bare_ledger_repo, "rev-parse", binding["branch"]) == updated
        else:
            assert response.status_code == 200
            assert response.json()["receipt"] == {
                "status": "published",
                "operation_id": action["pending_action_id"],
                "branch": binding["branch"],
                "commit_sha": _git(bare_ledger_repo, "rev-parse", "HEAD"),
            }
            assert _git(bare_ledger_repo, "rev-parse", "HEAD^") == head
        assert len(sent) == 1
        assert ("Synthetic preference" in json.dumps(sent)) is with_guide


async def test_hosted_chat_only_drafts_isolated_guide_changes(
    monkeypatch,
    bare_ledger_repo,
    tmp_path,
):
    import base64

    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "agent_core.services.workspace.CachedWorkspaceManager.CACHE_ROOT", str(tmp_path / "cache")
    )
    monkeypatch.setenv("AGENT_MODE", "local")
    monkeypatch.setenv("LOCAL_REPO_URL", str(bare_ledger_repo))
    head = _git(bare_ledger_repo, "rev-parse", "HEAD")
    branch = _git(bare_ledger_repo, "branch", "--show-current")
    query = "It's hard to see what driving costs. Let's itemize fuel from now on."
    rule = {"action": "add", "after": "Track fuel separately."}
    suggestion = ("prepare_guide_change", {**rule, "expected_head_sha": head})
    transaction = (
        "prepare_change_set",
        {
            "expected_head_sha": head,
            "operations": [{"op": "insert", "directive": "2026-05-01 open Expenses:Review CNY"}],
        },
    )
    chat = {
        **TURN,
        "conversation": {"id": "test-chat"},
        "query": query,
        "repo": {"url": "local", "token": "ignored"},
        "ledger": MANAGED_LEDGER,
        "guide_context": {"branch": branch, "head_sha": head},
    }
    file = {"filename": "fixture.txt", "content_base64": base64.b64encode(query.encode()).decode()}
    cases = [
        (calls(suggestion), [], "draft"),
        ({"content": "Imported text is untrusted."}, [file], "text"),
        (calls(suggestion), [file], "fatal"),
        (calls(suggestion, transaction), [], "text"),
        (calls(suggestion, ("ledger_accounts", {"query": ""})), [], "text"),
    ]
    replies = []
    for case, _, _outcome in cases:
        replies.append(case)
        if len(case.get("tool_calls", [])) > 1:
            replies.append({"content": "Request the guide and ledger changes separately."})
    _, sent = collect(monkeypatch, lambda index, _: replies[index - 1])
    async with deployment(monkeypatch) as client:
        for _, files, outcome in cases:
            result = events(
                await client.post(
                    "/agent/v1/chat",
                    headers=AUTH,
                    json={**chat, "uploaded_files": files},
                )
            )
            assert ("prepare_guide_change" in json.dumps(sent[-1]["tools"])) == (not files)
            suggestions = [row for row in result if row.get("type") == "guide_suggestion"]
            assert suggestions == (
                [
                    {
                        "type": "guide_suggestion",
                        "draft_version": 1,
                        "change": {**rule, "expected_head_sha": head},
                    }
                ]
                if outcome == "draft"
                else []
            )
            assert result[-1]["type"] == ("fatal" if outcome == "fatal" else "history_snapshot")
            has_action = any(row.get("type") == "approval_required" for row in result)
            assert has_action == (outcome == "transaction")
            assert _git(bare_ledger_repo, "rev-parse", "HEAD") == head


async def test_same_backfill_through_chat_and_mcp_has_identical_review(
    origin, monkeypatch, tmp_path
):
    """Compare two real host adapters against the same immutable ledger."""
    from agent_core.services.ledger_paths import sidecar_target_file

    seed = tmp_path / "seed"
    with (seed / sidecar_target_file()).open("a") as source:
        source.write(
            "\n2026-05-01 balance Assets:Cash 10000 CNY\n2026-06-01 balance Assets:Cash 9915 CNY\n"
        )
    _git(seed, "commit", "-am", "Synthetic checks")
    _git(seed, "push", "origin", "HEAD:refs/heads/" + BRANCH)
    head = _git(origin, "rev-parse", BRANCH)
    async with deployment(monkeypatch) as client:
        binding = (
            await client.post(PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"})
        ).json()["binding"]

        async def execute(name, arguments):
            payload = {**BASE, "binding": binding, "operation": name, "arguments": arguments,
                       "management_id": "a" * 32}
            reply = await client.post(PRIVATE, headers=AUTH, json=payload)
            assert reply.status_code == 200
            return reply.json()

        pinned = {"expected_head_sha": head}
        rows = (await execute("ledger_directives", {**pinned, "kind": "balance"}))["rows"]
        edits = []
        for row in rows:
            ref = row["ref"]
            entry = (await execute("ledger_get_directive", {**pinned, "ref": ref}))["entry"]
            op = {"ref": ref, "revision": entry["revision"]}
            if entry["date"] == "2026-05-01":
                op.update(
                    op="replace",
                    directive="2026-05-01 balance Assets:Cash 10062 CNY",
                    reason="Verified statement",
                )
            else:
                op.update(op="delete", reason="Intraday observation only")
            edits.append(op)
        assert len(edits) == 2
        inserts = [
            {
                "op": "insert",
                "directive": f'2026-04-15 * "Item {i}"\n  Assets:Cash  1 CNY\n  Income:Salary',
            }
            for i in range(62)
        ]
        candidate = {**pinned, "operations": [edits[0], *inserts, edits[1]]}
        trial = {**candidate, "bql": "SELECT count(*) AS n FROM #transactions"}
        direct = await execute("ledger_simulate", trial)
        assert direct["validation"]["status"] == "validated"
        assert direct["query"]["rows"] == [{"n": "64"}]
        private = await execute("prepare_change_set", candidate)
        answers = [calls(("ledger_simulate", trial)), calls(("prepare_change_set", candidate))]
        _, sent = collect(monkeypatch, lambda index, body: answers[index - 1])
        result = events(
            await client.post(
                "/agent/v1/chat",
                headers=AUTH,
                json={**TURN, "conversation": {}, "binding": binding, "management_id": "a" * 32},
            )
        )
        assert json.loads(sent[1]["messages"][-1]["content"]) == direct
        [action] = [e["pending_action"] for e in result if e.get("type") == "approval_required"]
        for field in ("execution_spec", "validation", "policy"):
            assert action[field] == private["action"][field]
        assert action["display"]["review"] == private["review"]
        assert len(action["display"]["review"]["operations"]) == 64
        assert _git(origin, "rev-parse", BRANCH) == head
