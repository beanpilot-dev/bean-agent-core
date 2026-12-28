"""Integration tests across API, orchestrator, workflow tools, and services."""

import base64
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.preflight import PreflightService
from agent_core.services.types import PreflightResult
from agent_core.services.workspace import (
    CachedWorkspaceManager,
    CacheLockTimeoutError,
    GitServiceError,
    LocalGitService,
    RepoAuthFailedError,
)
from agent_core.tests.test_runtime_contract import Provider, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat", "accounts", "stats", "actions/apply", "cache/warm"])
async def test_invalid_ledger_inputs_are_never_echoed(endpoint):
    from agent_core.main import app

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(f"/agent/{endpoint}", json={
            "user_id": "test",
            "repo": {"url": "fixture", "token": "private", "branch": "../private",
                     "github_repository_id": "private"},
            "as_of": {"untrusted": "private"},
        })
    assert response.status_code == 422
    assert response.json() == {
        "status": "error",
        "error": {"code": "INVALID_REQUEST", "message": "Invalid private ledger request"},
    }


@pytest.mark.asyncio
async def test_cloud_requires_selected_repository_on_bound_routes(monkeypatch):
    from agent_core import main

    monkeypatch.setattr(main, "_mode", "cloud")
    monkeypatch.setenv("LEDGER_RUNTIME_SECRET", "fixture")
    repo = {"url": "fixture", "token": "private"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=main.app), base_url="http://test"
    ) as client:
        for incomplete in ({}, {"branch": "main"}, {"github_repository_id": "42"}):
            body = {"user_id": "test", "repo": {**repo, **incomplete}}
            for path, extra in [
                ("accounts", {}), ("stats", {"conversation": {}}), ("cache/warm", {}),
                ("chat", {"query": "fixture", "api_key": "private"}),
            ]:
                res = await client.post(f"/agent/{path}", json={**body, **extra})
                assert res.status_code == 422 and res.json()["error"]["code"] == "INVALID_REQUEST"
        res = await client.post("/ledger/v1/execute", headers={"x-agent-core-secret": "fixture"},
                                json={"user_id": "test", "execution_id": "test", "repo": repo,
                                      "branch": "main", "operation": "preflight"})
        assert res.status_code == 422
        assert main._ledger_config(None).managed is False
        for grant in ({}, {"management_id": None}):
            res = await client.post(
                "/ledger/v1/execute", headers={"x-agent-core-secret": "fixture"},
                json={"user_id": "test", "execution_id": "test",
                      "repo": {**repo, "github_repository_id": "42"},
                      "branch": "main", "operation": "prepare_change_set", "ledger": grant},
            )
            assert res.json()["error"]["code"] == "WRITE_DISABLED"
        res = await client.post("/agent/run", json={
            "repo_url": "fixture", "token": "private", "query": "fixture",
        })
        assert res.status_code == 422 and res.json()["error"]["code"] == "INVALID_REQUEST"


@pytest.mark.asyncio
async def test_chat_attachments_are_request_scoped_and_cleanup_after_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core import main

    captured: dict[str, str] = {}

    class CapturingOrchestrator:
        async def run(self, **kwargs):
            blocks = kwargs["conversation_meta"]["attachment_blocks"]
            store = kwargs["conversation_meta"]["attachment_store"]
            assert blocks[0]["type"] == "text"
            assert "date,amount\n2026-09-01,10.00\n" in blocks[0]["text"]
            assert store._root_dir is not None and store._root_dir.is_dir()
            assert kwargs["workspace_path"] not in str(store._root_dir)
            assert kwargs["query"] == "Read the attached synthetic text."
            captured["alias"] = "attachment-0.txt"
            captured["root_dir"] = str(store._root_dir)
            yield {
                "type": "history_snapshot",
                "messages": [{"role": "assistant", "content": "Done"}],
            }

    monkeypatch.setattr(main, "_orchestrator", CapturingOrchestrator())
    response = await main.agent_chat(
        main.ChatRequest(
            repo=main.RepoInfo(
                url="ignored", token="ignored", branch="main", github_repository_id="42",
            ),
            user_id="user",
            request_id="request",
            api_key="key",
            model="scripted",
            query="Read the attached synthetic text.",
            conversation=main.ChatConversationMeta(),
            uploaded_files=[{
                "filename": "generated-upload.txt",
                "content_base64": base64.b64encode(
                    b"date,amount\n2026-09-01,10.00\n"
                ).decode(),
            }],
        )
    )
    chunks = [
        chunk.decode() if isinstance(chunk, bytes) else chunk
        async for chunk in response.body_iterator
    ]
    body = "".join(chunks)

    assert response.status_code == 200
    assert captured["alias"] == "attachment-0.txt"
    assert not Path(captured["root_dir"]).exists()
    assert "date,amount" not in body


@pytest.mark.asyncio
async def test_chat_attachment_store_cleans_up_on_stream_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core import main

    captured: dict[str, Path] = {}

    class FailingOrchestrator:
        async def run(self, **kwargs):
            store = kwargs["conversation_meta"]["attachment_store"]
            assert store._root_dir is not None and store._root_dir.is_dir()
            captured["root_dir"] = store._root_dir
            raise RuntimeError("boom during stream")
            yield {}

    monkeypatch.setattr(main, "_orchestrator", FailingOrchestrator())
    response = await main.agent_chat(
        main.ChatRequest(
            repo=main.RepoInfo(
                url="ignored", token="ignored", branch="main", github_repository_id="42",
            ),
            user_id="user",
            request_id="request",
            api_key="key",
            model="scripted",
            query="Read the CSV.",
            conversation=main.ChatConversationMeta(),
            uploaded_files=[{
                "filename": "statement.csv",
                "content_base64": base64.b64encode(b"date,amount\n2026-09-01,10.00\n").decode(),
            }],
        )
    )
    chunks = [
        chunk.decode() if isinstance(chunk, bytes) else chunk
        async for chunk in response.body_iterator
    ]
    body = "".join(chunks)

    assert response.status_code == 200
    assert '"code": "INTERNAL_ERROR"' in body
    assert not captured["root_dir"].exists()


@pytest.mark.asyncio
async def test_chat_rejects_invalid_attachment_before_streaming() -> None:
    from agent_core import main

    response = await main.agent_chat(
        main.ChatRequest(
            repo=main.RepoInfo(
                url="ignored", token="ignored", branch="main", github_repository_id="42",
            ),
            user_id="user",
            request_id="request",
            api_key="key",
            model="scripted",
            query="Read the attached file.",
            uploaded_files=[{"filename": "bad.csv", "content_base64": "***"}],
        )
    )

    assert response.status_code == 400
    assert b"Uploaded file could not be processed" in response.body


@pytest.fixture(autouse=True)
def safe_main_import_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    monkeypatch.setenv("LOCAL_REPO_URL", str(tmp_path))


@pytest.mark.asyncio
async def test_conversation_title_endpoint_is_lightweight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core import main

    async def fake_generate_title(query: str, api_key: str, model: str) -> str:
        assert query == "Record lunch with the team"
        assert api_key == "key"
        assert model == "gpt-4o"
        return "Team lunch"

    def fail_orchestrator(*_args, **_kwargs):
        raise AssertionError("title endpoint must not use ledger orchestration")

    monkeypatch.setattr(main, "generate_conversation_title", fake_generate_title)
    monkeypatch.setattr(main._orchestrator, "run", fail_orchestrator)

    response = await main.agent_conversation_title(
        main.ConversationTitleRequest(
            user_id="user",
            request_id="request",
            api_key="key",
            model="gpt-4o",
            query="Record lunch with the team",
        )
    )

    assert response["status"] == "ok"
    assert response["title"] == "Team lunch"


@pytest.mark.asyncio
async def test_full_api_service_workflow_tool_response_flow(
    tmp_path: Path, bare_ledger_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_core import main
    from agent_core.tests.test_standalone_runtime import _git

    _git(bare_ledger_repo, "branch", "books/live", "HEAD")
    git = LocalGitService(str(bare_ledger_repo))
    cache = CachedWorkspaceManager(git, ttl_seconds=-1)
    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    def balance(n, body):
        if n == 1:
            assert "2040-03-01" in json.dumps(body["messages"])
            return calls(("ledger_accounts", {"query": "Cash"}))
        if n == 2:
            lookup = json.loads(body["messages"][-1]["content"])
            assert lookup["as_of"] == "2040-03-01" and lookup["branch"] == "books/live"
            return calls(("ledger_inventory", {"account": "Assets:Cash"}))
        result = json.loads(body["messages"][-1]["content"])
        assert result["status"] == "ok" and result["account"] == "Assets:Cash"
        return {"content": f"Assets:Cash balance is {result['units']}"}

    Provider(monkeypatch, balance)
    monkeypatch.setattr(
        main,
        "_orchestrator",
        AgentOrchestrator(PersonalFinanceAgent(), cache, git),
    )
    response = await main.agent_chat(
        main.ChatRequest.model_validate({
            "repo": {"url": "ignored", "token": "ignored", "branch": "books/live",
                     "github_repository_id": "42"},
            "as_of": "2040-03-01", "user_id": "user", "request_id": "request",
            "agent_run_id": "run_test", "api_key": "key", "model": "scripted",
            "query": "What is my cash balance?",
        })
    )
    chunks = [
        chunk.decode() if isinstance(chunk, bytes) else chunk
        async for chunk in response.body_iterator
    ]
    body = "".join(chunks)
    data_lines = [
        line.removeprefix("data: ").strip()
        for line in body.splitlines()
        if line.startswith("data: ") and line.strip() != "data: [DONE]"
    ]

    assert "Assets:Cash balance is" in body
    assert "CNY" in body
    assert '"type": "activity"' in body
    assert '"run_id": "run_test"' in body
    assert "history_snapshot" in body
    assert json.loads(data_lines[-1])["type"] == "history_snapshot"


def test_chat_rejects_non_calendar_dates_and_ambiguous_branches():
    from pydantic import ValidationError

    from agent_core import main

    repo = {"url": "ignored", "token": "ignored", "branch": "main", "github_repository_id": "42"}
    request = {"repo": repo, "user_id": "test", "query": "hello", "api_key": "test"}
    for day in ("2026-02-29", "2026-01-01T00:00:00Z", "20260101", 0):
        with pytest.raises(ValidationError):
            main.ChatRequest.model_validate({**request, "as_of": day})
    for branch in ("", "HEAD", "refs/heads/main", "--help", "bad..ref", "books/.x", "x.lock"):
        with pytest.raises(ValidationError):
            main.RepoInfo.model_validate({**repo, "branch": branch})


@pytest.mark.asyncio
async def test_stats_and_accounts_run_through_services(
    tmp_path: Path, bare_ledger_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = LocalGitService(str(bare_ledger_repo))
    cache = CachedWorkspaceManager(git, ttl_seconds=-1)
    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    orchestrator = AgentOrchestrator(
        Mock(), cache, git, workspace_factory=lambda prefix: str(tmp_path / f"{prefix}test")
    )

    stats = await orchestrator.run_stats(
        repo_url="ignored",
        token=None,
        user_id="user",
        request_id="stats",
        tag="#trip",
    )
    accounts = await orchestrator.run_accounts(
        repo_url="ignored",
        token=None,
        user_id="user",
        request_id="accounts",
    )

    assert stats["status"] == "ok"
    assert stats["rows"] == []
    assert accounts["status"] == "ok"
    assert "Assets:Cash" in accounts["accounts"]
    assert not (tmp_path / "bean_stats_test").exists()
    assert not (tmp_path / "bean_accounts_test").exists()


@pytest.mark.asyncio
async def test_cache_warmup_copies_preflights_and_cleans_temp_workspace(
    tmp_path: Path, bare_ledger_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = LocalGitService(str(bare_ledger_repo))
    cache = CachedWorkspaceManager(git, ttl_seconds=-1)
    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    snapshot = tmp_path / "bean_warmup_test"
    orchestrator = AgentOrchestrator(
        Mock(), cache, git, workspace_factory=lambda _prefix: str(snapshot)
    )

    result = await orchestrator.run_cache_warmup(
        repo_url="ignored",
        token=None,
        user_id="user",
        request_id="warm",
    )

    assert result["status"] == "ok"
    assert result["cache_state"] == "ready"
    assert result["preflight_status"] == "ok"
    assert not snapshot.exists()


@pytest.mark.asyncio
async def test_cache_warmup_setup_required_is_safe_and_cleans_temp_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repo"
    data = workspace / "data"
    data.mkdir(parents=True)
    (data / "main.beancount").write_text('option "title" "Missing sidecar"\n')
    subprocess.run(["git", "init", str(workspace)], check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "data"], cwd=workspace, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "missing sidecar"],
        cwd=workspace,
        check=True,
        capture_output=True,
    )
    git = LocalGitService(str(workspace))
    cache = CachedWorkspaceManager(git, ttl_seconds=-1)
    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    snapshot = tmp_path / "bean_warmup_setup_required"
    orchestrator = AgentOrchestrator(
        Mock(), cache, git, workspace_factory=lambda _prefix: str(snapshot)
    )

    result = await orchestrator.run_cache_warmup(
        repo_url="ignored",
        token=None,
        user_id="user",
        request_id="warm",
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "SETUP_REQUIRED"
    assert result["error"]["message"] == "Workspace ledger setup is incomplete"
    assert result["preflight_status"] == "setup_required"
    assert not snapshot.exists()


@pytest.mark.asyncio
async def test_cache_warmup_maps_preflight_error_without_raw_output(
    tmp_path: Path, bare_ledger_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git = LocalGitService(str(bare_ledger_repo))
    cache = CachedWorkspaceManager(git, ttl_seconds=-1)
    monkeypatch.setattr(cache, "CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(
        PreflightService,
        "validate",
        Mock(return_value=PreflightResult(status="ERROR", errors="secret bean output")),
    )
    orchestrator = AgentOrchestrator(Mock(), cache, git)

    result = await orchestrator.run_cache_warmup(
        repo_url="ignored",
        token=None,
        user_id="user",
        request_id="warm",
    )

    assert result["status"] == "error"
    assert result["preflight_status"] == "error"
    assert result["error"] == {
        "code": "PREFLIGHT_FAILED",
        "message": "Ledger preflight failed",
    }


@pytest.mark.asyncio
async def test_cache_warmup_maps_auth_failure_without_raw_error() -> None:
    git = Mock()
    git.validate_request_credentials.side_effect = RepoAuthFailedError("secret git stderr")
    orchestrator = AgentOrchestrator(Mock(), Mock(), git)

    result = await orchestrator.run_cache_warmup(
        repo_url="https://example.com/private.git",
        token="token",
        user_id="user",
        request_id="warm",
    )

    assert result["status"] == "error"
    assert result["error"] == {
        "code": "REPO_AUTH_FAILED",
        "message": "Repository authorization failed",
    }


@pytest.mark.asyncio
async def test_cache_warmup_maps_cache_lock_timeout() -> None:
    git = Mock()
    git.validate_request_credentials.return_value = None
    cache = Mock()
    cache.acquire_and_copy.side_effect = CacheLockTimeoutError("secret cache path")
    orchestrator = AgentOrchestrator(Mock(), cache, git)

    result = await orchestrator.run_cache_warmup(
        repo_url="repo",
        token=None,
        user_id="user",
        request_id="warm",
    )

    assert result["status"] == "error"
    assert result["cache_state"] == "busy"
    assert result["error"] == {
        "code": "CACHE_BUSY",
        "message": "Workspace cache is busy",
    }


@pytest.mark.asyncio
async def test_cache_warmup_maps_git_failure_without_raw_error() -> None:
    git = Mock()
    git.validate_request_credentials.return_value = None
    cache = Mock()
    cache.acquire_and_copy.side_effect = GitServiceError("secret git stderr")
    orchestrator = AgentOrchestrator(Mock(), cache, git)

    result = await orchestrator.run_cache_warmup(
        repo_url="repo",
        token=None,
        user_id="user",
        request_id="warm",
    )

    assert result["status"] == "error"
    assert result["error"] == {
        "code": "REPO_UNREACHABLE",
        "message": "Repository is unreachable",
    }


@pytest.mark.asyncio
async def test_stats_and_accounts_json_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core import main

    monkeypatch.setattr(
        main._orchestrator,
        "run_stats",
        AsyncMock(return_value={"status": "ok", "rows": [{"account": "Expenses:Food"}]}),
    )
    monkeypatch.setattr(
        main._orchestrator,
        "run_accounts",
        AsyncMock(
            return_value={
                "status": "ok",
                "accounts": ["Assets:Cash"],
                "raw_accounts": ["2020-01-01 open Assets:Cash CNY"],
            }
        ),
    )
    monkeypatch.setattr(
        main._orchestrator,
        "run_cache_warmup",
        AsyncMock(
            return_value={
                "status": "ok",
                "cache_state": "ready",
                "preflight_status": "ok",
                "request_id": "request",
            }
        ),
    )
    common = {
        "repo": {"url": "ignored", "token": "ignored", "branch": "main",
                 "github_repository_id": "42"},
        "user_id": "user",
        "request_id": "request",
        "ledger": {
            "management_id": "a" * 32,
            "entry_path": "books/root.beancount",
            "sidecar_main_path": "books/agent_sidecar/main.beancount",
            "sidecar_write_dir": "books/agent_sidecar",
        },
    }

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        stats = await client.post(
            "/agent/stats",
            json={**common, "conversation": {"tag": "#trip"}},
        )
        accounts = await client.post("/agent/accounts", json=common)
        warmup = await client.post("/agent/cache/warm", json=common)

    assert stats.status_code == 200
    assert stats.json()["rows"] == [{"account": "Expenses:Food"}]
    assert accounts.status_code == 200
    assert accounts.json()["accounts"] == ["Assets:Cash"]
    assert warmup.status_code == 200
    assert warmup.json()["cache_state"] == "ready"
    stats_config = main._orchestrator.run_stats.call_args.kwargs["ledger_config"]
    accounts_config = main._orchestrator.run_accounts.call_args.kwargs["ledger_config"]
    warmup_config = main._orchestrator.run_cache_warmup.call_args.kwargs["ledger_config"]
    assert stats_config.entry_path == "books/root.beancount"
    assert accounts_config.sidecar_write_dir == "books/agent_sidecar"
    assert warmup_config.entry_path == "books/root.beancount"


@pytest.mark.asyncio
async def test_onboarding_confirm_accepts_empty_expected_head_for_clean_repo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core import main

    monkeypatch.setattr(
        main._orchestrator,
        "run_onboarding_setup_confirm",
        AsyncMock(
            return_value={
                "status": "success",
                "operation": "initialize_ledger",
                "head_sha": "new-head",
                "entry_path": "data/main.beancount",
                "sidecar_main_path": "data/agent_inc/main.beancount",
                "sidecar_write_dir": "data/agent_inc",
            }
        ),
    )

    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/agent/onboarding/setup/confirm",
            json={
                "repo": {
                    "url": "ignored", "token": "ignored",
                    "branch": "main", "github_repository_id": "123",
                },
                "user_id": "user",
                "request_id": "request",
                "operation": "initialize_ledger",
                "approved_digest": "1" * 64,
                "entry_path": "data/main.beancount",
                "sidecar_main_path": "data/agent_inc/main.beancount",
                "sidecar_write_dir": "data/agent_inc",
                "expected_head_sha": "",
            },
        )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    main._orchestrator.run_onboarding_setup_confirm.assert_awaited_once()
    assert (
        main._orchestrator.run_onboarding_setup_confirm.call_args.kwargs[
            "expected_head_sha"
        ]
        == ""
    )
