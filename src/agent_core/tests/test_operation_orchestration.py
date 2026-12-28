"""Parity tests for focused operation orchestration."""

from inspect import Parameter, iscoroutinefunction, signature
from pathlib import Path
from unittest.mock import Mock, call

import pytest

from agent_core.services.onboarding import SetupOperation
from agent_core.services.operations.cache import CacheWarmupOperationHandler
from agent_core.services.operations.chat import ChatOperationHandler
from agent_core.services.operations.ledger_reads import LedgerReadOperationHandler
from agent_core.services.operations.lifecycle import (
    PreflightMode,
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspaceSetupRequiredError,
)
from agent_core.services.operations.onboarding import OnboardingOperationHandler
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.types import LedgerConfig, PreflightResult
from agent_core.services.workspace import (
    CacheLockTimeoutError,
    RepoAuthFailedError,
)


def _lifecycle(
    tmp_path: Path,
    *,
    cache: Mock | None = None,
    git: Mock | None = None,
) -> tuple[RequestWorkspaceLifecycle, Mock, Mock, Path]:
    cache = cache or Mock()
    git = git or Mock()
    workspace = tmp_path / "request"
    lifecycle = RequestWorkspaceLifecycle(
        cache,
        git,
        workspace_factory=lambda _prefix: str(workspace),
    )
    return lifecycle, cache, git, workspace


def test_request_workspace_lifecycle_cleans_successful_workspace(tmp_path: Path) -> None:
    lifecycle, cache, git, workspace = _lifecycle(tmp_path)

    with lifecycle.open(
        repo_url="repo",
        token="token",
        user_id="user",
        prefix="request_",
    ) as prepared:
        assert prepared.path == str(workspace)

    git.validate_request_credentials.assert_called_once_with("repo", "token")
    cache.acquire_and_copy.assert_called_once_with(
        "user", "repo", "token", str(workspace), None, github_repository_id=None,
        read_recent=False, admitted_at=None
    )
    git.destroy.assert_called_once_with(str(workspace))


def test_request_workspace_lifecycle_maps_and_cleans_setup_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core.services.operations import lifecycle as lifecycle_module

    lifecycle, _, git, workspace = _lifecycle(tmp_path)
    monkeypatch.setattr(
        lifecycle_module.PreflightService,
        "validate",
        Mock(side_effect=lifecycle_module.SetupRequiredError("setup required")),
    )

    with pytest.raises(WorkspaceSetupRequiredError, match="setup required"):
        with lifecycle.open(
            repo_url="repo",
            token="token",
            user_id="user",
            prefix="request_",
            preflight_mode=PreflightMode.VALIDATE,
        ):
            pytest.fail("setup-required workspace must not reach the operation")

    git.destroy.assert_called_once_with(str(workspace))


def test_request_workspace_lifecycle_maps_auth_and_cache_failures(tmp_path: Path) -> None:
    auth_git = Mock()
    auth_git.validate_request_credentials.side_effect = RepoAuthFailedError("auth failed")
    auth_lifecycle, _, _, _ = _lifecycle(tmp_path, git=auth_git)

    with pytest.raises(WorkspaceGitError) as auth_error:
        with auth_lifecycle.open(
            repo_url="repo",
            token="token",
            user_id="user",
            prefix="request_",
        ):
            pytest.fail("auth failure must not reach the operation")
    assert auth_error.value.code == "REPO_AUTH_FAILED"

    busy_cache = Mock()
    busy_cache.acquire_and_copy.side_effect = CacheLockTimeoutError("cache busy")
    busy_lifecycle, _, _, _ = _lifecycle(tmp_path, cache=busy_cache)
    with pytest.raises(WorkspaceCacheBusyError, match="cache busy"):
        with busy_lifecycle.open(
            repo_url="repo",
            token="token",
            user_id="user",
            prefix="request_",
        ):
            pytest.fail("cache failure must not reach the operation")


@pytest.mark.asyncio
async def test_chat_handler_preserves_stream_event_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core.services.operations import lifecycle as lifecycle_module

    lifecycle, _, git, workspace = _lifecycle(tmp_path)
    monkeypatch.setattr(
        lifecycle_module.PreflightService,
        "validate",
        Mock(return_value=PreflightResult(status="CLEAN", accounts=["Assets:Cash"])),
    )
    agent = Mock()

    async def stream(**_kwargs):
        yield {
            "is_task_complete": True,
            "require_user_input": False,
            "content": "done",
        }
        yield {"type": "history_snapshot", "messages": []}

    agent.stream = stream
    handler = ChatOperationHandler(agent, lifecycle)

    chunks = [
        chunk
        async for chunk in handler.run(
            workspace_path=str(workspace),
            repo_url="repo",
            token="token",
            agent_run_id="run",
            user_id="user",
            request_id="request",
            api_key="key",
            model="model",
            query="query",
            conversation_meta={},
            messages=[],
        )
    ]

    milestones = [
        (chunk.get("type"), chunk.get("category"), chunk.get("state"))
        for chunk in chunks
    ]
    assert milestones[:7] == [
        ("activity", "run", "started"),
        ("activity", "git", "started"),
        ("processing_state", None, "syncing_workspace"),
        ("activity", "git", "completed"),
        ("activity", "validation", "started"),
        ("processing_state", None, "validating_ledger"),
        ("activity", "validation", "completed"),
    ]
    assert chunks[-1]["type"] == "history_snapshot"
    git.destroy.assert_called_once_with(str(workspace))


@pytest.mark.asyncio
async def test_read_and_warmup_handlers_preserve_failure_envelopes(tmp_path: Path) -> None:
    auth_git = Mock()
    auth_git.validate_request_credentials.side_effect = RepoAuthFailedError("secret")
    auth_lifecycle, _, _, _ = _lifecycle(tmp_path, git=auth_git)
    reads = LedgerReadOperationHandler(auth_lifecycle)

    stats = await reads.run_stats(
        repo_url="repo",
        token="token",
        user_id="user",
        request_id="request",
        tag="#trip",
    )
    assert stats == {
        "status": "error",
        "error": {"code": "REPO_AUTH_FAILED", "message": "Repository authorization failed"},
    }
    accounts = await reads.run_accounts(
        repo_url="repo", token="token", user_id="user", request_id="request",
    )
    assert accounts == stats

    busy_cache = Mock()
    busy_cache.acquire_and_copy.side_effect = CacheLockTimeoutError("secret cache path")
    busy_lifecycle, _, _, _ = _lifecycle(tmp_path, cache=busy_cache)
    busy_read = await LedgerReadOperationHandler(busy_lifecycle).run_accounts(
        repo_url="repo", token="token", user_id="user", request_id="request",
    )
    assert busy_read["error"]["message"] == "Workspace cache is busy"
    warmup = await CacheWarmupOperationHandler(busy_lifecycle).run(
        repo_url="repo",
        token="token",
        user_id="user",
        request_id="request",
    )
    assert warmup["cache_state"] == "busy"
    assert warmup["preflight_status"] == "not_run"
    assert warmup["error"] == {
        "code": "CACHE_BUSY",
        "message": "Workspace cache is busy",
    }


@pytest.mark.asyncio
async def test_onboarding_discovery_skips_runtime_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent_core.services.operations import onboarding as onboarding_module

    lifecycle, _, git, _ = _lifecycle(tmp_path)
    discover = Mock(return_value={"status": "ok", "discovery_status": "clean_repo"})
    monkeypatch.setattr(onboarding_module.OnboardingService, "discover", discover)
    handler = OnboardingOperationHandler(lifecycle, git)

    result = await handler.run_discovery(
        repo_url="repo",
        token="token",
        user_id="user",
        request_id="request",
        entry_path=None,
        expected_head_sha=None,
    )

    assert result == {"status": "ok", "discovery_status": "clean_repo"}
    discover.assert_called_once()


@pytest.mark.parametrize("fail", [False, True])
def test_publication_invalidates_before_and_after_even_with_renamed_prefix(
    tmp_path: Path, fail: bool
) -> None:
    lifecycle, cache, git, workspace = _lifecycle(tmp_path)
    invalidation = call("user", "repo", "token", "topic", github_repository_id="123")

    def run() -> None:
        with lifecycle.open(
            repo_url="repo", token="token", user_id="user",
            prefix="renamed_", branch="topic", github_repository_id="123", publish=True,
        ):
            assert cache.invalidate.call_args_list == [invalidation]
            assert cache.acquire_and_copy.call_args.kwargs["read_recent"] is False
            assert cache.acquire_and_copy.call_args.kwargs["github_repository_id"] == "123"
            if fail:
                raise RuntimeError("publish failed")

    if fail:
        with pytest.raises(RuntimeError, match="publish failed"):
            run()
    else:
        run()
    assert cache.invalidate.call_args_list == [invalidation, invalidation]
    git.destroy.assert_called_once_with(str(workspace))


def test_read_freshness_is_independent_of_workspace_prefix(tmp_path: Path) -> None:
    lifecycle, cache, _, _ = _lifecycle(tmp_path)
    with lifecycle.open(
        repo_url="repo", token="token", user_id="user",
        prefix="bean_apply_read_", read_recent=True, admitted_at=10.0,
    ):
        assert cache.acquire_and_copy.call_args.kwargs == {
            "read_recent": True, "admitted_at": 10.0, "github_repository_id": None
        }
    cache.invalidate.assert_not_called()


def test_publication_rejects_recent_read_mode(tmp_path: Path) -> None:
    lifecycle, cache, _, _ = _lifecycle(tmp_path)
    with pytest.raises(ValueError, match="fresh workspace"):
        with lifecycle.open(
            repo_url="repo", token="token", user_id="user",
            prefix="any_", publish=True, read_recent=True,
        ):
            pytest.fail("a publication must never be served a cached read")
    cache.acquire_and_copy.assert_not_called()


@pytest.mark.asyncio
async def test_onboarding_invalidates_only_when_confirmed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agent_core.services.operations import onboarding as onboarding_module

    lifecycle, cache, git, _ = _lifecycle(tmp_path)
    handler = OnboardingOperationHandler(lifecycle, git)
    monkeypatch.setattr(onboarding_module.OnboardingService, "preview_setup", Mock())
    monkeypatch.setattr(onboarding_module.OnboardingService, "confirm_setup", Mock())

    await handler.run_setup_preview(
        repo_url="repo",
        token="token",
        user_id="user",
        request_id="request",
        operation="initialize_ledger",
        entry_path=None,
        sidecar_main_path=None,
        sidecar_write_dir=None,
    )
    cache.invalidate.assert_not_called()
    await handler.run_setup_confirm(
        expected_head_sha="base",
        repo_url="repo",
        token="token",
        user_id="user",
        request_id="request",
        operation="initialize_ledger",
        entry_path=None,
        sidecar_main_path=None,
        sidecar_write_dir=None,
    )
    assert cache.invalidate.call_args_list == [
        call("user", "repo", "token", None, github_repository_id=None)
    ] * 2


def test_non_chat_entry_points_keep_keyword_only_contracts() -> None:
    host = AgentOrchestrator(Mock(), Mock(), Mock())
    source = {"repo_url": str, "token": str | None}
    common = {"user_id": str, "request_id": str | None}
    config = {"ledger_config": LedgerConfig | None}
    paths = {
        "entry_path": str | None,
        "sidecar_main_path": str | None,
        "sidecar_write_dir": str | None,
    }
    settings = {"ledger_title": str | None, "operating_currency": str | None}
    optional = {
        *config, *settings, "approved_digest", "approval_proof", "branch", "github_repository_id",
    }
    for method, specific in (
        (host.run_accounts, config),
        (host.run_cache_warmup, config),
        (host.run_stats, {"tag": str, **config}),
        (
            host.run_apply_pending_action,
            {"pending_action": dict, **config, "approval_proof": dict | None},
        ),
        (
            host.run_onboarding_discovery,
            {"entry_path": str | None, "expected_head_sha": str | None},
        ),
        (host.run_onboarding_setup_preview, {"operation": SetupOperation, **paths, **settings}),
        (
            host.run_onboarding_setup_confirm,
            {"operation": SetupOperation, "expected_head_sha": str,
             "approved_digest": str | None, **paths, **settings},
        ),
    ):
        assert iscoroutinefunction(method)
        public = signature(method)
        assert public.return_annotation is dict
        branch = {"branch": str | None, "github_repository_id": str | None}
        expected = {**source, **branch, **common, **specific}
        assert list(public.parameters) == list(expected)
        for name, parameter in public.parameters.items():
            assert parameter.kind is Parameter.KEYWORD_ONLY
            assert parameter.annotation == expected[name]
            assert parameter.default is (None if name in optional else Parameter.empty)


@pytest.mark.asyncio
async def test_stats_use_ledger_expense_root_and_exact_tag(tmp_path: Path) -> None:
    lifecycle, _, _, workspace = _lifecycle(tmp_path)
    (workspace / "data").mkdir(parents=True)
    (workspace / "data/main.beancount").write_text(
        'option "name_expenses" "Costs"\n'
        "2025-01-01 open Costs:Food USD\n"
        "2025-01-01 open Assets:Cash USD\n"
        '2025-01-02 * "Fixture" #trip\n  Costs:Food  5 USD\n  Assets:Cash -5 USD\n'
        '2025-01-03 * "trip" #trips\n  Costs:Food  7 USD\n  Assets:Cash -7 USD\n'
    )
    result = await LedgerReadOperationHandler(lifecycle).run_stats(
        repo_url="repo", token=None, user_id="test", request_id="read", tag="#trip",
    )
    assert result["status"] == "ok"
    assert result["rows"] == [{"account": "Costs:Food", "total": "5 USD"}]
