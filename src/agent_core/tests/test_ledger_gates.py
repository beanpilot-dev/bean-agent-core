"""Publication and preflight regressions with no remote service."""

import subprocess
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_core.services.beancount import Beancount
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.mutations.executor import MutationExecutor
from agent_core.services.mutations.planners import MutationPlanner
from agent_core.services.mutations.preparation import MutationPreparationService
from agent_core.services.mutations.sidecar import ensure_sidecar
from agent_core.services.onboarding.setup import OnboardingSetupService
from agent_core.services.operations.chat import ChatOperationHandler
from agent_core.services.operations.lifecycle import PreflightMode, RequestWorkspaceLifecycle
from agent_core.services.operations.pending_actions import PendingActionOperationHandler
from agent_core.services.preflight import PreflightService
from agent_core.services.types import PendingAction


def _workspace(root: Path):
    git = Mock()
    git.commit_and_push.return_value = {"ok": True, "push": "PUSHED"}
    return RequestWorkspaceLifecycle(Mock(), git, lambda _: str(root)), git


async def _chat(root, agent):
    lifecycle, git = _workspace(root)
    return [
        event
        async for event in ChatOperationHandler(agent, lifecycle).run(
            workspace_path=str(root),
            repo_url="repo",
            token=None,
            agent_run_id="r",
            user_id="u",
            request_id="request",
            api_key="dummy",
            model="scripted",
            query="test",
            conversation_meta={},
            messages=[],
        )
    ]


async def test_parse_failure_blocks_chat_and_apply(ledger_workspace: Path):
    (ledger_workspace / sidecar_target_file()).write_text("invalid-private-input")
    agent = Mock()
    chunks = await _chat(ledger_workspace, agent)
    agent.stream.assert_not_called()
    assert chunks[-1]["code"] == "PREFLIGHT_FAILED"
    assert "invalid-private-input" not in str(chunks)
    assert "agent.preflight.completed" not in str(chunks)
    lifecycle, git = _workspace(ledger_workspace)
    result = await PendingActionOperationHandler(lifecycle, git).run(
        repo_url="repo",
        token=None,
        user_id="u",
        request_id="r",
        pending_action={},
    )
    assert result["publication_outcome"] == "not_published"
    git.commit_and_push.assert_not_called()


async def test_fatal_stream_does_not_emit_completion(ledger_workspace: Path):
    async def stream(**kwargs):
        yield {"type": "fatal", "code": "INTERNAL_ERROR"}
        yield {"type": "history_snapshot", "messages": []}

    chunks = await _chat(ledger_workspace, Mock(stream=stream))
    assert chunks[-1]["type"] == "fatal"
    assert "agent.run.completed" not in str(chunks)


async def test_failed_checkpoint_still_allows_approved_repair(ledger_workspace: Path):
    target = ledger_workspace / sidecar_target_file()
    with target.open("a") as out:
        out.write("\n2026-06-01 balance Assets:Bank:Checking  5120 CNY\n")
    lifecycle, git = _workspace(ledger_workspace)
    handler = PendingActionOperationHandler(lifecycle, git)
    args = dict(repo_url="repo", token=None, user_id="u", request_id="r")
    blocked = await handler.run(**args, pending_action={"action_type": "commit_transaction"})
    assert blocked["error"]["code"] == "PREFLIGHT_FAILED"
    repair = MutationPreparationService().prepare_balance_update(
        str(ledger_workspace),
        "2026-06-01",
        "Assets:Bank:Checking",
        "CNY",
        "Equity:Opening-Balances",
    )
    assert isinstance(repair, PendingAction)
    result = await handler.run(**args, pending_action=asdict(repair))
    assert result["status"] == "APPLIED"
    git.commit_and_push.assert_called_once()
    assert Beancount.bean_check(str(ledger_workspace))[0]


@pytest.mark.parametrize("code,output", [(1, "private"), (0, ""), (0, "invalid input")])
def test_bad_format_never_reaches_publisher(ledger_workspace, monkeypatch, code, output):
    target = ledger_workspace / sidecar_target_file()
    target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
    original = target.read_bytes()
    publisher = Mock()
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess([], code, stdout=output, stderr="secret"),
    )
    _, git, reason = MutationExecutor().apply_and_publish(
        str(ledger_workspace),
        MutationPlanner.commit(
            '2026-06-15 * "Test"\n  Expenses:Food:Dining  10 CNY\n  Assets:Cash  -10 CNY',
            "test",
        ),
        "repo",
        publisher,
    )
    assert not git and reason
    if code or not output:
        assert reason == "LEDGER_FORMAT_FAILED"
    assert target.read_bytes() == original
    publisher.commit_and_push.assert_not_called()


def test_onboarding_rolls_back_formatter_error(tmp_path, monkeypatch):
    publish = Mock()
    monkeypatch.setattr(OnboardingSetupService, "commit_and_push_setup", publish)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess([], 1, stdout="", stderr="secret"),
    )
    result = OnboardingSetupService.confirm_setup(
        str(tmp_path),
        operation="initialize_ledger",
        expected_head_sha="base",
        current_head=lambda _: "base",
        repo_url="repo",
        git_service=Mock(),
        token=None,
        preview_setup=lambda *a, **kw: {
            "status": "preview",
            "entry_path": "data/main.beancount",
            "sidecar_main_path": "data/agent_inc/main.beancount",
            "include_line": 'include "agent_inc/main.beancount"',
            "changes": [{"path": "data/main.beancount"}],
        },
    )
    assert result["code"] == "LEDGER_FORMAT_FAILED"
    assert not (tmp_path / "data").exists()
    publish.assert_not_called()


@pytest.mark.parametrize("entry", ["; removed", '; include "agent_inc/main.beancount"'])
async def test_setup_lost_after_preview_is_definitely_unpublished(ledger_workspace: Path, entry):
    lifecycle, git = _workspace(ledger_workspace)
    pending = MutationPreparationService().prepare_open(
        str(ledger_workspace), "Assets:New", "CNY", "2020-01-01"
    )
    assert isinstance(pending, PendingAction)
    (ledger_workspace / "data/main.beancount").write_text(entry + "\n")
    result = await PendingActionOperationHandler(lifecycle, git).run(
        repo_url="repo", token=None, user_id="u", request_id="r", pending_action=asdict(pending),
    )
    assert result["error"]["code"] == "SETUP_REQUIRED"
    assert result["publication_outcome"] == "not_published"
    git.commit_and_push.assert_not_called()


def test_active_include_with_trailing_comment_is_recognized(ledger_workspace: Path):
    entry = ledger_workspace / "data/main.beancount"
    entry.write_text('include  "agent_inc/main.beancount" ; active\n')
    assert RequestWorkspaceLifecycle.preflight(
        str(ledger_workspace), mode=PreflightMode.CHECK_SETUP, ledger_config=None
    ).setup_ready


@pytest.mark.parametrize("pattern", ["./{month}", "20??-??.beancount"])
def test_monthly_include_preserved(ledger_workspace: Path, pattern: str):
    target = ledger_workspace / sidecar_target_file()
    main = target.parent / "main.beancount"
    expected = main.read_text().replace(target.name, pattern.format(month=target.name))
    main.write_text(expected)
    ensure_sidecar(str(ledger_workspace))
    assert main.read_text() == expected
    assert PreflightService.validate(str(ledger_workspace)).status == "CLEAN"


def test_populated_disconnected_month_stays_excluded(ledger_workspace: Path):
    target = ledger_workspace / sidecar_target_file()
    main = target.parent / "main.beancount"
    disabled = main.read_text().replace("include ", "; include ")
    main.write_text(disabled)
    report = PreflightService.validate(str(ledger_workspace))
    assert report.status == "ERROR"
    assert not report.recent
    with pytest.raises(ValueError, match="outside the active ledger"):
        ensure_sidecar(str(ledger_workspace))
    assert main.read_text() == disabled


@pytest.mark.parametrize("count", [0, 2])
async def test_requires_one_final_snapshot_before_completion(ledger_workspace, count):
    async def stream(**kwargs):
        for _ in range(count):
            yield {"type": "history_snapshot", "messages": []}

    events = await _chat(ledger_workspace, Mock(stream=stream))
    assert events[-1]["type"] == "fatal"
    assert "agent.run.completed" not in str(events)
    assert not any(e.get("type") == "history_snapshot" for e in events)
