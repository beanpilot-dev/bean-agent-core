"""Protect the preflight → prompt and lifecycle → SSE contracts."""

from contextlib import asynccontextmanager
from unittest.mock import Mock

import pytest

from agent_core.services.operations.chat import ChatOperationHandler
from agent_core.services.operations.lifecycle import (
    PreparedWorkspace,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspaceSetupRequiredError,
)
from agent_core.services.types import PreflightResult
from agent_core.workflow.language import detect_preferred_language
from agent_core.workflow.prompt import SYSTEM_PROMPT, build_prompt

_MARKER = "private-canary"


async def _run(preflight, stream):
    lifecycle = Mock()

    @asynccontextmanager
    async def workspace(**kwargs):
        yield PreparedWorkspace("workspace")

    lifecycle.open_async = workspace
    if isinstance(preflight, Exception):
        lifecycle.preflight.side_effect = preflight
    else:
        lifecycle.preflight.return_value = PreparedWorkspace("workspace", preflight)
    handler = ChatOperationHandler(Mock(stream=stream), lifecycle)
    return [
        event
        async for event in handler.run(
            workspace_path="workspace",
            repo_url="repo",
            token=None,
            agent_run_id=None,
            user_id="user",
            request_id="request-id",
            api_key="dummy",
            model="mock",
            query="How much? `文字`",
            conversation_meta=None,
            messages=[],
        )
    ]


async def test_bounded_preflight_and_latest_text_have_stable_prompt_bytes():
    preflight = PreflightResult(
        status="ERROR",
        balance_errors_only=True,
        ledger_meta={"as_of": "2026-06-01", "bean_check_passed": False},
        recent_activity={"transactions": []},
        prompt_accounts={"Expenses": [], "Income": []},
        prompt_accounts_omitted=3,
        accounts_truncated=True,
        accounts_omitted=6,
        accounts=[_MARKER],
        errors=_MARKER,
        recent=_MARKER,
        recent_ledger_text={"text": _MARKER},
    )
    prompts = []

    async def stream(**kwargs):
        language = detect_preferred_language(kwargs["query"])
        prompts.append(build_prompt("", kwargs["ledger_context"], language))
        yield {"type": "history_snapshot", "messages": []}

    events = await _run(preflight, stream)
    assert events[-1]["type"] == "history_snapshot"
    assert prompts == [
        SYSTEM_PROMPT
        + '\nLEDGER CONTEXT:\n{"status":"ERROR","ledger_meta":{"as_of":"2026-06-01"},'
        '"recent_activity":{"transactions":[]},"accounts_scope":"income_expense",'
        '"accounts_complete":false,"prompt_accounts_omitted":3,"accounts_truncated":true,'
        '"accounts_omitted":6,"accounts":{"Income":[],"Expenses":[]}}\n'
        "\nRESPONSE LANGUAGE:\nRespond in English for natural-language prose. "
        "Preserve exact Beancount syntax, account names, commodities, file paths, "
        "tags, markdown code blocks, and machine-readable codes. Do not translate those literals."
    ]


@pytest.mark.parametrize(
    "error, key, label, code",
    [
        (WorkspaceSetupRequiredError(_MARKER), "preflight.failed",
         "Ledger validation needs attention", "SETUP_REQUIRED"),
        (WorkspaceCacheBusyError(_MARKER), "run.failed",
         "Could not prepare your request", "INTERNAL_ERROR"),
        (WorkspaceGitError("REPO_UNREACHABLE", _MARKER), "git.sync_failed",
         "Could not sync your ledger", "REPO_UNREACHABLE"),
        (RuntimeError(_MARKER), "run.failed", "Could not complete your request", "INTERNAL_ERROR"),
        (PreflightResult(status="ERROR", errors=_MARKER), "preflight.failed",
         "Ledger validation failed", "PREFLIGHT_FAILED"),
    ],
)
async def test_workspace_failures_preserve_safe_terminal_events(error, key, label, code, caplog):
    stream = Mock()
    events = await _run(error, stream)
    stream.assert_not_called()
    assert _MARKER not in str(events) + caplog.text
    activity, state, fatal = events[-3:]
    assert activity["display_key"] == f"agent.{key}"
    assert activity["state"] == "failed"
    assert activity["run_id"] == state["run_id"] == "request-id"
    assert state["type"] == "processing_state"
    assert state["state"] == "failed"
    assert state["label"] == label
    assert state["is_task_complete"] and not state["require_user_input"]
    assert state["outcome_summary"] == "No changes were made."
    assert state["ledger_mutation_state"] == "read_only"
    assert fatal["type"] == "fatal" and fatal["code"] == code
