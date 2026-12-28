"""Contract checks for private runtime arguments and workspace error mapping."""

from typing import get_args
from unittest.mock import Mock, patch

import pytest

from agent_core.services.ledger_tools import catalog
from agent_core.services.operations.lifecycle import (
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspacePluginError,
    WorkspaceSetupRequiredError,
)
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
)
from agent_core.services.runtime_protocol import LedgerOperation


@pytest.mark.parametrize(
    ("failure", "code", "message", "retryable"),
    [
        (WorkspacePluginError("policy blocked"), "PLUGIN_REJECTED", "policy blocked", False),
        (
            WorkspaceSetupRequiredError("private"),
            "LEDGER_SETUP_REQUIRED",
            "ledger sidecar setup is incomplete",
            False,
        ),
        (
            WorkspaceCacheBusyError("private"),
            "RUNTIME_BUSY",
            "ledger runtime workspace is busy",
            True,
        ),
        (
            WorkspaceGitError("REPO_UNREACHABLE", "private"),
            "REPO_UNREACHABLE",
            "repository is unavailable",
            True,
        ),
    ],
)
@pytest.mark.parametrize("operation", ["preflight", "apply_sealed_plan"])
def test_workspace_errors_are_consistent_for_reads_and_apply(
    operation: str, failure: Exception, code: str, message: str, retryable: bool
) -> None:
    from .conftest import MANAGED_LEDGER

    lifecycle = Mock(spec=RequestWorkspaceLifecycle)
    lifecycle.open.side_effect = failure
    runtime = PrivateLedgerRuntime(lifecycle)
    request = RuntimeExecuteRequest.model_validate(
        {
            "execution_id": "execution",
            "ledger": MANAGED_LEDGER,
            "operation": operation,
            "repo": {"url": "fixture", "token": "fixture"},
            "user_id": "owner",
            "branch": "main",
        }
    )
    with patch.object(runtime, "_apply_sealed", side_effect=failure) as apply:
        assert runtime._execute_sync(request) == {
            "status": "error",
            "error": {"code": code, "message": message, "retryable": retryable},
        }
    assert apply.called == (operation == "apply_sealed_plan")


def test_private_operations_cover_exactly_the_public_catalog_and_host_lifecycle():
    assert set(get_args(LedgerOperation)) == {
        *catalog.TOOLS,
        "preflight",
        "apply_sealed_plan",
    }


@pytest.mark.parametrize("value", [True, False, 0, 101, "1", 1.5])
def test_query_limits_reject_boolean_coercion_and_overflow(value: object) -> None:
    with pytest.raises(RuntimeProtocolError) as caught:
        catalog.parse("ledger_accounts", {"query": "Cash", "limit": value})
    assert caught.value.code == "INVALID_ARGUMENTS"
    assert caught.value.details == {"path": "arguments.limit"}


def test_nested_arguments_are_bounded_without_echoing_unknown_fields() -> None:
    op = {"op": "insert", "directive": "2025-01-01 open Assets:Test"}
    with pytest.raises(RuntimeProtocolError) as caught:
        catalog.parse(
            "prepare_change_set",
            {
                "expected_head_sha": "a" * 40,
                "operations": [op] * 4 + [{**op, "private": "do not log"}],
            },
        )
    assert caught.value.code == "INVALID_ARGUMENTS"
    assert caught.value.details == {"operation_index": 4, "path": "operations[4]"}
    assert "private" not in str(caught.value)
