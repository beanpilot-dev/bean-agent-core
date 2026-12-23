"""Contract checks for private runtime arguments and workspace error mapping."""

from unittest.mock import Mock, patch

import pytest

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
from agent_core.services.runtime_operations import operation_arguments
from agent_core.services.runtime_protocol import bounded_limit
from agent_core.services.types import LedgerConfig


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
    lifecycle = Mock(spec=RequestWorkspaceLifecycle)
    lifecycle.open.side_effect = failure
    runtime = PrivateLedgerRuntime(lifecycle)
    request = RuntimeExecuteRequest.model_validate(
        {
            "execution_id": "execution",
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


@pytest.mark.parametrize("kind", ["create_transaction", "update_transaction"])
def test_nested_unknown_fields_have_the_same_bounded_error_before_dispatch(kind: str) -> None:
    runtime = PrivateLedgerRuntime(Mock(spec=RequestWorkspaceLifecycle))
    operation = {
        "kind": kind,
        "transaction_ref": "reference",
        "revision_fingerprint": "revision",
        "transaction": {"unknown_b": "private", "unknown_a": "private"},
    }
    with pytest.raises(RuntimeProtocolError) as caught:
        runtime._build_operation(operation, "unused", LedgerConfig(), None, operation_index=4)
    assert caught.value.code == "INVALID_ARGUMENTS"
    assert str(caught.value) == "arguments contain unsupported fields"
    assert caught.value.details == {
        "fields": ["unknown_a", "unknown_b"],
        "path": "operations[4].transaction",
        "remediation": (
            "Remove unsupported fields and use the canonical schema. "
            "Do not retry the unchanged payload or invent another shape."
        ),
    }


@pytest.mark.parametrize("value", [True, False, 0, 101, "1", 1.5])
def test_query_limits_reject_boolean_coercion_and_overflow(value: object) -> None:
    with pytest.raises(RuntimeProtocolError) as caught:
        bounded_limit({"limit": value})
    assert caught.value.code == "INVALID_ARGUMENTS"
    assert not caught.value.details


def test_delete_keeps_review_reason_out_of_the_handler_arguments() -> None:
    command = operation_arguments(
        {
            "kind": "delete_transaction",
            "transaction_ref": "fixture",
            "revision_fingerprint": "before",
            "reason": "  review note  ",
        },
        None,
        operation_index=1,
    )
    assert command.handler_key == "delete_transaction"
    assert command.review_reason == "review note"
    assert command.kwargs == {
        "transaction_ref": "fixture",
        "revision_fingerprint": "before",
        "commit_message": "",
    }


def test_checkpoint_forms_route_to_distinct_existing_handlers() -> None:
    fields = {
        "kind": "set_balance_checkpoint",
        "account": "Assets:Test",
        "adjustment_account": "Equity:Test",
        "currency": "USD",
    }
    repair = operation_arguments(
        {**fields, "assertion_date": "2026-01-01"}, None, operation_index=0
    )
    assert repair.handler_key == "balance_update"
    assert repair.kwargs["assertion_date"] == "2026-01-01"
    assert "cutoff" not in repair.kwargs

    observation = operation_arguments(
        {**fields, "observed_date": "2026-01-01", "amount": "0"}, None, operation_index=0
    )
    assert observation.handler_key == "balance_reconciliation"
    assert observation.kwargs["observed_date"] == "2026-01-01"
    assert observation.kwargs["cutoff"] == "end_of_day"
