"""Approved pending-action application operation."""

import time

from ...context import agent_request_id
from ..mutations.application import PendingActionApplicationService
from ..types import IntegrityFailed, InvariantViolation, LedgerConfig, ValidationFailed
from ..workspace import GitService
from .blocking import run_blocking
from .lifecycle import (
    PreflightMode,
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspacePluginError,
    WorkspaceSetupRequiredError,
)


class PendingActionOperationHandler:
    """Apply an approved action without invoking the LLM."""

    def __init__(
        self,
        lifecycle: RequestWorkspaceLifecycle,
        git_service: GitService,
    ) -> None:
        self._lifecycle = lifecycle
        self._git_service = git_service

    async def run(
        self,
        *,
        repo_url: str,
        token: str | None,
        user_id: str,
        request_id: str | None,
        pending_action: dict,
        ledger_config: LedgerConfig | None = None,
        approval_proof: dict | None = None,
    ) -> dict:
        rid_token = agent_request_id.set(request_id)
        try:
            return await run_blocking(
                self._run_sync,
                repo_url=repo_url,
                token=token,
                user_id=user_id,
                request_id=request_id,
                pending_action=pending_action,
                ledger_config=ledger_config,
                approval_proof=approval_proof,
            )
        finally:
            agent_request_id.reset(rid_token)

    def _run_sync(
        self,
        *,
        repo_url: str,
        token: str | None,
        user_id: str,
        request_id: str | None,
        pending_action: dict,
        ledger_config: LedgerConfig | None = None,
        approval_proof: dict | None = None,
    ) -> dict:
        start_time = time.monotonic()
        try:
            spec = pending_action.get("execution_spec")
            with self._lifecycle.open(
                repo_url=repo_url,
                token=token,
                user_id=user_id,
                prefix="bean_apply_",
                publish=True,
                fresh_default=isinstance(spec, dict) and "guide_binding" in spec,
                preflight_mode=PreflightMode.VALIDATE,
                ledger_config=ledger_config,
            ) as prepared:
                preflight = prepared.preflight
                # Only an explicitly prepared checkpoint repair may start from a
                # failed assertion. The application service still verifies the
                # signed action, approval and complete replay before publication.
                repair = (
                    preflight is not None
                    and preflight.balance_errors_only
                    and pending_action.get("action_type") == "balance_reconciliation"
                    and isinstance(spec, dict)
                    and spec.get("is_checkpoint_update") is True
                )
                if preflight is None or (preflight.status != "CLEAN" and not repair):
                    return {
                        "status": "error",
                        "publication_outcome": "not_published",
                        "error": {
                            "code": "PREFLIGHT_FAILED",
                            "message": "Ledger validation failed. Nothing was published.",
                        },
                    }
                result = PendingActionApplicationService().apply_pending_action(
                    prepared.path,
                    pending_action,
                    repo_url,
                    self._git_service,
                    token,
                    ledger_config=ledger_config,
                    approval_proof=approval_proof,
                    owner=user_id,
                )
                payload = {
                    "status": result.status,
                    "result": getattr(result, "__dict__", {}),
                    "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
                }
                if result.status in {"APPLIED", "SUCCESS"}:
                    return payload
                return {
                    **payload,
                    **(
                        {"publication_outcome": "not_published"}
                        if isinstance(
                            result, (IntegrityFailed, InvariantViolation, ValidationFailed)
                        )
                        else {}
                    ),
                    "error": {
                        "code": getattr(result, "invariant", result.status),
                        "message": (
                            "The prepared change could not be applied. "
                            "Prepare and review a new action."
                        ),
                    },
                }
        except (WorkspaceSetupRequiredError, WorkspacePluginError,
                WorkspaceCacheBusyError, WorkspaceGitError) as error:
            # These lifecycle exceptions are raised before entering the workspace.
            if isinstance(error, WorkspaceSetupRequiredError):
                code = "SETUP_REQUIRED"
            elif isinstance(error, WorkspaceGitError):
                code = error.code
            elif isinstance(error, WorkspaceCacheBusyError):
                code = "DEPENDENCY_UNAVAILABLE"
            else:
                code = "PREFLIGHT_FAILED"
            return {
                "status": "error",
                "publication_outcome": "not_published",
                "error": {"code": code, "message": "Could not prepare the ledger workspace."},
                "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
            }
