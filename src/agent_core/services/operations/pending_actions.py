"""Approved pending-action application operation."""

import time

from ...context import agent_request_id
from ..mutations.application import PendingActionApplicationService
from ..types import (
    ApplyReceipt,
    IntegrityFailed,
    InvariantViolation,
    LedgerConfig,
    ValidationFailed,
)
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
        branch: str | None = None,
        github_repository_id: str | None = None,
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
                branch=branch,
                github_repository_id=github_repository_id,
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
        branch: str | None = None,
        github_repository_id: str | None = None,
        user_id: str,
        request_id: str | None,
        pending_action: dict,
        ledger_config: LedgerConfig | None = None,
        approval_proof: dict | None = None,
    ) -> dict:
        start_time = time.monotonic()
        try:
            if ledger_config is not None and not ledger_config.managed:
                return {
                    "status": "error", "publication_outcome": "not_published",
                    "error": {"code": "WRITE_DISABLED", "message": "No approved write area"},
                }
            spec = pending_action.get("execution_spec")
            with self._lifecycle.open(
                repo_url=repo_url,
                token=token,
                branch=branch,
                github_repository_id=github_repository_id,
                user_id=user_id,
                prefix="bean_apply_",
                publish=True,
                fresh_default=branch is None
                and isinstance(spec, dict) and "runtime_binding" in spec,
                preflight_mode=PreflightMode.VALIDATE,
                ledger_config=ledger_config,
            ) as prepared:
                preflight = prepared.preflight
                # A reviewed candidate can repair a failed assertion using any supported
                # native edit. Publication still requires a fully clean final ledger.
                repair = (
                    preflight is not None and preflight.balance_errors_only
                    and isinstance(spec, dict) and (
                        (pending_action.get("action_type") == "change_set"
                         and spec.get("base_head_sha")
                         and isinstance(spec.get("mutation_plan"), dict)
                         and spec["mutation_plan"].get("output_digest"))
                        or (pending_action.get("action_type") == "balance_reconciliation"
                            and spec.get("is_checkpoint_update") is True)
                    )
                )
                if (
                    preflight is None
                    or preflight.validation_unchecked
                    or (preflight.status != "CLEAN" and not repair)
                ):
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
                if (
                    isinstance(result, ApplyReceipt)
                    and isinstance(spec, dict)
                    and isinstance(binding := spec.get("runtime_binding"), dict)
                ):
                    # The host can confirm only a receipt for the exact approval.
                    return {
                        "status": "ok",
                        "receipt": {
                            "status": "published",
                            "operation_id": result.pending_action_id,
                            "branch": binding["branch"],
                            "commit_sha": result.receipt["commit_sha"],
                        },
                        "usage": payload["usage"],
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
