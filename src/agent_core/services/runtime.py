# ruff: noqa: E501
"""Private, deterministic ledger-runtime protocol.

This module is intentionally independent of the conversational agent and model providers.
The public MCP adapter can dispatch bounded domain commands here without
turning the execution plane into an agent host.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import tempfile
import time
from dataclasses import asdict, replace
from datetime import date
from typing import Any, get_args

from ..context import agent_request_id
from .approvals.contracts import PendingActionService, digest_payload
from .beancount import Beancount
from .ledger_guide import guide_review, prepare_guide, read_guide
from .ledger_paths import sidecar_target_file
from .mutations.applier import MutationApplier
from .mutations.coordinator import MutationCoordinator
from .mutations.executor import MutationExecutor
from .mutations.facts import capture_semantic_read_set
from .mutations.handlers.contracts import PreparedMutation
from .mutations.handlers.registry import MutationPreparationHandlerRegistry
from .mutations.plans import MutationPlan
from .mutations.preparation import MutationPreparationService
from .mutations.sidecar import FilesystemSidecarMutationStore
from .mutations.validator import PlanValidation
from .operations.blocking import run_blocking
from .operations.lifecycle import (
    PreflightMode,
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspacePluginError,
    WorkspaceSetupRequiredError,
)
from .queries import LedgerQueryService
from .runtime_operations import STRUCTURED_OPERATION_KEYS, operation_arguments
from .runtime_operations import _render_transaction as _render_transaction
from .runtime_protocol import (
    MAX_QUERY_LIMIT,
    LedgerOperation,
    RuntimeExecuteRequest,
    RuntimeLedger,
    RuntimeProtocolError,
    RuntimeRepo,
    StandaloneExecuteRequest,
    argument_keys,
    bounded_limit,
    iso_date,
    optional_text,
    require_text,
    runtime_error,
)
from .runtime_references import RuntimeReferenceError, RuntimeTransactionBindings
from .standalone_git import (
    BranchUnavailableError,
    LayoutError,
    SourceChangedError,
    StandaloneGitService,
)
from .standalone_review import StandaloneReview
from .types import InvariantViolation, LedgerConfig, ValidationFailed
from .workspace import GitService

__all__ = [
    "MAX_ARGUMENT_BYTES",
    "MAX_OPERATIONS",
    "MAX_QUERY_LIMIT",
    "MAX_REPORT_LIMIT",
    "REPORT_KINDS",
    "STRUCTURED_OPERATION_KEYS",
    "PrivateLedgerRuntime",
    "RuntimeExecuteRequest",
    "RuntimeLedger",
    "RuntimeProtocolError",
    "RuntimeRepo",
    "StandaloneExecuteRequest",
]

MAX_ARGUMENT_BYTES = 64_000
MAX_OPERATIONS = 25
MAX_REPORT_LIMIT = 100
REPORT_KINDS = {
    "account_balance",
    "trial_balance",
    "income_statement",
    "cash_flow",
    "account_activity",
}


def _canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    )
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _safe_branch(branch: str) -> str:
    try:
        return GitService._validate_branch(branch)
    except ValueError as exc:
        raise RuntimeProtocolError("INVALID_BRANCH", "branch is not a valid branch name") from exc


def _config(payload: RuntimeLedger) -> LedgerConfig:
    try:
        return LedgerConfig(
            entry_path=payload.entry_path,
            sidecar_main_path=payload.sidecar_main_path,
            sidecar_write_dir=payload.sidecar_write_dir,
        )
    except ValueError as exc:
        raise RuntimeProtocolError(
            "LEDGER_CONFIG_INVALID", "ledger configuration is invalid"
        ) from exc


class PrivateLedgerRuntime:
    """Execute the private protocol on one isolated, branch-bound workspace."""

    def __init__(self, lifecycle: RequestWorkspaceLifecycle):
        self._lifecycle = lifecycle
        self._preparation = MutationPreparationService()
        self._registry = MutationPreparationHandlerRegistry()
        git = getattr(lifecycle, "_git_service", None)
        self._standalone = git if isinstance(git, StandaloneGitService) else None
        self._git_env = self._standalone.local_git_env if self._standalone else None
        # A standalone host can return an exact action, but cannot mint a new
        # action by recomputing public digests. Restart requires a new preview.
        self._seal_key = secrets.token_bytes(32)

    async def execute(
        self, request: RuntimeExecuteRequest | StandaloneExecuteRequest
    ) -> dict[str, Any]:
        rid_token = agent_request_id.set(request.request_id or request.execution_id)
        try:
            return await run_blocking(self._execute_sync, request, time.time())
        finally:
            agent_request_id.reset(rid_token)

    def _target(
        self, request: RuntimeExecuteRequest | StandaloneExecuteRequest
    ) -> tuple[str, LedgerConfig, str, str | None]:
        if self._standalone and isinstance(request, StandaloneExecuteRequest):
            git = self._standalone
            if request.operation != "identify_binding" and request.binding != git.binding:
                raise RuntimeProtocolError("BINDING_MISMATCH", "deployment binding changed")
            return git.binding.branch, git.config, git.cache_identity, None
        if not self._standalone and isinstance(request, RuntimeExecuteRequest):
            return (
                _safe_branch(request.branch), _config(request.ledger),
                request.repo.url, request.repo.token,
            )
        raise RuntimeProtocolError("INVALID_REQUEST", "request does not match deployment mode")

    def _execute_sync(
        self, request: RuntimeExecuteRequest | StandaloneExecuteRequest,
        admitted_at: float | None = None,
    ) -> dict[str, Any]:
        if len(json.dumps(request.arguments, ensure_ascii=False, default=str)) > MAX_ARGUMENT_BYTES:
            raise RuntimeProtocolError("INPUT_TOO_LARGE", "arguments exceed the request limit")
        branch, config, repo_url, token = self._target(request)
        inspecting = request.operation in {"identify_binding", "preflight"}

        def unavailable(code: str, message: str) -> dict[str, Any]:
            result = runtime_error(code, message)
            if self._standalone and inspecting:
                result.update(
                    binding=self._standalone.binding.model_dump(),
                    preflight={"status": "ERROR"},
                    capabilities=[],
                )
            return result

        try:
            if request.operation == "apply_sealed_plan":
                return self._apply_sealed(request, branch, config)
            with self._lifecycle.open(
                repo_url=repo_url,
                token=token,
                user_id=request.user_id,
                branch=branch,
                prefix="bean_runtime_",
                read_recent=(
                    self._standalone is None
                    and request.operation not in {"preflight", "prepare_guide_change"}
                    and "expected_head_sha" not in request.arguments
                ),
                admitted_at=admitted_at,
                preflight_mode=PreflightMode.VALIDATE,
                ledger_config=config,
            ) as prepared:
                head_sha = _head_sha(prepared.path, self._git_env)
                preflight = prepared.preflight
                if inspecting:
                    response: dict[str, Any] = self._status(preflight, head_sha, branch, config)
                    if self._standalone:
                        if response["status"] != "ok":
                            return unavailable("LEDGER_INVALID", "ledger preflight did not pass")
                        response = {
                            "status": "ok",
                            "binding": self._standalone.binding.model_dump(),
                            "preflight": {"status": "CLEAN"},
                            "capabilities": list(get_args(LedgerOperation)),
                        }
                        if request.operation == "identify_binding":
                            return response
                        response.update({"head_sha": head_sha, "branch": branch, "review_diff": True})
                    if response["status"] == "ok":
                        response["guide"] = read_guide(
                            prepared.path, config, head_sha,
                            include=request.arguments.get("include_guide", False),
                            env=self._git_env,
                        )
                    return response
                if preflight is None or preflight.status != "CLEAN":
                    return runtime_error(
                        "LEDGER_INVALID",
                        "ledger preflight did not pass",
                        details=None if self._standalone else {
                            "preflight": asdict(preflight) if preflight else {}
                        },
                    )
                if request.operation in {"prepare_change_set", "prepare_guide_change"}:
                    if request.operation == "prepare_guide_change" or "expected_head_sha" in request.arguments:
                        expected = request.arguments.get("expected_head_sha")
                        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{40}", expected):
                            raise RuntimeProtocolError("INVALID_ARGUMENTS", "expected_head_sha is invalid")
                        if expected != head_sha:
                            return runtime_error("CONCURRENT_REVISION", "read the current revision and prepare again")
                if request.operation == "prepare_guide_change":
                    result = self._prepare_guide(request, prepared.path, config, branch, head_sha)
                else:
                    result = self._domain(
                        request.operation,
                        request.arguments,
                        prepared.path,
                        config,
                        owner=request.user_id,
                        branch=branch,
                        head_sha=head_sha,
                    )
                result["head_sha"] = head_sha
                result["branch"] = branch
                return result
        except WorkspacePluginError as exc:
            return runtime_error("PLUGIN_REJECTED", str(exc))
        except LayoutError as exc:
            if exc.missing_sidecar:
                return unavailable("LEDGER_SETUP_REQUIRED", "ledger sidecar setup is incomplete")
            return unavailable("LAYOUT_INVALID", "configured ledger layout is unavailable")
        except WorkspaceSetupRequiredError:
            return unavailable("LEDGER_SETUP_REQUIRED", "ledger sidecar setup is incomplete")
        except WorkspaceCacheBusyError:
            return runtime_error(
                "RUNTIME_BUSY", "ledger runtime workspace is busy", retryable=True
            )
        except WorkspaceGitError as exc:
            if isinstance(exc.__cause__, SourceChangedError):
                return runtime_error("BINDING_MISMATCH", "deployment source changed")
            if isinstance(exc.__cause__, BranchUnavailableError):
                return unavailable("BRANCH_UNAVAILABLE", "configured branch is unavailable")
            return runtime_error(exc.code, "repository is unavailable", retryable=True)
        except SourceChangedError:
            return runtime_error("BINDING_MISMATCH", "deployment source changed")

    @staticmethod
    def _status(preflight: Any, head_sha: str, branch: str, config: LedgerConfig) -> dict[str, Any]:
        return {
            "status": "ok" if preflight and preflight.status == "CLEAN" else "error",
            "branch": branch,
            "head_sha": head_sha,
            "ledger": asdict(config),
            "preflight": asdict(preflight) if preflight else None,
        }

    def _domain(
        self,
        operation: str,
        arguments: dict[str, Any],
        workspace: str,
        config: LedgerConfig,
        *,
        owner: str = "",
        branch: str = "",
        head_sha: str = "",
    ) -> dict[str, Any]:
        if operation == "search_accounts":
            argument_keys(arguments, {"query", "account_type", "status", "limit"})
            result = LedgerQueryService.find_accounts(
                workspace,
                require_text(arguments, "query", 200),
                str(arguments.get("account_type") or ""),
                str(arguments.get("status") or "open"),
                bounded_limit(arguments),
                ledger_config=config,
            )
            return {
                "status": "ok" if result.status == "SUCCESS" else "error",
                "result": asdict(result),
            }
        if operation == "search_transactions":
            argument_keys(
                arguments, {"account", "date_from", "date_to", "narration_contains", "limit"}
            )
            result = LedgerQueryService.find_transactions(
                workspace,
                account=optional_text(arguments, "account", 300),
                date_from=iso_date(arguments["date_from"], "date_from")
                if arguments.get("date_from")
                else None,
                date_to=iso_date(arguments["date_to"], "date_to")
                if arguments.get("date_to")
                else None,
                narration_contains=optional_text(arguments, "narration_contains", 300),
                limit=bounded_limit(arguments),
                ledger_config=config,
            )
            return {
                "status": "ok" if result.status == "SUCCESS" else "error",
                "result": asdict(result),
            }
        if operation == "get_transaction":
            argument_keys(arguments, {"transaction_ref"})
            result = LedgerQueryService.get_transaction(
                workspace, require_text(arguments, "transaction_ref", 1_000), config
            )
            return {
                "status": "ok" if result.status == "SUCCESS" else "error",
                "result": asdict(result),
            }
        if operation == "run_report":
            return self._report(arguments, workspace, config)
        if operation == "prepare_change_set":
            return self._prepare(
                arguments,
                workspace,
                config,
                owner=owner,
                branch=branch,
                head_sha=head_sha,
            )
        raise RuntimeProtocolError(
            "UNSUPPORTED_OPERATION", "operation is not available in this runtime"
        )

    def _action_seal(self, action: dict[str, Any]) -> str:
        return "hmac-sha256:" + hmac.digest(
            self._seal_key, digest_payload(action).encode("ascii"), "sha256"
        ).hex()

    def _prepare_guide(
        self,
        request: RuntimeExecuteRequest | StandaloneExecuteRequest,
        workspace: str,
        config: LedgerConfig,
        branch: str,
        head: str,
    ) -> dict[str, Any]:
        args = request.arguments.copy()
        args.pop("expected_head_sha")
        change = prepare_guide(workspace, config, head, args, self._git_env)
        if change is None:
            return {"status": "ok", "unchanged": True}
        capture = guide_review(change, self._git_env)
        change.apply(workspace, config, head, capture, self._git_env)
        owner = request.user_id
        binding: dict[str, Any] = {"owner": owner, "branch": branch, "base_head_sha": head}
        if self._standalone:
            binding["deployment"] = self._standalone.binding.model_dump()
        else:
            _, _, repo_url, _ = self._target(request)
            binding.update(ledger=asdict(config), source_digest=hashlib.sha256(repo_url.encode()).hexdigest())
        validation: dict[str, object] = {"status": "CLEAN"}
        review = {
            "title": "Review ledger memory",
            "owner": owner,
            "branch": branch,
            "base_head_sha": head,
            "guide": change.summary,
            "operations": [{"kind": "guide_change"}],
            "validation": validation,
            "target_files": capture.paths,
            "diff": capture.diff,
        }
        action = asdict(PendingActionService.create_pending_action(
            action_type="guide_change",
            execution_spec={"runtime_binding": binding, "mutation_plan": change.plan},
            display={"kind": "guide_change_preview", "review": review},
            validation=validation,
        ))
        # Both deployment modes use process-local approvals for memory.
        action["runtime_seal"] = self._action_seal(action)
        return {
            "status": "approval_required",
            "action": action,
            "review": review,
            "plan_digest": _canonical_digest(change.plan),
            "base_head_sha": head,
        }

    def _apply_sealed(
        self, request: RuntimeExecuteRequest | StandaloneExecuteRequest,
        branch: str, config: LedgerConfig,
    ) -> dict[str, Any]:
        """Replay one authenticated, browser-approved sealed mutation plan.

        The control plane has already performed owner, proposal, and approval
        checks.  The runtime still verifies the sealed action digest, branch,
        base revision, and the plan's file preconditions before it gets a
        publisher capability.  Git's fast-forward push is the final remote
        compare-and-swap: a concurrent branch update is reported as a
        conflict, never silently overwritten.
        """
        envelope = request.sealed_action
        if not isinstance(envelope, dict):
            raise RuntimeProtocolError("INVALID_SEALED_ACTION", "sealed action is required")
        canonical = envelope.get("canonical_action")
        if not isinstance(canonical, dict):
            raise RuntimeProtocolError("INVALID_SEALED_ACTION", "sealed action payload is invalid")
        if envelope.get("owner_user_id") != request.user_id or envelope.get("branch") != branch:
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH", "sealed action binding does not match request"
            )
        base_head = envelope.get("base_head_sha")
        if not isinstance(base_head, str) or request.expected_head_sha != base_head:
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH", "sealed action base revision does not match request"
            )
        payload_digest = envelope.get("payload_digest")
        if not isinstance(payload_digest, str) or payload_digest != "sha256:" + digest_payload(
            canonical
        ):
            raise RuntimeProtocolError(
                "PROPOSAL_INTEGRITY_FAILED", "sealed action digest does not match"
            )
        _, _, repo_url, token = self._target(request)
        action = canonical.copy()
        guide = action.get("action_type") == "guide_change"
        seal = action.pop("runtime_seal", None) if self._standalone or guide else None
        integrity = PendingActionService.verify_pending_action(action)
        if integrity is not None:
            raise RuntimeProtocolError(
                "PROPOSAL_INTEGRITY_FAILED", "sealed action approval contract is invalid"
            )
        execution_spec = canonical.get("execution_spec")
        if not isinstance(execution_spec, dict) or not isinstance(
            execution_spec.get("mutation_plan"), dict
        ):
            raise RuntimeProtocolError("INVALID_SEALED_ACTION", "sealed mutation plan is missing")
        binding = execution_spec.get("runtime_binding")
        if not isinstance(binding, dict):
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH", "sealed action runtime binding is missing"
            )
        if binding.get("owner") != request.user_id:
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH", "sealed action owner does not match request"
            )
        if binding.get("branch") != branch or binding.get("base_head_sha") != base_head:
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH", "sealed action target does not match request"
            )
        if self._standalone:
            if binding.get("deployment") != self._standalone.binding.model_dump():
                raise RuntimeProtocolError(
                    "PROPOSAL_BINDING_MISMATCH", "sealed action deployment changed"
                )
        elif (
            "deployment" in binding
            or binding.get("ledger") != asdict(config)
            or (guide and binding.get("source_digest") != hashlib.sha256(repo_url.encode()).hexdigest())
        ):
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH",
                "sealed action ledger configuration does not match request",
            )
        if self._standalone or guide:
            if not isinstance(seal, str) or not hmac.compare_digest(
                seal.encode(), self._action_seal(action).encode()
            ):
                raise RuntimeProtocolError(
                    "PROPOSAL_INTEGRITY_FAILED", "sealed action is invalid or expired"
                )
        spec = execution_spec["mutation_plan"]
        plan = None
        if not guide:
            try:
                plan = MutationPlan.from_spec(spec)
                if self._standalone and not plan.preconditions:
                    raise ValueError("Missing sealed write set")
            except (TypeError, ValueError) as exc:
                raise RuntimeProtocolError(
                    "INVALID_SEALED_ACTION", "sealed mutation plan is invalid"
                ) from exc
        with self._lifecycle.open(
            repo_url=repo_url,
            token=token,
            user_id=request.user_id,
            branch=branch,
            prefix="bean_apply_",
            publish=True,
            preflight_mode=PreflightMode.VALIDATE,
            ledger_config=config,
        ) as prepared:
            current_head = _head_sha(prepared.path, self._git_env)
            if current_head != base_head:
                return runtime_error(
                    "CONCURRENT_REVISION",
                    "repository branch changed since approval",
                    retryable=False,
                )
            if prepared.preflight is None or prepared.preflight.status != "CLEAN":
                return runtime_error("LEDGER_INVALID", "ledger preflight did not pass")
            publisher = self._lifecycle._git_service
            approved = action.get("display", {}).get("review", {}).get("diff")
            if (self._standalone or guide) and (not isinstance(approved, str) or not approved):
                raise RuntimeProtocolError("PROPOSAL_INTEGRITY_FAILED", "review is missing")
            if guide:
                fields = ("action", "before", "after", "undo_parent_sha")
                command = {k: spec[k] for k in fields if k in spec}
                change = prepare_guide(prepared.path, config, current_head, command, self._git_env)
                if change is None or change.plan != spec:
                    raise RuntimeProtocolError("PROPOSAL_INTEGRITY_FAILED", "guide write set changed")
                review = guide_review(change, self._git_env, approved=approved, publisher=publisher)
                publication = change.apply(
                    prepared.path, config, current_head, review, self._git_env, repo_url, token
                )
                touched = (change.target,)
            else:
                assert plan is not None
                if self._standalone:
                    publisher = StandaloneReview(
                        self._standalone.local_git_env, approved=approved, publisher=publisher
                    )
                touched, publication, validation_error = MutationExecutor().apply_and_publish(
                    prepared.path,
                    plan,
                    repo_url,
                    publisher,
                    token,
                    config,
                )
                if validation_error:
                    return runtime_error("LEDGER_INVALID", "approved mutation failed final validation")
            if not publication.get("ok") or str(publication.get("push") or "").startswith(
                "PUSH_FAILED"
            ):
                if self._standalone or guide:
                    code = publication.get("failure_code")
                    if code == "LOCAL_COMMIT_FAILED":
                        return runtime_error(code, "local commit failed", retryable=False)
                    if code not in {"PUSH_REJECTED", "PUBLICATION_CONFLICT"}:
                        code = "PUBLICATION_UNCONFIRMED"
                    return runtime_error(code, "publication requires verification", retryable=False)
                return runtime_error(
                    "PUBLICATION_CONFLICT",
                    "approved mutation could not be published",
                    retryable=True,
                )
            commit_sha = publication.get("commit_sha")
            if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
                return runtime_error(
                    "PUBLICATION_UNCONFIRMED",
                    "publication did not return a commit receipt",
                    retryable=self._standalone is None and not guide,
                )
            return {
                "status": "ok",
                "receipt": {
                    "operation_id": request.execution_id,
                    "commit_sha": commit_sha,
                    "published_at": date.today().isoformat(),
                    "status": "published",
                    "branch": branch,
                    "changed_paths": list(touched),
                },
            }

    def _report(
        self, arguments: dict[str, Any], workspace: str, config: LedgerConfig
    ) -> dict[str, Any]:
        argument_keys(arguments, {"report_kind", "date_from", "date_to", "account", "limit"})
        kind = arguments.get("report_kind")
        if kind not in REPORT_KINDS:
            raise RuntimeProtocolError("INVALID_REPORT_KIND", "report_kind is not allowlisted")
        limit = bounded_limit(arguments, MAX_REPORT_LIMIT)
        date_from = (
            iso_date(arguments["date_from"], "date_from") if arguments.get("date_from") else None
        )
        date_to = iso_date(arguments["date_to"], "date_to") if arguments.get("date_to") else None
        account = optional_text(arguments, "account", 300)
        if kind == "account_activity":
            result = LedgerQueryService.find_transactions(
                workspace,
                account=account,
                date_from=date_from,
                date_to=date_to,
                limit=limit,
                ledger_config=config,
            )
            return {
                "status": "ok" if result.status == "SUCCESS" else "error",
                "report_kind": kind,
                "rows": result.rows,
                "count": result.count,
                "total": result.total,
            }
        account_clause = f' AND account ~ "^{_escape_bql(account)}"' if account else ""
        date_clause = ""
        if date_from:
            date_clause += f" AND date >= {date_from}"
        if date_to:
            date_clause += f" AND date <= {date_to}"
        queries = {
            "account_balance": f"SELECT account, sum(position) AS balance WHERE TRUE{account_clause}{date_clause} GROUP BY account ORDER BY account",
            "trial_balance": f"SELECT account, sum(position) AS balance WHERE TRUE{account_clause}{date_clause} GROUP BY account ORDER BY account",
            "income_statement": f'SELECT account, sum(position) AS total WHERE account ~ "^(Income|Expenses):"{account_clause}{date_clause} GROUP BY account ORDER BY account',
            "cash_flow": f'SELECT account, sum(position) AS total WHERE account ~ "^(Assets|Liabilities):"{account_clause}{date_clause} GROUP BY account ORDER BY account',
        }
        rows, error = Beancount.run_bql_rows(workspace, queries[kind], config)
        if error:
            return runtime_error("REPORT_FAILED", "allowlisted report failed")
        return {
            "status": "ok",
            "report_kind": kind,
            "rows": rows[:limit],
            "count": min(len(rows), limit),
            "total": len(rows),
            "truncated": len(rows) > limit,
        }

    def _prepare(
        self,
        arguments: dict[str, Any],
        workspace: str,
        config: LedgerConfig,
        *,
        owner: str = "",
        branch: str = "",
        head_sha: str = "",
    ) -> dict[str, Any]:
        # Standalone review displays the file diff. Use fixed Git metadata so
        # an assistant cannot publish unreviewed content outside that diff.
        allowed = {"operations", "whitelist", "expected_head_sha"}
        if self._standalone is None:
            allowed.add("commit_message")
        argument_keys(arguments, allowed)
        operations = arguments.get("operations")
        if not isinstance(operations, list) or not operations or len(operations) > MAX_OPERATIONS:
            raise RuntimeProtocolError("INVALID_ARGUMENTS", "operations must contain 1 to 25 items")
        commit_message = arguments.get("commit_message", "")
        if not isinstance(commit_message, str) or len(commit_message) > 200:
            raise RuntimeProtocolError("INVALID_ARGUMENTS", "commit_message is too long")
        whitelist = arguments.get("whitelist")
        if whitelist is not None and (
            not isinstance(whitelist, list)
            or len(whitelist) > 50
            or not all(isinstance(item, str) for item in whitelist)
        ):
            raise RuntimeProtocolError("INVALID_ARGUMENTS", "whitelist is invalid")
        prepared_items: list[PreparedMutation] = []
        store = FilesystemSidecarMutationStore()
        applier = MutationApplier(store)
        bindings = (
            RuntimeTransactionBindings(workspace, config)
            if any(
                isinstance(item, dict)
                and item.get("kind") in {"update_transaction", "delete_transaction"}
                for item in operations
            )
            else None
        )
        with tempfile.TemporaryDirectory(prefix="beanpilot-runtime-plan-") as tmp:
            draft_workspace = os.path.join(tmp, "workspace")
            store.copy_workspace(workspace, draft_workspace)
            try:
                for operation_index, operation in enumerate(operations):
                    if (
                        bindings
                        and isinstance(operation, dict)
                        and operation.get("kind") in {"update_transaction", "delete_transaction"}
                    ):
                        try:
                            operation = bindings.rebase(operation, draft_workspace)
                        except RuntimeReferenceError as exc:
                            raise RuntimeProtocolError(
                                "VALIDATION_FAILED" if self._standalone else exc.code,
                                "structured transaction binding is no longer valid",
                                details={
                                    "path": f"operations[{operation_index}]",
                                    "operation_index": operation_index,
                                },
                            ) from exc
                    prepared = self._build_operation(
                        operation,
                        draft_workspace,
                        config,
                        whitelist,
                        operation_index=operation_index,
                    )
                    prepared_items.append(prepared)
                    if bindings:
                        prepared_items[-1] = replace(
                            prepared, plan=bindings.original_facts(prepared.plan)
                        )
                        bindings.replay(draft_workspace, prepared.plan, applier)
                    else:
                        applier.apply(draft_workspace, prepared.plan, config)
                    Beancount.invalidate_workspace(draft_workspace)
            finally:
                Beancount.invalidate_workspace(draft_workspace)
        plan_operations = tuple(
            item for prepared in prepared_items for item in prepared.plan.operations
        )
        semantic_facts = capture_semantic_read_set(
            workspace,
            tuple(fact for prepared in prepared_items for fact in prepared.plan.semantic_facts),
            config,
        )
        plan = MutationPlan(
            plan_operations,
            commit_message or "chore(ledger): apply change set",
            "Fix the structured changes and prepare them again.",
            semantic_facts=semantic_facts,
        )
        validation = self._preparation._validator.validate(workspace, plan, config)
        if isinstance(validation, PlanValidation) and validation.failure:
            failure = validation.failure
            return runtime_error(
                "VALIDATION_FAILED",
                "change set failed isolated ledger validation",
                details={
                    "path": "operations",
                    "remediation": failure.remediation,
                    **({} if self._standalone else {"validation": asdict(validation.validation)}),
                },
            )
        if not isinstance(validation, PlanValidation):
            raise RuntimeProtocolError("PREPARATION_FAILED", "change set validation failed")
        return self._review(
            workspace, config, owner, branch, head_sha,
            MutationCoordinator.seal(workspace, plan, config),
            [item.display_fields for item in prepared_items], asdict(validation.validation),
        )

    def seal_chat_preview(
        self, workspace: str, owner: str, action: dict[str, Any],
    ) -> dict[str, Any]:
        """Bind a verified chat tool result to the same review contract as MCP.

        Called while the read snapshot is still open. Never use an independently
        fetched revision, model-selected commit label or publisher for preview.
        """
        git = self._standalone
        if not git or PendingActionService.verify_pending_action(action):
            raise RuntimeProtocolError("VALIDATION_FAILED", "invalid chat preview")
        plan = MutationPlan.from_spec(action["execution_spec"]["mutation_plan"])
        if not plan.preconditions or not 1 <= len(plan.operations) <= MAX_OPERATIONS:
            raise RuntimeProtocolError("VALIDATION_FAILED", "invalid chat write set")
        operations = [
            {"kind": op.kind, "diff": op.text or op.old_text or op.kind}
            for op in plan.operations
        ]
        result = self._review(
            workspace, git.config, owner, git.binding.branch, "",
            replace(plan, commit_message="chore(ledger): apply change set"),
            operations, action["validation"], chat_action=action,
        )
        if result.get("status") != "approval_required":
            raise RuntimeProtocolError("VALIDATION_FAILED", "cannot render chat preview")
        return result["action"]

    def _review(
        self,
        workspace: str,
        config: LedgerConfig,
        owner: str,
        branch: str,
        head_sha: str,
        sealed_plan: MutationPlan,
        operations: list[dict[str, Any]],
        validation: dict[str, Any],
        *,
        chat_action: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sealed = sealed_plan.to_spec()
        base_head = head_sha or _head_sha(workspace, self._git_env)
        review: dict[str, Any] = {
            "title": "Review ledger change set",
            "owner": owner,
            "branch": branch,
            "base_head_sha": base_head,
            "operations": operations,
            "validation": validation,
            "target_files": sorted(
                {
                    operation.target_file
                    for operation in sealed_plan.operations
                    if operation.target_file
                }
                | {sidecar_target_file(config)}
            ),
        }
        if self._standalone:
            # Use the same replay, formatting and final checks as approval.
            # This request owns a disposable workspace. No Git ref is changed.
            capture = StandaloneReview(self._standalone.local_git_env)
            _, _, invalid = MutationExecutor().apply_and_publish(
                workspace, sealed_plan, "", capture, config=config
            )
            if invalid or not capture.diff:
                return runtime_error("VALIDATION_FAILED", "could not prepare exact changes")
            review.update(diff=capture.diff, target_files=capture.paths)
        display: dict[str, Any] = {"kind": "change_set_preview", "review": review}
        if chat_action:
            display.update(summary=review["title"], diff=review["diff"])
        continuation = chat_action or {}
        action_payload = asdict(
            PendingActionService.create_pending_action(
                action_type="change_set",
                execution_spec={
                    "mutation_plan": sealed,
                    "runtime_binding": {
                        "owner": owner,
                        "branch": branch,
                        **(
                            {"deployment": self._standalone.binding.model_dump()}
                            if self._standalone else {"ledger": asdict(config)}
                        ),
                        "base_head_sha": base_head,
                    },
                },
                display=display,
                validation=validation,
                continue_after_approval=continuation.get("continue_after_approval", False),
                continuation_reason=continuation.get("continuation_reason", ""),
                next_intent_summary=continuation.get("next_intent_summary", ""),
            )
        )
        if self._standalone:
            action_payload["runtime_seal"] = self._action_seal(action_payload)
        return {
            "status": "approval_required",
            "action": action_payload,
            "review": review,
            "plan_digest": _canonical_digest(sealed),
            "base_head_sha": base_head,
        }

    def _build_operation(
        self,
        operation: object,
        workspace: str,
        config: LedgerConfig,
        whitelist: list[str] | None,
        *,
        operation_index: int = 0,
    ) -> PreparedMutation:
        command = operation_arguments(operation, whitelist, operation_index=operation_index)
        prepared = self._registry.get(command.handler_key).build(workspace, config, **command.kwargs)
        if isinstance(prepared, (InvariantViolation, ValidationFailed)):
            code = (
                prepared.invariant if isinstance(prepared, InvariantViolation) else prepared.status
            )
            raise RuntimeProtocolError(
                "VALIDATION_FAILED" if self._standalone else code,
                "structured operation failed deterministic policy",
                details={
                    "path": f"operations[{operation_index}]",
                    "operation_index": operation_index,
                    "remediation": (
                        "Resolve the deterministic policy error using bounded ledger read "
                        "tools, then prepare a corrected payload. Use only exact account "
                        "names returned by account lookup; never guess an unresolved account."
                    ),
                },
            )
        advisory = prepared.preview_fields.get("advisory")
        if self._standalone and isinstance(advisory, dict) and advisory.get("warning") == "VALUE_CHANGED":
            prepared = replace(prepared, display_fields={
                **prepared.display_fields,
                "warning": f"VALUE_CHANGED — {advisory['note']}",
            })
        if command.review_reason is not None:
            prepared = replace(
                prepared,
                display_fields={**prepared.display_fields, "review_reason": command.review_reason},
                validation_fields={**prepared.validation_fields, "review_reason": command.review_reason},
            )
        return prepared


def _escape_bql(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _head_sha(workspace: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=workspace, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", result.stdout.strip()):
        raise RuntimeProtocolError("REPOSITORY_HEAD_UNAVAILABLE", "repository head is unavailable")
    return result.stdout.strip()
