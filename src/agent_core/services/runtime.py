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
import re
import secrets
import subprocess
import time
from dataclasses import asdict, replace
from datetime import date
from typing import Any, get_args

from ..context import agent_request_id
from .approvals.contracts import PendingActionService, digest_payload
from .ledger_calendar import context_day
from .ledger_guide import guide_review, prepare_guide, read_guide
from .ledger_tools.binding import runtime_binding
from .ledger_tools.candidate import Proposal
from .ledger_tools.catalog import (
    MAX_ACTION_BYTES,
    MAX_ARGUMENT_BYTES,
    MAX_OPERATIONS,
    GuideChange,
    parse,
    require_bound,
)
from .ledger_tools.service import LedgerSession
from .mutations.executor import MutationExecutor
from .mutations.plans import MutationPlan
from .mutations.publisher import publication_failure
from .operations.blocking import run_blocking
from .operations.lifecycle import (
    PreflightMode,
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspacePluginError,
    WorkspaceSetupRequiredError,
)
from .runtime_protocol import (
    LedgerOperation,
    RuntimeExecuteRequest,
    RuntimeLedger,
    RuntimeProtocolError,
    RuntimeRepo,
    StandaloneExecuteRequest,
    runtime_error,
)
from .standalone_git import (
    BranchUnavailableError,
    LayoutError,
    SourceChangedError,
    StandaloneGitService,
)
from .standalone_review import StandaloneReview
from .types import LedgerConfig
from .workspace import GitService

__all__ = [
    "MAX_ARGUMENT_BYTES",
    "MAX_OPERATIONS",
    "PrivateLedgerRuntime",
    "RuntimeExecuteRequest",
    "RuntimeLedger",
    "RuntimeProtocolError",
    "RuntimeRepo",
    "StandaloneExecuteRequest",
]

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
            management_id=payload.management_id,
        )
    except ValueError as exc:
        raise RuntimeProtocolError(
            "LEDGER_CONFIG_INVALID", "ledger configuration is invalid"
        ) from exc


class PrivateLedgerRuntime:
    """Execute the private protocol on one isolated, branch-bound workspace."""

    def __init__(self, lifecycle: RequestWorkspaceLifecycle):
        self._lifecycle = lifecycle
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
            grant = request.management_id if git.write_available else None
            config = replace(git.config, management_id=grant)
            return git.binding.branch, config, git.cache_identity, None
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
        require_bound(request.arguments, MAX_ARGUMENT_BYTES, code="INPUT_TOO_LARGE")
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
            if not config.managed and request.operation in {
                "ledger_simulate", "prepare_change_set", "prepare_guide_change", "apply_sealed_plan",
            }:
                return runtime_error("WRITE_DISABLED", "No approved write area")
            if request.operation == "apply_sealed_plan":
                return self._apply_sealed(request, branch, config)
            with self._lifecycle.open(
                repo_url=repo_url,
                token=token,
                user_id=request.user_id,
                branch=branch,
                github_repository_id=(
                    request.repo.github_repository_id
                    if isinstance(request, RuntimeExecuteRequest) else None
                ),
                prefix="bean_runtime_",
                read_recent=(
                    self._standalone is None
                    and request.operation not in {"preflight", "ledger_status", "prepare_guide_change"}
                    and "expected_head_sha" not in request.arguments
                ),
                admitted_at=admitted_at,
                preflight_mode=PreflightMode.VALIDATE_ONLY,
                reuse_read=request.operation in {
                    "identify_binding", "preflight", "ledger_status", "ledger_accounts",
                    "ledger_directives", "ledger_get_directive", "ledger_inventory", "ledger_query",
                },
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
                            "preflight": response["preflight"],
                            "capabilities": [
                                operation for operation in get_args(LedgerOperation)
                                if config.managed or operation not in {
                                    "ledger_simulate", "prepare_change_set",
                                    "prepare_guide_change", "apply_sealed_plan",
                                }
                            ],
                        }
                        response["source"] = {
                            "kind": self._standalone.source_kind,
                            "entry_path": config.entry_path,
                            "sidecar_write_dir": config.layout()["sidecar_write_dir"],
                            "write_access": "unknown" if self._standalone.write_available
                            else "read",
                        }
                        if request.operation == "identify_binding":
                            return response
                        response.update({"head_sha": head_sha, "branch": branch, "review_diff": True})
                    status = response["preflight"]["status"]
                    if config.managed and status in {"CLEAN", "BALANCE_ERRORS"}:
                        response["guide"] = read_guide(
                            prepared.path, config, head_sha,
                            include=request.arguments.get("include_guide", False),
                            env=self._git_env,
                        )
                        if status == "BALANCE_ERRORS" and "editable" in response["guide"]:
                            response["guide"]["editable"] = False
                    return response
                if preflight is None or (
                    preflight.status != "CLEAN"
                    and (not preflight.balance_errors_only or request.operation == "prepare_guide_change")
                ):
                    return runtime_error("LEDGER_INVALID", "ledger preflight did not pass")
                if request.operation == "prepare_guide_change":
                    if getattr(preflight, "validation_unchecked", False):
                        return runtime_error("UNSUPPORTED_VALIDATION_MODE", "Raw processing is read-only")
                    expected = request.arguments.get("expected_head_sha")
                    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{40}", expected):
                        raise RuntimeProtocolError("INVALID_ARGUMENTS", "expected_head_sha is invalid")
                    if expected != head_sha:
                        return runtime_error("CONCURRENT_REVISION", "read the current revision and prepare again")
                    result = self._prepare_guide(request, prepared.path, config, branch, head_sha)
                else:
                    session = LedgerSession(
                        prepared.path, config, head_sha, branch, git_env=self._git_env,
                        as_of=context_day(preflight.ledger_meta),
                    )
                    result = session.invoke(request.operation, request.arguments)
                    if isinstance(result, Proposal):
                        result = self._review(
                            prepared.path, config, request.user_id, branch, head_sha, result,
                            repo_url=repo_url,
                        )
                result["head_sha"] = head_sha
                result["branch"] = branch
                return result
        except RuntimeProtocolError as exc:
            if exc.code == "CONCURRENT_REVISION":
                return runtime_error(exc.code, str(exc))
            raise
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
        # Private discovery has no use for raw validator output or account facts.
        status = "ERROR"
        if preflight and (preflight.status == "CLEAN" or preflight.balance_errors_only):
            if getattr(preflight, "validation_unchecked", False):
                status = "UNCHECKED"
            else:
                status = "CLEAN" if preflight.status == "CLEAN" else "BALANCE_ERRORS"
        return {
            "status": "ok" if status != "ERROR" else "error",
            "branch": branch,
            "head_sha": head_sha,
            "ledger": config.layout(),
            "preflight": {"status": status},
        }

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
        # Undo is an owner-only transport command. Never include it in any tool schema.
        arguments = request.arguments.copy()
        undo_parent = arguments.pop("undo_parent_sha", None)
        args = parse("prepare_guide_change", arguments)
        assert isinstance(args, GuideChange)
        command = args.command()
        if "undo_parent_sha" in request.arguments:
            command["undo_parent_sha"] = undo_parent
        change = prepare_guide(workspace, config, head, command, self._git_env)
        if change is None:
            return {"status": "ok", "unchanged": True}
        capture = guide_review(change, self._git_env)
        change.apply(workspace, config, head, capture, self._git_env)
        owner = request.user_id
        _, _, repo_url, _ = self._target(request)
        binding = runtime_binding(
            owner, branch, head, config, repo_url,
            self._standalone.binding.model_dump() if self._standalone else None,
        )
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
        expected_binding = runtime_binding(
            request.user_id, branch, base_head, config, repo_url,
            self._standalone.binding.model_dump() if self._standalone else None,
        )
        if execution_spec.get("runtime_binding") != expected_binding:
            raise RuntimeProtocolError(
                "PROPOSAL_BINDING_MISMATCH", "sealed action target configuration does not match request"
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
                if not plan.preconditions or not plan.output_digest or not 1 <= len(plan.operations) <= MAX_OPERATIONS:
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
            github_repository_id=(
                request.repo.github_repository_id
                if isinstance(request, RuntimeExecuteRequest) else None
            ),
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
            if prepared.preflight is None or getattr(prepared.preflight, "validation_unchecked", False) or (
                prepared.preflight.status != "CLEAN"
                and (guide or not prepared.preflight.balance_errors_only)
            ):
                return runtime_error("LEDGER_INVALID", "ledger preflight did not pass")
            publisher = self._lifecycle._git_service
            approved = action.get("display", {}).get("review", {}).get("diff")
            if not isinstance(approved, str) or not approved:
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
                if validation_error == "MUTATION_PRECONDITION_FAILED":
                    raise RuntimeProtocolError("PROPOSAL_INTEGRITY_FAILED", "reviewed output changed")
                if validation_error:
                    return runtime_error("LEDGER_INVALID", "approved mutation failed final validation")
            if failure := publication_failure(publication, base_head):
                return runtime_error(failure, "publication requires verification", retryable=False)
            commit_sha = publication["commit_sha"]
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

    def seal_chat_preview(
        self, workspace: str, owner: str, action: dict[str, Any],
        *, management_id: str | None = None,
    ) -> dict[str, Any]:
        """Bind a verified chat tool result to the same review contract as MCP.

        Called while the read snapshot is still open. Never use an independently
        fetched revision, model-selected commit label or publisher for preview.
        """
        git = self._standalone
        if not git or not management_id or PendingActionService.verify_pending_action(action):
            raise RuntimeProtocolError("VALIDATION_FAILED", "invalid chat preview")
        plan = MutationPlan.from_spec(action["execution_spec"]["mutation_plan"])
        if not plan.preconditions or not 1 <= len(plan.operations) <= MAX_OPERATIONS:
            raise RuntimeProtocolError("VALIDATION_FAILED", "invalid chat write set")
        display = action["display"]
        head = _head_sha(workspace, self._git_env)
        if not plan.output_digest or action["execution_spec"].get("base_head_sha") != head:
            raise RuntimeProtocolError("CONCURRENT_REVISION", "chat preview revision changed")
        proposal = Proposal(
            plan, display["items"], action["validation"], display["impact"],
            display["diff"], display["target_files"],
        )
        result = self._review(
            workspace, replace(git.config, management_id=management_id), owner,
            git.binding.branch, head, proposal, chat_action=action,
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
        proposal: Proposal,
        *,
        repo_url: str = "",
        chat_action: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        sealed = proposal.plan.to_spec()
        base_head = head_sha
        validation = proposal.validation
        review: dict[str, Any] = {
            "title": "Review ledger change set",
            "owner": owner,
            "branch": branch,
            "base_head_sha": base_head,
            "operations": proposal.items,
            "validation": validation,
            "target_files": proposal.paths,
            "diff": proposal.diff,
            "impact": proposal.changes,
        }
        if self._standalone:
            # Use the same replay, formatting and final checks as approval.
            # This request owns a disposable workspace. No Git ref is changed.
            capture = StandaloneReview(self._standalone.local_git_env)
            _, _, invalid = MutationExecutor().apply_and_publish(
                workspace, proposal.plan, "", capture, config=config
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
                    "runtime_binding": runtime_binding(
                        owner, branch, base_head, config, repo_url,
                        self._standalone.binding.model_dump() if self._standalone else None,
                    ),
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
        require_bound(action_payload, MAX_ACTION_BYTES)
        return {
            "status": "approval_required",
            "action": action_payload,
            "review": review,
            "plan_digest": _canonical_digest(sealed),
            "base_head_sha": base_head,
        }


def _head_sha(workspace: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=workspace, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode != 0 or not re.fullmatch(r"[0-9a-f]{40}", result.stdout.strip()):
        raise RuntimeProtocolError("REPOSITORY_HEAD_UNAVAILABLE", "repository head is unavailable")
    return result.stdout.strip()
