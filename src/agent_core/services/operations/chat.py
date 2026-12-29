"""Chat streaming operation over an isolated ledger workspace."""

import logging
import time
from collections.abc import Callable
from contextlib import aclosing
from datetime import date
from typing import Any, AsyncGenerator

from ..activity import ActivityEmitter
from ..ledger_calendar import context_day
from ..ledger_tools.binding import bind_hosted_preview, checkout_revision, hosted_chat_binding
from ..types import LedgerConfig
from .blocking import run_blocking
from .lifecycle import (
    PreflightMode,
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
    WorkspaceSetupRequiredError,
)

logger = logging.getLogger(__name__)


def _processing(run_id: str, state: str, label: str) -> dict[str, Any]:
    chunk = {
        "type": "processing_state",
        "run_id": run_id,
        "state": state,
        "label": label,
        "ledger_mutation_state": "read_only",
        "requires_user_action": False,
        "is_task_complete": state == "failed",
        "require_user_input": False,
        "content": "",
    }
    if state == "failed":
        chunk["outcome_summary"] = "No changes were made."
    return chunk


def _validation(
    emitter: ActivityEmitter, state: str, text: str, detail: str | None = None
) -> dict[str, Any]:
    return emitter.emit(
        category="validation",
        state=state,
        phase="preflight",
        actor="validator",
        visibility="timeline",
        display_key=f"agent.preflight.{state}",
        fallback_text=text,
        safe_detail_summary=detail,
    )


class ChatOperationHandler:
    """Own chat preflight, agent streaming, and protocol-event translation."""

    def __init__(
        self,
        agent,
        lifecycle: RequestWorkspaceLifecycle,
        *,
        branch: str | None = None,
        seal_preview: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self._agent = agent
        self._lifecycle = lifecycle
        self._branch = branch
        self._seal_preview = seal_preview

    async def run(
        self,
        *,
        workspace_path: str | None,
        repo_url: str,
        token: str | None,
        agent_run_id: str | None,
        user_id: str,
        request_id: str | None,
        api_key: str,
        model: str,
        query: str,
        conversation_meta: dict[str, Any] | None,
        messages: list[dict[str, Any]],
        ledger_config: LedgerConfig | None = None,
        branch: str | None = None,
        github_repository_id: str | None = None,
        as_of: date | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        start_time = time.monotonic()
        day = as_of or context_day()
        checkout_branch = self._branch or branch
        conversation_meta = conversation_meta or {}
        published = conversation_meta.get("published_revision")
        fresh = bool(published or conversation_meta.get("guide_context"))
        run_id = agent_run_id or request_id or "agent-run"
        emitter = ActivityEmitter(run_id=run_id)

        try:
            yield emitter.emit(
                category="run",
                state="started",
                phase="dispatch",
                actor="orchestrator",
                visibility="timeline",
                display_key="agent.run.started",
                fallback_text="Starting the agent run",
            )
            logger.info(
                "orchestrator setup user_id=%s request_id=%s",
                user_id,
                request_id,
            )

            yield emitter.emit(
                category="git",
                state="started",
                phase="sync",
                actor="orchestrator",
                visibility="details",
                display_key="agent.git.sync_started",
                fallback_text="Preparing the ledger workspace",
            )
            yield _processing(run_id, "syncing_workspace", "Syncing your ledger")

            async with self._lifecycle.open_async(
                repo_url=repo_url,
                token=token,
                user_id=user_id,
                prefix="bean_workspace_",
                branch=checkout_branch,
                github_repository_id=github_repository_id,
                fresh_default=checkout_branch is None and fresh,
                read_recent=self._branch is None and not fresh,
                preflight_mode=PreflightMode.NONE,
                reuse_read=True,
                ledger_config=ledger_config,
                workspace_path=workspace_path,
            ) as prepared:
                # The host observed publication, but a second push may already
                # have replaced the snapshot. Never continue on a different one.
                if published:
                    head, current_branch = await run_blocking(checkout_revision, prepared.path)
                    if head != published or (checkout_branch and checkout_branch != current_branch):
                        yield {
                            "type": "fatal", "code": "CONCURRENT_REVISION",
                            "message": "Published revision is no longer current.",
                        }
                        return
                yield emitter.emit(
                    category="git",
                    state="completed",
                    phase="sync",
                    actor="orchestrator",
                    visibility="details",
                    display_key="agent.git.sync_completed",
                    fallback_text="Ledger workspace is ready",
                )
                yield _validation(emitter, "started", "Checking ledger setup")
                yield _processing(run_id, "validating_ledger", "Checking ledger health")
                prepared = await run_blocking(
                    self._lifecycle.preflight,
                    prepared.path,
                    mode=PreflightMode.VALIDATE,
                    ledger_config=ledger_config,
                    as_of=day,
                )
                preflight = prepared.preflight
                if preflight is None or (
                    preflight.status != "CLEAN"
                    and not preflight.balance_errors_only
                ):
                    yield _validation(emitter, "failed", "Ledger validation failed")
                    yield _processing(run_id, "failed", "Ledger validation failed")
                    yield {
                        "type": "fatal", "code": "PREFLIGHT_FAILED",
                        "message": "Ledger validation failed.",
                    }
                    return
                if preflight.validation_unchecked:
                    yield _validation(
                        emitter, "failed", "Raw mode skips balance checks. Reading only.",
                    )
                elif preflight.balance_errors_only:
                    yield _validation(
                        emitter, "failed",
                        "Balance assertions failed. Derived balances are unreconciled.",
                    )
                else:
                    yield _validation(emitter, "completed", "Ledger setup passed validation")

                runtime_binding = None
                if guide := conversation_meta.get("guide_context"):
                    from ...workflow.guide import resolve_guide

                    try:
                        if (ledger_config and not ledger_config.managed):
                            raise ValueError("No approved guide")
                        if preflight.validation_unchecked or conversation_meta.get(
                            "account_whitelist"
                        ):
                            raise ValueError("Scoped or unchecked ledger")
                        text, editable = await run_blocking(
                            resolve_guide, prepared.path, ledger_config, guide,
                            getattr(self._lifecycle._git_service, "local_git_env", None),
                        )
                        if self._seal_preview and guide["branch"] != self._branch:
                            raise ValueError("Guide branch changed")
                        if not self._seal_preview:
                            runtime_binding = await run_blocking(
                                hosted_chat_binding,
                                prepared.path, user_id, repo_url, ledger_config,
                            )
                            if not runtime_binding or (
                                runtime_binding["base_head_sha"] != guide["head_sha"]
                                or runtime_binding["branch"] != guide["branch"]
                            ):
                                raise ValueError("Guide revision changed")
                    except Exception:
                        yield {
                            "type": "fatal", "code": "MODEL_GUIDE_CONFLICT",
                            "message": "Ledger memory changed. Refresh before sending.",
                        }
                        return
                    conversation_meta = {
                        **conversation_meta, "guide_text": text,
                        "guide_editable": editable and preflight.status == "CLEAN",
                    }
                last_requires_user_input = False
                pending_history_snapshot: dict[str, Any] | None = None
                yield _processing(run_id, "working", "Working on your request")
                agent_stream = self._agent.stream(
                    query=query,
                    prior=messages,
                    conversation_meta=conversation_meta,
                    api_key=api_key,
                    model=model,
                    workspace=prepared.path,
                    whitelist=conversation_meta.get("account_whitelist"),
                    ledger_config=ledger_config,
                    ledger_context=preflight,
                    activity_emitter=emitter,
                )
                async with aclosing(agent_stream):
                    async for chunk in agent_stream:
                        if chunk.get("type") == "fatal":
                            yield chunk
                            return
                        if pending_history_snapshot is not None:
                            raise ValueError("Unexpected event after final snapshot")
                        if chunk.get("type") == "history_snapshot":
                            pending_history_snapshot = {**chunk, "run_id": run_id}
                            continue
                        if (chunk.get("type") == "approval_required"
                                and ledger_config and not ledger_config.managed):
                            yield {
                                "type": "fatal", "code": "WRITE_DISABLED",
                                "message": "No approved write area",
                            }
                            return
                        if self._seal_preview and chunk.get("type") == "approval_required":
                            action = await run_blocking(
                                self._seal_preview, prepared.path, user_id, chunk["pending_action"]
                            )
                            chunk = {**chunk, "pending_action": action}
                        elif chunk.get("type") == "approval_required":
                            pending = chunk["pending_action"]
                            head = pending.get("execution_spec", {}).get("base_head_sha")
                            if head and not runtime_binding:
                                runtime_binding = await run_blocking(
                                    hosted_chat_binding,
                                    prepared.path, user_id, repo_url, ledger_config,
                                )
                            if head and (
                                not runtime_binding or head != runtime_binding["base_head_sha"]
                            ):
                                raise ValueError("Preview revision changed")
                            if runtime_binding:
                                action = bind_hosted_preview(pending, runtime_binding)
                                chunk = {**chunk, "pending_action": action}
                        if chunk.get("require_user_input"):
                            last_requires_user_input = True
                        yield chunk
                if pending_history_snapshot is None:
                    raise ValueError("Missing final snapshot")
                yield emitter.emit(
                    category="run",
                    state="awaiting_input" if last_requires_user_input else "completed",
                    phase="completed" if not last_requires_user_input else "preview",
                    actor="orchestrator",
                    visibility="timeline",
                    display_key=(
                        "agent.run.awaiting_input"
                        if last_requires_user_input
                        else "agent.run.completed"
                    ),
                    fallback_text=(
                        "Waiting for your confirmation"
                        if last_requires_user_input
                        else "Agent run completed"
                    ),
                    display_args={"duration_ms": int((time.monotonic() - start_time) * 1000)},
                )
                yield pending_history_snapshot

        except Exception as error:
            code = "INTERNAL_ERROR"
            message = "Could not prepare the ledger workspace."
            if isinstance(error, WorkspaceSetupRequiredError):
                logger.error("Preflight validation failed: SETUP_REQUIRED")
                code = "SETUP_REQUIRED"
                label = "Ledger validation needs attention"
                yield _validation(
                    emitter, "failed", "Ledger setup needs attention", "Setup is incomplete"
                )
            elif isinstance(error, WorkspaceGitError):
                logger.error(
                    "Git error during orchestration code=%s error_type=%s",
                    error.code,
                    type(error.__cause__).__name__,
                )
                code = error.code
                label = "Could not sync your ledger"
                yield emitter.emit(
                    category="git",
                    state="failed",
                    phase="sync",
                    actor="orchestrator",
                    visibility="timeline",
                    display_key="agent.git.sync_failed",
                    fallback_text="Could not prepare the ledger workspace",
                )
            else:
                busy = isinstance(error, WorkspaceCacheBusyError)
                if busy:
                    logger.error(
                        "Cache lock timeout in run() user_id=%s request_id=%s",
                        user_id,
                        request_id,
                    )
                    label = "Could not prepare your request"
                else:
                    logger.error("Orchestrator error error_type=%s", type(error).__name__)
                    message = "Agent request failed."
                    label = "Could not complete your request"
                yield emitter.emit(
                    category="run",
                    state="failed",
                    phase="dispatch",
                    actor="orchestrator",
                    visibility="timeline",
                    display_key="agent.run.failed",
                    fallback_text="Agent run failed",
                    safe_detail_summary="Workspace cache is busy" if busy else None,
                )
            yield _processing(run_id, "failed", label)
            yield {"type": "fatal", "code": code, "message": message}
