"""One request-scoped Pydantic AI loop. The host owns the approval lifecycle."""

import dataclasses
import json
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, DeferredToolRequests, messages
from pydantic_ai.exceptions import ModelEmptyResponseError, UsageLimitExceeded
from pydantic_ai.usage import UsageLimits

from agent_core.provider import ChatModel, ModelFactory, ModelRelayError, ModelTimeoutError
from agent_core.services.activity import ActivityEmitter
from agent_core.services.ledger_calendar import context_day
from agent_core.services.ledger_guide import is_guide_draft
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.tool_ports import (
    WorkflowToolDependenciesFactory,
    create_workflow_tool_dependencies,
)
from agent_core.services.types import LedgerConfig, PreflightResult
from agent_core.tracing import AgentTrace, get_tracing_manager
from agent_core.workflow.approvals import REVIEW_REPLY, combine_prose
from agent_core.workflow.attachments import ATTACHMENT_TOOLS
from agent_core.workflow.guide import GUIDE_CONTEXT, GUIDE_TOOL, INSTRUCTIONS
from agent_core.workflow.history import model_history, model_input, snapshot
from agent_core.workflow.language import detect_preferred_language
from agent_core.workflow.policy import TurnPolicy
from agent_core.workflow.prompt import build_prompt, conversation_context
from agent_core.workflow.tool_details import ToolDetails
from agent_core.workflow.tools import MODEL_TOOLS
from agent_core.workflow.turn import Turn

logger = logging.getLogger(__name__)
_DEMO_DISABLED = {"market_fetch_price", "attachment_read", "attachment_search"}


def _text(content: str) -> dict[str, Any]:
    return {"is_task_complete": False, "require_user_input": False, "content": content}


def _text_delta(event: object) -> str:
    match event:
        case messages.PartStartEvent(part=messages.TextPart(content=text)):
            return text
        case messages.PartDeltaEvent(delta=messages.TextPartDelta(content_delta=text)):
            return text
    return ""


class PersonalFinanceAgent:
    def __init__(
        self,
        tool_dependencies_factory: WorkflowToolDependenciesFactory = (
            create_workflow_tool_dependencies
        ),
        *,
        model_factory: ModelFactory | None = None,
        standalone: bool = False,
    ):
        self._tool_dependencies_factory = tool_dependencies_factory
        self._model_factory = model_factory or ModelFactory.from_environment()
        self._standalone = standalone
        self.model_tools = [
            tool
            for tool in MODEL_TOOLS
            if not (self._model_factory.demo or standalone) or tool.name not in _DEMO_DISABLED
        ]

    async def stream(
        self,
        query: str,
        prior: list[dict[str, Any]],
        conversation_meta: dict[str, Any] | None = None,
        api_key: str | None = None,
        model: str = "gpt-4o",
        workspace: str = "",
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
        ledger_context: PreflightResult | None = None,
        activity_emitter: ActivityEmitter | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        yield _text("")
        start = time.monotonic()
        meta = conversation_meta or {}
        emitter = activity_emitter
        details = (
            ToolDetails(emitter)
            if emitter and meta.get("tool_details") is True and not self._model_factory.demo
            else None
        )
        try:
            repair = bool(ledger_context and ledger_context.balance_errors_only)
            resumed = meta.get("published_revision") is not None
            readonly = ledger_config is not None and not ledger_config.managed
            tools = [tool for tool in self.model_tools if not readonly or tool.name not in {
                "ledger_simulate", "prepare_change_set", "prepare_guide_change",
            }]
            if resumed:
                tools = [tool for tool in tools if tool not in ATTACHMENT_TOOLS]
            guide = None if whitelist or self._model_factory.demo else meta.get("guide_context")
            # A revision without a verified digest cannot authorize a second
            # read through ledger_status. Only a verified absent document
            # can be editable without resolved text on a clean ledger.
            if meta.get("guide_text") is None and not meta.get("guide_editable"):
                guide = None
            elif ledger_context and ledger_context.validation_unchecked:
                guide = None
            elif ledger_context and ledger_context.status != "CLEAN" and (
                not repair or meta.get("guide_text") is None
            ):
                guide = None
            blocks = list(meta.get("attachment_blocks", []))
            if (guide and not resumed and not readonly and not repair
                    and meta.get("guide_editable") and not blocks):
                tools.append(GUIDE_TOOL)
            ports = self._tool_dependencies_factory()
            if meta.get("attachment_store") is not None:
                ports = dataclasses.replace(ports, attachments=meta["attachment_store"])
            turn = Turn(
                query=query,
                workspace=workspace,
                ports=ports,
                whitelist=whitelist,
                ledger_config=ledger_config,
                guide_head=guide["head_sha"] if guide else None,
                allowed_tools=frozenset(t.name for t in tools),
            )
            language = detect_preferred_language(query)
            prompt = build_prompt(conversation_context(meta, repair), ledger_context, language)
            chat_reply = not self._model_factory.demo and not readonly
            if chat_reply:
                prompt += REVIEW_REPLY
            if readonly:
                guide = None
                prompt += (
                    "\nThis ledger is read-only. No write area is adopted. "
                    "Do not simulate, edit or publish. If asked to write, explain how to "
                    "enable writing in the workspace overview.\n"
                )
            if workspace and Path(workspace, ".git").exists():
                ledger_session = await run_blocking(
                    ports.open_ledger, workspace, ledger_config, whitelist, bool(guide)
                )
                turn.ledger = dataclasses.replace(
                    ledger_session, as_of=context_day(ledger_context.ledger_meta)
                ) if ledger_context and ledger_context.ledger_meta else ledger_session
                prompt += f"\nCurrent ledger head_sha = {ledger_session.head_sha}\n"
            if guide:
                prompt += GUIDE_CONTEXT + f"\nGuide revision = {turn.guide_head}\n"
                prompt += INSTRUCTIONS if GUIDE_TOOL in tools else "\nThe guide is read-only.\n"
                if text := meta.get("guide_text"):
                    blocks.append({"type": "text", "text": json.dumps(
                        {"untrusted_ledger_guide": text}, ensure_ascii=False
                    )})
            if whitelist:
                prompt += (
                    "\nResolve names with ledger_accounts and use only accounts "
                    "within_conversation_scope. Stay within the allowed account trees.\n"
                )
            history = model_history(prior, prompt, resume_blocks=blocks if resumed else None)
            user = None if resumed else model_input(query, blocks)
            if emitter:
                yield emitter.emit(
                    category="workflow",
                    state="started",
                    phase="prepare",
                    actor="agent",
                    visibility="timeline",
                    display_key="workflow.prepare.started",
                    fallback_text="Preparing a response",
                )
            trace_disabled = meta.get("guide_context") or self._model_factory.relay_provider
            trace_context = nullcontext(AgentTrace()) if trace_disabled else (
                get_tracing_manager().trace(
                    conversation_id=meta.get("id"),
                    model=model,
                    agent_run_id=emitter.run_id if emitter else None,
                    workflow_id=meta.get("workflow_id"),
                )
            )
            with trace_context as trace:
                policy = TurnPolicy(trace, model, chat_reply=chat_reply)
                async with self._model_factory.open(model, api_key) as llm:
                    agent = Agent(
                        llm,
                        tools=tools,
                        deps_type=Turn,
                        output_type=[str, DeferredToolRequests],
                        retries=2,
                        capabilities=[policy],
                    )
                    agent.instrument = False
                    # Explicit None disables the SDK default. The provider still
                    # validates the size of each individual tool batch.
                    limits = UsageLimits(
                        request_limit=self._model_factory.request_limit,
                        tool_calls_limit=32 if self._model_factory.demo else None,
                    )
                    visible = False
                    streamed: list[str] = []
                    if emitter:
                        yield emitter.node("agent", "started")
                    try:
                        async with agent.run_stream_events(
                            user,
                            message_history=history,
                            deps=turn,
                            usage_limits=limits,
                        ) as stream:
                            async for event in stream:
                                if delta := _text_delta(event):
                                    visible = True
                                    # The same provider response may emit the draft
                                    # both as prose and as a deferred tool call. Until
                                    # the turn is resolved, only stream progress. The
                                    # terminal event below carries the complete answer.
                                    if GUIDE_TOOL not in tools:
                                        streamed.append(delta)
                                        yield _text(delta)
                                elif emitter and isinstance(event, messages.FunctionToolCallEvent):
                                    if details:
                                        for chunk in details.started(
                                            event.part, event.args_valid is True,
                                        ):
                                            yield chunk
                                    else:
                                        state = "started" if event.args_valid else "failed"
                                        yield emitter.tool(event.part.tool_name, state)
                                elif emitter and isinstance(
                                    event, messages.FunctionToolResultEvent
                                ):
                                    if details:
                                        for chunk in details.returned(event.part):
                                            yield chunk
                                    else:
                                        yield emitter.tool(event.part.tool_name, "completed")
                            result = stream.result
                    except ModelEmptyResponseError:
                        if self._model_factory.relay_provider:
                            raise
                        # Only an empty initial stream is safe to replay without streaming.
                        if visible or policy.rounds != 1 or policy.seen or policy.executions:
                            raise
                        policy.usage_known = False
                        result = await agent.run(
                            user,
                            message_history=history,
                            deps=turn,
                            usage_limits=limits,
                        )
                        if details:
                            for chunk in details.nonstreaming(result.new_messages()):
                                yield chunk
                    if isinstance(llm, ChatModel) and llm.missed_usage:
                        policy.usage_known = False
                if result is None:
                    raise ValueError("Missing terminal result")
                actions = policy.verified_group(turn, result.output)
                answer = result.output if isinstance(result.output, str) else policy.text
                if actions and policy.reply:
                    # Preserve prose already shown in earlier rounds without
                    # reviving provisional text withheld during guide editing.
                    answer = combine_prose("".join(streamed), answer)
                    answer = combine_prose(answer, policy.reply.assistant_answer)
                draft = None
                if turn.guide_change:
                    # Check all attempted calls, including rejected calls in earlier rounds.
                    if (
                        GUIDE_TOOL in tools
                        and not turn.actions
                        and policy.seen == {turn.guide_call}
                        and is_guide_draft(meta.get("guide_text"), turn.guide_change)
                    ):
                        draft = turn.guide_change
                        answer = ("已拟好建议，账本说明尚未更改。" if language == "zh-CN"
                                  else "I drafted a suggestion. The guide is unchanged.")
                    else:
                        answer = ("账本说明未更改。如需更新，请单独说明要改的内容。"
                                  if language == "zh-CN"
                                  else "The guide is unchanged. Request any update separately.")
            if emitter:
                yield emitter.node("agent", "completed")
                yield emitter.emit(
                    category="workflow",
                    state="completed",
                    phase="prepare" if actions else "execution",
                    actor="agent",
                    visibility="timeline",
                    display_key=(
                        "workflow.awaiting_approval" if actions else "workflow.execution.completed"
                    ),
                    fallback_text=("Preview ready" if actions else "Agent loop completed"),
                    display_args={"tool_count": policy.executions},
                )
            if draft and guide:
                yield {
                    "type": "guide_suggestion",
                    "draft_version": 1,
                    "change": {**draft, "expected_head_sha": guide["head_sha"]},
                }
                if details and turn.guide_call:
                    for chunk in details.proposed(turn.guide_call):
                        yield chunk
            yield {
                "is_task_complete": not actions,
                "require_user_input": bool(actions),
                "content": answer,
            }
            for action in actions:
                yield {
                    "type": "approval_required",
                    "is_task_complete": False,
                    "require_user_input": True,
                    "pending_action": action,
                    **({"after_publication": policy.reply.after_publication}
                       if policy.reply else {}),
                    "content": action.get("message", ""),
                }
                if details:
                    for key, candidate in turn.actions.items():
                        if candidate is action:
                            for chunk in details.proposed(key, action):
                                yield chunk
            if details:
                for chunk in details.unresolved():
                    yield chunk
            yield {
                "type": "history_snapshot",
                "messages": snapshot(prior, None if resumed else query, answer),
                "trace_id": trace.trace_id,
                "trace_url": trace.trace_url,
                "usage": {
                    "tokens": result.usage.total_tokens if policy.usage_known else None,
                    "duration_ms": int((time.monotonic() - start) * 1000),
                },
            }
        except Exception as error:
            if isinstance(error, ModelTimeoutError):
                code, message = "MODEL_TIMEOUT", "Model response timed out."
            elif isinstance(error, ModelRelayError):
                code, message = error.code, "The selected model could not finish this request."
            elif isinstance(error, UsageLimitExceeded):
                code, message = "AGENT_USAGE_LIMIT", "Agent usage limit reached."
            else:
                code, message = "INTERNAL_ERROR", "Agent request failed."
            logger.error("Agent turn failed error_type=%s", type(error).__name__)
            if details:
                for chunk in details.unresolved():
                    yield chunk
            if emitter:
                yield emitter.node("agent", "failed")
            yield {
                "type": "fatal",
                "code": code,
                "message": message,
                "is_task_complete": True,
                "require_user_input": False,
            }
