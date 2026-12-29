"""Turn invariants at SDK boundaries. No persistence or approval execution."""

import json
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from typing import Any

from pydantic import ValidationError
from pydantic_ai import ApprovalRequired, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, ModelResponse, SystemPromptPart
from pydantic_ai.models import ModelRequestContext
from pydantic_ai.tools import ToolDefinition

from agent_core.services.chat_metrics import current_work, model_round
from agent_core.tracing import AgentTrace

from .approvals import ReviewReply
from .read_progress import ReadProgress
from .turn import Turn


def _proposal_key(tool: str, args: dict[str, Any]) -> bytes | None:
    if tool != "prepare_change_set":
        return None
    payload = json.dumps([tool, args], sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).digest()


class TurnPolicy(AbstractCapability[Turn]):
    """Keep a record of raw intent *before* SDK tool validation and deferral."""

    def __init__(self, trace: AgentTrace, model: str, *, chat_reply: bool = True):
        self.trace = trace
        self.model = model
        self.prepares: dict[str, str] = {}
        self.seen: set[str] = set()
        self.rejected: dict[bytes, str | None] = {}
        self.reads = ReadProgress()
        self._warned = False
        self._mixed = False
        self._failed_previews = 0
        self.executions = 0
        self.rounds = 0
        self.text = ""
        self.chat_reply = chat_reply
        self.reply: ReviewReply | None = None
        self.usage_known = True

    async def prepare_tools(
        self, ctx: RunContext[Turn], tool_defs: list[ToolDefinition],
    ) -> list[ToolDefinition]:
        # Only the model sees the private response envelope. Never mutate the
        # reusable SDK definitions or the catalog exported to other clients.
        tools = []
        for tool in tool_defs:
            if self.chat_reply and tool.name == "prepare_change_set":
                schema = deepcopy(tool.parameters_json_schema)
                schema["properties"].update(ReviewReply.model_json_schema()["properties"])
                tool = replace(tool, parameters_json_schema=schema)
            tools.append(tool)
        return tools

    async def wrap_model_request(
        self, ctx: RunContext[Turn], *, request_context: ModelRequestContext, handler
    ) -> ModelResponse:
        if ctx.deps.actions or ctx.deps.guide_call:
            # A malformed batch must never become a smaller, apparently successful one.
            raise ValueError("Incomplete preparation")
        work = current_work.get()
        repeated, size = (
            self.reads.finish_round(request_context.messages[-1])
            if request_context.messages
            else (False, 0)
        )
        if repeated:
            if work:
                work.repeated_read_rounds += 1
            if self._warned:
                raise ValueError("Repeated ledger reads without progress")
            # Keep this steering message out of subsequent steps and public history.
            hint = SystemPromptPart(
                "The last ledger reads repeated unchanged evidence. Stop repeating them. "
                "Use the available evidence to answer or prepare the requested preview "
                "only if all required facts are established. Otherwise ask for clarification."
            )
            request_context.messages = [ModelRequest(parts=[hint]), *request_context.messages]
        self._warned = repeated
        self.rounds += 1
        if work:
            work.tool_result_bytes += size
        with model_round(), self.trace.generation(self.model):
            response = await handler(request_context)
        if response.finish_reason not in {"stop", "tool_call"}:
            raise ValueError("Incomplete response")
        self.usage_known &= bool(response.usage.total_tokens)
        self.text = response.text or ""
        self.prepares = {}
        for call in response.tool_calls:
            key = call.tool_call_id
            if not key or key in self.seen or call.tool_name not in (ctx.deps.allowed_tools or ()):
                raise ValueError("Unexpected tool call")
            self.seen.add(key)
            if call.tool_name in {"prepare_change_set", "prepare_guide_change"}:
                self.prepares[key] = call.tool_name
        self._mixed = bool(self.prepares and len(response.tool_calls) != 1)
        return response

    async def wrap_tool_execute(self, ctx, *, call, tool_def, args, handler) -> Any:
        # Do not evaluate a partial set when the model emits parallel preparations.
        if self._mixed and call.tool_call_id in self.prepares:
            return {
                "status": "repairable_error",
                "error": "separate_preparation_required",
                "remediation": "After completing reads, prepare all ledger edits in one call. "
                "Guide changes require a separate turn.",
            }
        if not isinstance(args, dict):
            raise ValueError("Invalid tool arguments")
        reply = None
        if self.chat_reply and call.tool_name == "prepare_change_set":
            # Neither answer text nor task state is ledger input. Changing just
            # the reply must not bypass the unchanged-candidate retry guard.
            args = args.copy()
            fields = {k: args.pop(k) for k in ReviewReply.model_fields if k in args}
            try:
                reply = ReviewReply.model_validate(fields)
            except ValidationError:
                self._failed_previews += 1
                if self._failed_previews > 3:
                    raise ValueError("Too many invalid previews") from None
                return {
                    "status": "repairable_error",
                    "error": "INVALID_ARGUMENTS",
                    "remediation": "Check after_publication and assistant_answer.",
                }
        fingerprint = _proposal_key(call.tool_name, args)
        if fingerprint is not None and fingerprint in self.rejected:
            previous = self.rejected[fingerprint]
            if previous is None:
                raise ValueError("Repeated invalid proposal")
            self.rejected[fingerprint] = None
            return {
                "status": "repairable_error",
                "error": "unchanged_rejected_input",
                "remediation": "Change the invalid input or ask for clarification. " + previous,
            }
        if fingerprint and self._failed_previews >= 3:
            raise ValueError("Too many invalid previews")
        self.executions += 1
        if (work := current_work.get()) is not None:
            work.tool_results += 1
        with self.trace.tool(call.tool_name):
            try:
                result = await handler(args)
                self.reads.record(tool_def, call.tool_call_id, args, result)
                if (
                    fingerprint is not None
                    and isinstance(result, dict)
                    and result.get("status") == "repairable_error"
                ):
                    self._failed_previews += 1
                    self.rejected[fingerprint] = result["remediation"]
                return result
            except ApprovalRequired as pause:
                # A successful host preview uses an SDK control exception.
                self.reply = reply
                deferred = pause
        raise deferred

    def verified_group(
        self, turn: Turn, output: str | DeferredToolRequests
    ) -> list[dict[str, Any]]:
        if isinstance(output, str):
            if turn.actions or turn.guide_call or self.prepares or not output.strip():
                raise ValueError("Missing approval or response")
            return []
        deferred = {call.tool_call_id: call.tool_name for call in output.approvals}
        guide_ids = {turn.guide_call} if turn.guide_call else set()
        if (
            output.calls
            or len(deferred) != 1
            or self._mixed
            or len(deferred) != len(output.approvals)
            or deferred != self.prepares
            or deferred.keys() != (turn.actions.keys() | guide_ids)
        ):
            raise ValueError("Incomplete approval group")
        return [turn.actions[key] for key in self.prepares if key != turn.guide_call]
