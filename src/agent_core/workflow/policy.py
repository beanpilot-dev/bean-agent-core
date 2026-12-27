"""Turn invariants at SDK boundaries. No persistence or approval execution."""

import json
from hashlib import sha256
from typing import Any

from pydantic_ai import ApprovalRequired, DeferredToolRequests, RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelRequest, ModelResponse, SystemPromptPart
from pydantic_ai.models import ModelRequestContext

from agent_core.services.chat_metrics import current_work, model_round
from agent_core.tracing import AgentTrace

from .read_progress import ReadProgress
from .tools import TRANSACTION_TOOLS
from .turn import Turn

_PREPARES = frozenset(t.name for t in TRANSACTION_TOOLS)


def _proposal_key(tool: str, args: dict[str, Any]) -> bytes | None:
    if tool not in _PREPARES:
        return None
    # Same immutable ledger and call arguments imply the same deterministic
    # validation result. Neither the label nor evidence changes the draft.
    inputs = {k: v for k, v in args.items() if k not in {"commit_message", "adjustment_request"}}
    if tool == "ledger_import_transactions":
        inputs["transactions_text"] = inputs.get("transactions_text", "").strip()
    payload = json.dumps([tool, inputs], sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).digest()


class TurnPolicy(AbstractCapability[Turn]):
    """Keep a record of raw intent *before* SDK tool validation and deferral."""

    def __init__(self, trace: AgentTrace, model: str):
        self.trace = trace
        self.model = model
        self.prepares: dict[str, str] = {}
        self.seen: set[str] = set()
        self.rejected: dict[bytes, str | None] = {}
        self.reads = ReadProgress()
        self._warned = False
        self.executions = 0
        self.rounds = 0
        self.text = ""
        self.usage_known = True

    async def wrap_model_request(
        self, ctx: RunContext[Turn], *, request_context: ModelRequestContext, handler
    ) -> ModelResponse:
        if ctx.deps.actions or ctx.deps.guide_call or len(self.prepares) > 1:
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
            if call.tool_name in _PREPARES or call.tool_name == "prepare_guide_change":
                self.prepares[key] = call.tool_name
        return response

    async def wrap_tool_execute(self, ctx, *, call, tool_def, args, handler) -> Any:
        # Changing the commit label cannot fix an invalid transaction. Give the
        # model one explicit correction opportunity without repeating a dry run.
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
                    self.rejected[fingerprint] = result["remediation"]
                return result
            except ApprovalRequired as pause:
                # A successful host preview uses an SDK control exception.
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
            or not deferred
            or len(deferred) != len(output.approvals)
            or deferred != self.prepares
            or deferred.keys() != (turn.actions.keys() | guide_ids)
        ):
            raise ValueError("Incomplete approval group")
        return [turn.actions[key] for key in self.prepares if key != turn.guide_call]
