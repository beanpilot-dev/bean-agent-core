"""Compare successful read evidence inside one immutable workspace turn."""

import json
from hashlib import sha256
from typing import Any

from pydantic_ai.messages import ModelMessage, ToolReturnPart
from pydantic_ai.tools import ToolDefinition

# A negative or ambiguous lookup is still evidence. Infrastructure failures
# and rejected arguments are retriable and must not poison subsequent reads.
_READ_OUTCOMES = ("ok", "SUCCESS", "completed", "missing", "ambiguous", "truncated")


class ReadProgress:
    """Keep only request-local digests. Each TurnPolicy owns one snapshot and scope."""

    def __init__(self) -> None:
        self._pending: dict[str, bytes] = {}
        self._evidence: dict[bytes, bytes] = {}

    def record(self, tool: ToolDefinition, call_id: str, args: dict[str, Any], result: Any) -> None:
        if not (tool.metadata or {}).get("ledger_read"):
            return
        if type(result) is not int and not (
            isinstance(result, dict) and result.get("status") in _READ_OUTCOMES
        ):
            return
        # The SDK passes validated arguments but may omit optional defaults.
        inputs = {
            key: prop["default"]
            for key, prop in tool.parameters_json_schema.get("properties", {}).items()
            if "default" in prop
        }
        inputs.update(args)
        payload = json.dumps([tool.name, inputs], sort_keys=True, separators=(",", ":"))
        self._pending[call_id] = sha256(payload.encode()).digest()

    def finish_round(self, message: ModelMessage) -> tuple[bool, int]:
        """Compare once after parallel tools complete, reusing the byte measurement."""
        pending, self._pending = self._pending, {}
        current: dict[bytes, bytes] = {}
        complete = bool(pending)
        size = 0
        for part in message.parts:
            if not isinstance(part, ToolReturnPart):
                complete = False
                continue
            data = part.model_response_str().encode()
            size += len(data)
            key = pending.pop(part.tool_call_id, None)
            if key is None or part.outcome != "success":
                complete = False
                continue
            digest = sha256(data).digest()
            if current.setdefault(key, digest) != digest:
                complete = False
        if not complete or pending:
            # Mixed actions, failures and retries start a fresh chain.
            self._evidence.clear()
            return False, size
        repeated = all(self._evidence.get(k) == v for k, v in current.items())
        self._evidence.update(current)
        return repeated, size
