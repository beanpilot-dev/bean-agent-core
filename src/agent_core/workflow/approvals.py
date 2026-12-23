"""Separate the model's tool result from the host's approval contract."""

import json
from dataclasses import asdict
from typing import Any

from langchain_core.messages import ToolMessage

from agent_core.services.types import ApprovalRequired, ServiceResult, ToolApprovalRequired

ToolResponse = tuple[str, dict[str, Any] | None]


def mutation_response(result: ServiceResult) -> ToolResponse:
    """LangChain content_and_artifact keeps the sealed plan off the model wire."""
    if isinstance(result, ApprovalRequired):
        action = asdict(result)
    elif isinstance(result, ToolApprovalRequired):
        action = result.pending_action
    else:
        return json.dumps(asdict(result), ensure_ascii=False), None

    if action.get("status") != "PENDING_ACTION":
        raise ValueError("Missing approval contract")
    summary: dict[str, Any] = {
        "status": "approval_required",
        "action_type": result.action_type,
        "validation": result.validation.get("status"),
        "requires_elevated_review": result.policy.get("requires_elevated_review") is True,
        "on_confirmation": "Apply the reviewed changes and publish through Git.",
    }
    for key in ("operation_count", "transaction_count", "account_closure_count"):
        if isinstance(result.validation.get(key), int):
            summary[key] = result.validation[key]
    return json.dumps(summary), action


def pending_actions(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect host artifacts in tool-call order, accepting older gateway results."""
    actions: list[dict[str, Any]] = []
    for message in result.get("messages", []):
        if not isinstance(message, ToolMessage):
            continue
        if message.artifact is not None:
            action = message.artifact
            if not isinstance(action, dict) or action.get("status") != "PENDING_ACTION":
                raise ValueError("Invalid approval artifact")
            actions.append(action)
            continue
        # Legacy integrations return the canonical payload in a JSON text block.
        for payload in _tool_payloads(message.content):
            action = _pending_action_from_payload(payload)
            if action is not None:
                actions.append(action)
            elif payload.get("status") == "approval_required":
                raise ValueError("Missing approval artifact")
    return actions


def _decode_tool_payload(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


def _tool_payloads(content: Any) -> list[dict[str, Any]]:
    """Decode JSON tool results across LangChain's supported content shapes."""
    parts = content if isinstance(content, list) else [content]
    payloads: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, dict) and "status" not in part and "text" in part:
            part = part["text"]
        payload = _decode_tool_payload(part)
        if payload is not None:
            payloads.append(payload)
    return payloads


def _pending_action_from_payload(payload: dict[str, Any]) -> dict[str, Any] | None:
    if payload.get("status") == "PENDING_ACTION":
        return payload
    if payload.get("status") == "approval_required":
        pending_action = payload.get("pending_action")
        if isinstance(pending_action, dict) and pending_action.get("status") == "PENDING_ACTION":
            return pending_action
    return None
