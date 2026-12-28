"""Parse the wire protocol strictly. Only the snapshot owns final assistant prose."""

import asyncio
import json
import re
import time
import uuid
from collections.abc import AsyncIterable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .evidence import EvidenceError, verify_approvals


@dataclass(frozen=True)
class ChatBinding:
    builtin_domain: str
    guide_context: dict[str, str]
    secret: str = field(repr=False)


def ledger_target() -> dict[str, Any]:
    """Use the same synthetic write grant for preflight and all fixture turns."""
    return {
        "repo": {"url": "placeholder", "token": "placeholder"},
        "user_id": "beanbench",
        "ledger": {
            "entry_path": "main.beancount",
            "sidecar_main_path": "data/agent_inc/main.beancount",
            "sidecar_write_dir": "data/agent_inc",
            "management_id": "bead" * 8,
        },
    }


def _build_chat_payload(
    query: str, prior_messages: list[dict], model: str, api_key: str, case_id: str
) -> dict[str, Any]:
    return {
        **ledger_target(),
        "request_id": f"bench-{uuid.uuid4().hex}",
        "agent_run_id": uuid.uuid4().hex,
        "api_key": api_key,
        "model": model,
        "query": query,
        "conversation": {"id": case_id},
        "messages": prior_messages,
    }


def _check_history(payload: dict, messages: Any, approvals: list) -> str:
    prior = payload["messages"]
    trigger = {"role": "user", "content": payload["query"]}
    if (
        not isinstance(messages, list)
        or len(messages) != len(prior) + 2
        or messages[:-2] != prior
        or messages[-2] != trigger
    ):
        raise EvidenceError("invalid_history")
    final = messages[-1]
    if not isinstance(final, dict) or final.get("role") != "assistant":
        raise EvidenceError("missing_assistant")
    content = final.get("content")
    if not isinstance(content, str) or (not content.strip() and not approvals):
        raise EvidenceError("empty_assistant")
    return content


async def _read_stream(
    lines: AsyncIterable[str], payload: dict, start: float, result: dict
) -> None:
    snapshot = done = needs_separator = False
    for_input = False
    async for line in lines:
        if not line:
            needs_separator = False
            continue
        if line == ": keep-alive" and not done and not needs_separator:
            needs_separator = True
            continue
        if done or needs_separator or not line.startswith("data: "):
            raise EvidenceError("bad_frame")
        needs_separator = True
        data = line[6:]
        if data == "[DONE]":
            if not snapshot:
                raise EvidenceError("missing_snapshot")
            done = True
            continue
        if snapshot:
            raise EvidenceError("after_snapshot")
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            raise EvidenceError("bad_json") from None
        if not isinstance(chunk, dict):
            raise EvidenceError("bad_chunk")
        if "run_id" in chunk and chunk["run_id"] != payload["agent_run_id"]:
            raise EvidenceError("wrong_run")
        kind = chunk.get("type")
        if kind == "fatal":
            raise EvidenceError("fatal")
        if kind != "approval_required" and "pending_action" in chunk:
            raise EvidenceError("unexpected_action")
        if kind == "history_snapshot":
            if chunk.get("run_id") != payload["agent_run_id"]:
                raise EvidenceError("wrong_run")
            messages = chunk.get("messages")
            result["response_text"] = _check_history(payload, messages, result["pending_actions"])
            result["history_messages"] = messages
            trace = chunk.get("trace_id")
            if isinstance(trace, str) and re.fullmatch("[0-9a-f]{32}", trace):
                result["trace_id"] = trace
            result["final_ms"] = round((time.monotonic() - start) * 1000)
            snapshot = True
        elif kind == "approval_required":
            action = chunk.get("pending_action")
            if not isinstance(action, dict):
                raise EvidenceError("missing_action")
            result["pending_actions"].append(action)
            result.setdefault("approval_ms", round((time.monotonic() - start) * 1000))
        elif kind in ("activity", "processing_state", "error"):
            if kind == "processing_state" and chunk.get("state") == "failed":
                raise EvidenceError("failed_processing")
        elif kind is None and isinstance(chunk.get("content"), str):
            if result["pending_actions"]:
                raise EvidenceError("content_after_approval")
            if chunk["content"].strip():
                result.setdefault("first_text_ms", round((time.monotonic() - start) * 1000))
            for_input |= bool(chunk.get("require_user_input"))
        else:
            raise EvidenceError("bad_chunk")
    if not done or needs_separator:
        raise EvidenceError("truncated")
    if for_input and not result["pending_actions"]:
        raise EvidenceError("missing_action")


async def send_chat_request(
    query: str,
    prior_messages: list[dict],
    model: str,
    api_key: str,
    case_id: str,
    port: int,
    *,
    observe: Callable[[], dict],
    approval: str,
    allowed_paths: list[str],
    uploaded_files: list[dict[str, str]] | None = None,
    binding: ChatBinding | None = None,
    timeout: float = 120,
) -> dict[str, Any]:
    payload = _build_chat_payload(query, prior_messages, model, api_key, case_id)
    endpoint = "/agent/chat"
    headers = {"X-Request-Id": payload["request_id"]}
    if binding is not None:
        if prior_messages or uploaded_files:
            raise ValueError("cold start requires empty history and no attachments")
        endpoint = "/agent/v1/builtin/chat"
        headers["X-Agent-Core-Secret"] = binding.secret
        payload["repo"]["branch"] = binding.guide_context["branch"]
        payload.update(builtin_domain=binding.builtin_domain, guide_context=binding.guide_context)
    if uploaded_files:
        payload["uploaded_files"] = uploaded_files
    result: dict[str, Any] = {
        "pending_actions": [],
        "error": None,
        "attachments": len(uploaded_files or []),
    }
    async with httpx.AsyncClient(trust_env=False) as client:
        start = time.monotonic()
        try:
            async with (
                asyncio.timeout(timeout),
                client.stream(
                    "POST",
                    f"http://127.0.0.1:{port}{endpoint}",
                    json=payload,
                    timeout=timeout,
                    headers=headers,
                ) as response,
            ):
                response.raise_for_status()
                if response.headers.get("content-type", "").split(";")[0] != "text/event-stream":
                    raise EvidenceError("bad_content_type")
                await _read_stream(response.aiter_lines(), payload, start, result)
        except EvidenceError as error:
            result["error"] = error.code
        except (TimeoutError, httpx.TimeoutException):
            result["error"] = "turn_timeout"
        except httpx.HTTPError:
            result["error"] = "transport"
        result["request_ms"] = round((time.monotonic() - start) * 1000)
    try:
        evidence = observe()
        # Count independent observations at the point they are compared with
        # the stream, so lost evidence is distinguishable from preparation failure.
        result["metrics"] = dict(evidence["metrics"])
        if isinstance(evidence.get("approvals"), list):
            result["metrics"]["host_actions"] = len(evidence["approvals"])
        if result["metrics"].get("provider_limit"):
            result["error"] = "provider_attempt_limit"
        if (
            uploaded_files
            and not result["error"]
            and not any(
                attempt.get("attachment_manifest")
                for attempt in result["metrics"].get("provider_attempts", [])
            )
        ):
            result["error"] = "missing_attachment"
        if not result["error"]:
            result["preview"] = verify_approvals(
                payload["agent_run_id"],
                evidence,
                result["pending_actions"],
                approval,
                allowed_paths,
            )
    except EvidenceError as error:
        result["error"] = result["error"] or error.code
    except (OSError, KeyError, ValueError):
        result["error"] = result["error"] or "missing_observation"
    return result


def _next_history(response: dict) -> list[dict]:
    """Mirror srv's appendFinalAssistantMessage and projectBlock for synthetic turns."""
    history = response["history_messages"]
    summaries = []
    for action in response["pending_actions"]:
        display = action["display"]
        summaries.append(
            next(
                (
                    v.strip()
                    for k in ("summary", "description", "title")
                    if isinstance(v := display.get(k), str) and v.strip()
                ),
                "",
            )
        )
    if not summaries:
        return history
    blocks = [history[-1]["content"].strip() or summaries[0]]
    blocks.extend(
        "Pending action summary shown to the user (not executable from chat context):\n"
        + (summary or "Pending action summary")
        for summary in summaries
    )
    return [*history[:-1], {"role": "assistant", "content": "\n\n".join(filter(None, blocks))}]


async def run_multi_turn(
    turns: list[dict],
    model: str,
    api_key: str,
    case_id: str,
    port: int,
    *,
    observe: Callable[[], dict],
    unchanged: Callable[[], bool],
    allowed_paths: list[str],
) -> list[dict]:
    history: list[dict] = []
    if turns and (policy := turns[0].get("ledger_policy")):
        history.append(
            {
                "role": "system",
                "content": "Ledger policy for this conversation:\n"
                + json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            }
        )
    outcomes = []
    for turn in turns:
        resp = await send_chat_request(
            query=turn["content"],
            prior_messages=history,
            model=model,
            api_key=api_key,
            case_id=case_id,
            port=port,
            observe=observe,
            approval=turn["approval"],
            uploaded_files=turn.get("uploaded_files"),
            allowed_paths=allowed_paths,
        )
        if not unchanged():
            resp["error"] = "fixture_mutated"
        outcomes.append(resp)
        if resp["error"]:
            break
        history = _next_history(resp)
    return outcomes
