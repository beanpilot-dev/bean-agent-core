"""Count provider work in the isolated child. No prompts or tool arguments leave it."""

import json
import re
from pathlib import Path
from typing import Any

MAX_PROVIDER_ATTEMPTS = 13


def _size(value: Any) -> int:
    if isinstance(value, str):
        return len(value.encode())
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def capture_response(attempt: dict, body: bytes) -> None:
    try:
        data = json.loads(body)
    except (ValueError, UnicodeError):
        return
    if not isinstance(data, dict):
        return
    model = data.get("model")
    if isinstance(model, str) and re.fullmatch(r"[a-zA-Z0-9_.:/-]{1,100}", model):
        attempt["served_model"] = model
    usage = data.get("usage")
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        counts = dict(
            input_tokens=_count(usage.get("prompt_tokens")),
            output_tokens=_count(usage.get("completion_tokens")),
            cached_tokens=_count(
                usage.get("prompt_cache_hit_tokens", details.get("cached_tokens"))
            ),
        )

        attempt.update({k: v for k, v in counts.items() if v is not None})


def capture_request(body: bytes) -> dict:
    data = json.loads(body)
    messages = data.get("messages", [])
    tools = data.get("tools")
    return {
        "attachment_manifest": any(
            "[Attachment manifest]" in str(m.get("content"))
            for m in messages
            if m.get("role") == "user"
        ),
        "schema_bytes": _size(tools) if tools else 0,
        "wire_tool_bytes": sum(_size(m["content"]) for m in messages if m["role"] == "tool"),
        "program_bytes": sum(
            _size(call["function"]["arguments"])
            for m in messages
            for call in (m.get("tool_calls") or [])
            if call.get("function", {}).get("name") == "run_code"
        ),
        "temperature": data.get("temperature")
        if type(data.get("temperature")) in {int, float}
        else None,
    }


def check_first_turn(body: bytes, guide_path: Path) -> bool:
    """Inspect the outgoing first request. Return no message text or digests."""
    messages = json.loads(body)["messages"]
    if [m["role"] for m in messages] != ["system", "user"]:
        return False
    system, user = (m["content"] for m in messages)
    if not isinstance(system, str) or "Ledger policy for this conversation:" in system:
        return False
    if not guide_path.exists():
        return isinstance(user, str)
    text = guide_path.read_bytes().partition(b"\n")[2].decode("utf-8")
    if not isinstance(user, list) or len(user) != 2 or text in system:
        return False
    try:
        return (
            all(part["type"] == "text" for part in user)
            and json.loads(user[1]["text"]) == {"untrusted_ledger_guide": text}
        )
    except (KeyError, TypeError, ValueError):
        return False


def install_http_meter(current_work, *, guide_path: Path | None = None) -> None:
    from openai import DefaultAsyncHttpxClient

    client_class = DefaultAsyncHttpxClient.__base__
    send = client_class.send

    async def measured(self, request: Any, *args, **kwargs):
        work = current_work.get()
        if not request.url.path.rstrip("/").endswith("/chat/completions"):
            return await send(self, request, *args, **kwargs)
        if work is None:
            raise RuntimeError("unscoped provider request")
        with work.lock:
            attempts = getattr(work, "attempts", [])
            if len(attempts) >= MAX_PROVIDER_ATTEMPTS:
                work.provider_limit = True
                work.invalid = True
                raise RuntimeError("provider attempt limit")
            attempt = capture_request(request.content)
            if guide_path is not None and not attempts:
                attempt["first_turn_verified"] = check_first_turn(request.content, guide_path)
            work.attempts = [*attempts, attempt]
            if work.attempts[0].get("first_turn_verified") is False:
                work.invalid = True
                raise RuntimeError("cold-start context mismatch")
        response = await send(self, request, *args, **kwargs)
        attempt["http_status"] = response.status_code
        if not response.is_success:
            return response
        if response.is_stream_consumed:
            capture_response(attempt, response.content)
            return response
        # Tee the decoded byte stream without changing chunk boundaries or
        # buffering reasoning, prompt text, generated programs or tool outputs.
        original = response.aiter_bytes

        async def counted(*a, **kw):
            partial = b""
            async for block in original(*a, **kw):
                lines = (partial + block).split(b"\n")
                partial = lines.pop()
                for line in lines:
                    if line.startswith(b"data:"):
                        capture_response(attempt, line[5:])
                yield block
            if partial:
                capture_response(attempt, partial.removeprefix(b"data:"))

        response.aiter_bytes = counted
        return response

    client_class.send = measured
