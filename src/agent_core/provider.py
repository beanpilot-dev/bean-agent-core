"""Request-scoped model composition shared by conversations and titles."""

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

import httpx2 as httpx
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, omit
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage, ModelResponse
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.openai import (
    OpenAIChatModel,
    OpenAIStreamedResponse,
)
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

from .context import agent_request_id

FIRST_BYTE_TIMEOUT = 35
READ_IDLE_TIMEOUT = 35
logger = logging.getLogger(__name__)


class ModelTimeoutError(TimeoutError):
    """The provider timed out while opening or reading a chat response."""


# These are wire profiles. Only the private relay knows the recipient and
# authorizes an exact model for each grant. Core never receives an endpoint.
RelayProvider = Literal["openai", "deepseek", "compatible"]


def validate_relay_model(model: str) -> None:
    if (
        len(model) > 128
        or model.endswith(".env")
        or not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:+-]*", s) for s in model.split("/"))
    ):
        raise ValueError("Invalid relay model")


class ModelRelayError(RuntimeError):
    """Only carry a bounded reason across the agent boundary."""

    def __init__(self, status: int | None):
        self.code = {
            401: "MODEL_AUTH_FAILED",
            429: "MODEL_RATE_LIMITED",
            504: "MODEL_TIMEOUT",
        }.get(status or 0, "MODEL_UNAVAILABLE")
        super().__init__(self.code)


def relay_url() -> str | None:
    """The operator opts in to a private relay. Requests cannot supply an address."""
    url = os.getenv("AGENT_MODEL_RELAY_URL")
    if not url:
        return None
    if url not in {"http://srv:9011/v1", "http://relay:9011/v1"} and not re.fullmatch(
        r"http://127\.0\.0\.1:[1-9][0-9]{0,4}/v1", url
    ):
        raise ValueError("Invalid private model relay address")
    if urlparse(url).port is None:
        raise ValueError("Missing private model relay port")
    return url


@dataclass
class _Call:
    attempt: int
    start: float
    first: float | None = None
    outcome: str | None = None

    def mark_usable(self) -> None:
        if self.first is None:
            self.first = asyncio.get_running_loop().time()

    def finish(self, outcome: str) -> None:
        if self.outcome is not None:
            return
        self.outcome = outcome
        request_id = agent_request_id.get() or ""
        logger.info(
            "%s",
            json.dumps(
                {
                    "event": "chat.provider",
                    "request_id": request_id
                    if re.fullmatch(
                        r"[0-9a-f]{32}|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", request_id
                    )
                    else None,
                    "attempt": self.attempt,
                    "outcome": outcome,
                    "first_usable_ms": None
                    if self.first is None
                    else round((self.first - self.start) * 1000),
                    "duration_ms": round((asyncio.get_running_loop().time() - self.start) * 1000),
                },
                separators=(",", ":"),
            ),
        )


async def _next_block(blocks: AsyncIterator[bytes]) -> bytes | None:
    async for block in blocks:
        if block:
            return block
    return None


@dataclass(repr=False)
class _PrefetchedBody(httpx.AsyncByteStream):
    """Pass the first raw block and the same iterator on to the SDK unchanged."""

    original: httpx.AsyncByteStream
    blocks: AsyncIterator[bytes]
    first: bytes | None
    call: _Call

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self.first is not None:
            yield self.first
            while True:
                # SSE comments are live traffic even when the SDK discards
                # them. Only time the read, never downstream processing.
                try:
                    async with asyncio.timeout(READ_IDLE_TIMEOUT):
                        block = await _next_block(self.blocks)
                except (TimeoutError, httpx.TimeoutException):
                    self.call.finish("timeout")
                    raise
                except asyncio.CancelledError:
                    self.call.finish("cancelled")
                    raise
                if block is None:
                    break
                yield block

    async def aclose(self) -> None:
        try:
            if isinstance(self.blocks, AsyncGenerator):
                await self.blocks.aclose()
        finally:
            await self.original.aclose()


def _complete_tail(tail: bytes) -> bool:
    if not tail:
        return True
    normalized = tail.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    if normalized.endswith(b"\n\n"):
        return True
    # Some providers omit the last blank line for a terminal marker or a
    # comment. Require a frame boundary before it to avoid hiding partial data.
    _, boundary, suffix = normalized.rpartition(b"\n\n")
    if not boundary and len(tail) == 128:
        return False
    return suffix in (b"data: [DONE]\n", b"data:[DONE]\n") or (
        suffix.startswith(b":") and suffix.endswith(b"\n") and suffix.count(b"\n") == 1
    )


def _guard_sse_eof(response: httpx.Response) -> None:
    # The SDK silently drops a final frame without a blank line. That can turn
    # a partial tool into an "empty" response eligible for replay. Observe only
    # a bounded decoded suffix so compressed and split frames work as usual.
    decoded = response.aiter_bytes

    async def checked(chunk_size: int | None = None) -> AsyncGenerator[bytes, None]:
        tail = b""
        async with aclosing(decoded(chunk_size)) as blocks:
            async for block in blocks:
                tail = (tail + block[-128:])[-128:]
                yield block
        if not _complete_tail(tail):
            raise ValueError("Incomplete provider frame")

    response.aiter_bytes = checked


class _ChatClient(DefaultAsyncHttpxClient):
    """Count physical sends, including the SDK's empty-stream fallback."""

    def __init__(self, limit: int | None, retry_initial: bool, *, grant: str | None = None):
        super().__init__(trust_env=not grant, follow_redirects=False)
        self._grant = grant
        self.failure_status: int | None = None
        self.limit = limit
        self.retry_initial = retry_initial
        self.attempts = 0
        self.retried = False
        self.current: _Call | None = None

    async def send(
        self, request: httpx.Request, *, stream: bool = False, **kwargs
    ) -> httpx.Response:
        if self.limit is not None and self.attempts >= self.limit:
            raise UsageLimitExceeded("Provider request limit reached")
        if self._grant:
            # The SDK reads custom headers, organization and project from the
            # process environment. Never forward any of those to the relay.
            request = httpx.Request(
                "POST",
                request.url,
                headers={
                    "Authorization": f"Bearer {self._grant}",
                    "Content-Type": "application/json",
                    "X-Request-Id": agent_request_id.get() or "",
                },
                content=request.content,
                extensions=request.extensions,
            )
        kwargs["follow_redirects"] = False
        # Empty-stream fallback is a separate non-streaming replay. Never
        # stack it on top of a timeout recovery for the same model request.
        if self.retried and not stream:
            raise RuntimeError("Initial request already retried")
        while True:
            response = None
            now = asyncio.get_running_loop().time()
            self.attempts += 1
            call = self.current = _Call(self.attempts, now)
            try:
                # Stream even the JSON fallback so it uses the same per-read
                # idle protection without a deadline for the entire response.
                async with asyncio.timeout(FIRST_BYTE_TIMEOUT):
                    response = await super().send(request, stream=True, **kwargs)
                    if not response.is_success:
                        self.failure_status = response.status_code
                        # The status is terminal. An error body can itself
                        # stream indefinitely and must never trigger replay.
                        call.finish("incomplete")
                        await response.aclose()
                        return response
                    if not response.is_stream_consumed:
                        await self._prefetch(response, call)
                if stream:
                    _guard_sse_eof(response)
                else:
                    try:
                        await response.aread()
                    finally:
                        await response.aclose()
                return response
            except (httpx.ConnectTimeout, httpx.ReadTimeout, TimeoutError):
                call.finish("timeout")
                if not (
                    self.retry_initial
                    and stream
                    and self.attempts == 1
                    and (self.limit is None or self.limit > 1)
                    and (response is None or response.is_success)
                ):
                    raise
                self.retried = True
            except asyncio.CancelledError:
                call.finish("cancelled")
                raise
            except Exception:
                call.finish("incomplete")
                raise

    @staticmethod
    async def _prefetch(response: httpx.Response, call: _Call) -> None:
        try:
            body = response.stream
            if not isinstance(body, httpx.AsyncByteStream):
                raise TypeError("Expected async provider stream")
            blocks = body.__aiter__()
            response.stream = _PrefetchedBody(body, blocks, await _next_block(blocks), call)
        except BaseException:
            await response.aclose()
            raise


def configure_provider_logging() -> None:
    """Suppress automatic HTTP request, payload and SDK diagnostic logging."""
    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "openai", "pydantic_ai"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)


def validate_model_name(model: str) -> str:
    if not model or any(ch.isspace() for ch in model) or model.endswith(".env"):
        raise ValueError("Invalid model name")
    return model


def _nonempty(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


class ChatStream(OpenAIStreamedResponse):
    """Reject incomplete indexed fragments before the SDK can drop a batch member."""

    call: _Call | None = None
    complete: bool = False

    async def validate_chunks(self) -> AsyncIterator[ChatCompletionChunk]:
        indices: set[int] = set()
        names: set[int] = set()
        ids: dict[int, str] = {}
        finished = False
        usage = {}
        async for chunk in super().validate_chunks():
            # The OpenAI client constructs unvalidated objects. Dump without
            # serializer diagnostics (they can include the original payload).
            raw = chunk.model_dump(warnings=False, exclude_unset=True)
            if fragment := raw.pop("usage", None):
                for key, value in fragment.items():
                    if value is None:
                        continue
                    if key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if type(value) is not int or value < 0:
                            raise ValueError("Invalid usage")
                    usage[key] = value
                if "prompt_tokens" in usage and "completion_tokens" in usage:
                    raw["usage"] = {
                        **usage,
                        "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
                    }
            chunk = ChatCompletionChunk.model_validate(raw)
            if len(chunk.choices) > 1:
                raise ValueError("Multiple choices in one frame")
            for choice in chunk.choices:
                if finished or choice.index != 0 or choice.delta.function_call is not None:
                    raise ValueError("Unexpected completion choice")
                for call in choice.delta.tool_calls or []:
                    index = call.index
                    if type(index) is not int or not 0 <= index < 32:
                        raise ValueError("Invalid tool index")
                    if index not in indices and index != len(indices):
                        raise ValueError("Out-of-order tool call")
                    if call.type not in (None, "function"):
                        raise ValueError("Unsupported tool type")
                    indices.add(index)
                    if call.id:
                        if not call.id.strip() or ids.setdefault(index, call.id) != call.id:
                            raise ValueError("Conflicting tool identity")
                    if call.function and call.function.name and call.function.name.strip():
                        names.add(index)
                if self.call and (
                    _nonempty(choice.delta.content)
                    or _nonempty(getattr(choice.delta, "reasoning_content", None))
                    or any(
                        tool.function
                        and (_nonempty(tool.function.name) or _nonempty(tool.function.arguments))
                        for tool in choice.delta.tool_calls or []
                    )
                ):
                    self.call.mark_usable()
                if choice.finish_reason:
                    finished = True
                    if choice.finish_reason != ("tool_calls" if indices else "stop"):
                        raise ValueError("Mismatched completion reason")
            yield chunk
        if indices != names or indices != ids.keys() or indices != set(range(len(indices))):
            raise ValueError("Incomplete tool group")
        self.complete = finished


class ChatModel(OpenAIChatModel):
    transport: _ChatClient | None = None

    @property
    def missed_usage(self) -> bool:
        return self.transport is not None and self.transport.retried

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse, None]:
        # Transport EOF precedes decoded-frame and tool group validation.
        # Only report completion after the SDK has consumed a valid finish.
        outcome = "incomplete"
        try:
            async with super().request_stream(
                messages, model_settings, model_request_parameters, run_context
            ) as stream:
                if isinstance(stream, ChatStream) and self.transport:
                    stream.call = self.transport.current
                yield stream
            if isinstance(stream, ChatStream) and stream.complete:
                outcome = "completed"
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        finally:
            if self.transport and self.transport.current:
                self.transport.current.finish(outcome)

    def _process_response(
        self,
        response: ChatCompletion | str,
        *,
        include_raw_annotations: bool = False,
        include_unmapped_response_data: bool = False,
    ) -> ModelResponse:
        # Validate the original non-stream fallback before the SDK infers
        # missing IDs or finish reasons and selects just the first choice.
        if not isinstance(response, ChatCompletion) or len(response.choices) != 1:
            raise ValueError("Expected one completion")
        response = ChatCompletion.model_validate(response.model_dump(warnings=False))
        choice = response.choices[0]
        calls = choice.message.tool_calls or []
        if (
            choice.index != 0
            or choice.message.function_call is not None
            or choice.finish_reason != ("tool_calls" if calls else "stop")
            or len(calls) > 32
            or any(
                call.type != "function"
                or not call.id
                or not call.id.strip()
                or not call.function.name.strip()
                for call in calls
            )
        ):
            raise ValueError("Invalid completion")
        result = super()._process_response(
            response,
            include_raw_annotations=include_raw_annotations,
            include_unmapped_response_data=include_unmapped_response_data,
        )
        if self.transport and self.transport.current:
            self.transport.current.mark_usable()
            self.transport.current.finish("completed")
        return result

    @property
    def streamed_response_cls(self) -> type[OpenAIStreamedResponse]:
        return ChatStream


@dataclass(frozen=True)
class ModelFactory:
    base_url: str | None
    demo: bool = False
    relay_provider: RelayProvider | None = None

    @property
    def request_limit(self) -> int | None:
        return 6 if self.demo else 32 if self.relay_provider else None

    @classmethod
    def from_environment(cls) -> "ModelFactory":
        return cls(os.getenv("OPENAI_BASE_URL") or None, os.getenv("AGENT_MODE") == "demo")

    @asynccontextmanager
    async def open(
        self, model: str, key: str | None, *, title: bool = False
    ) -> AsyncIterator[Model]:
        validate_model_name(model)
        if not key or not key.strip():
            raise ValueError("Missing model credentials")
        if self.relay_provider:
            validate_relay_model(model)
            if not self.base_url:
                raise ValueError("Missing relay endpoint")
            endpoint = self.base_url
        else:
            endpoint = self.base_url or "https://api.openai.com/v1"
        url = urlparse(endpoint)
        if (
            not url.hostname
            or url.scheme not in {"https", "http"}
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Invalid provider endpoint")
        settings = ModelSettings()
        if self.relay_provider == "deepseek":
            settings["extra_body"] = {"thinking": {"type": "disabled"}}
        if title and not self.relay_provider:
            settings["temperature"] = 0
        if self.demo:
            settings.update(max_tokens=96 if title else 2048, timeout=12 if title else 35)
        # Otherwise an EOF after a partial tool call can be inferred as a successful stop.
        profile = OpenAIModelProfile(
            openai_chat_streaming_requires_finish_reason=True,
            openai_chat_streaming_repeats_usage_totals=True,
        )
        # A per-request client must never fall back to a process API key or retry
        # a partially consumed stream. Only the configured host selects the profile.
        transport = None if title and not self.relay_provider else _ChatClient(
            1 if title else self.request_limit,
            retry_initial=not self.demo and not self.relay_provider,
            grant=key if self.relay_provider else None,
        )
        async with AsyncOpenAI(
            api_key=key, base_url=endpoint, max_retries=0,
            http_client=transport or DefaultAsyncHttpxClient(follow_redirects=False),
        ) as client:
            if self.relay_provider == "deepseek" or url.hostname.endswith(".deepseek.com"):
                provider = DeepSeekProvider(openai_client=client)
            elif self.relay_provider == "openai" or url.hostname == "api.openai.com":
                provider = OpenAIProvider(openai_client=client)
            else:
                settings["extra_body"] = {"stream_options": omit}
                provider = OpenAICompatibleProvider("custom", openai_client=client)
            chat = ChatModel(model, provider=provider, profile=profile, settings=settings)
            chat.transport = transport
            try:
                yield chat
            except Exception:
                # The SDK may wrap socket timeouts in several exception types.
                if transport and transport.current and transport.current.outcome == "timeout":
                    raise ModelTimeoutError() from None
                if self.relay_provider and transport:
                    raise ModelRelayError(transport.failure_status) from None
                raise
            finally:
                if transport and transport.current:
                    transport.current.finish("incomplete")


def normalize_conversation_title(raw_title: str) -> str:
    title = " ".join(raw_title.strip().split())
    title = title.strip("\"'`*_#[]() ")
    title = title.rstrip(".。!！?？:：;；,，")
    words = title.split()
    if len(words) > 8:
        title = " ".join(words[:8])
    if len(title) > 48:
        title = title[:48].rstrip()
    if not title or "\n" in title or "|" in title:
        return ""
    return title


async def generate_conversation_title(
    query: str,
    api_key: str | None = None,
    model: str = "gpt-4o",
    *,
    factory: ModelFactory | None = None,
) -> str:
    async with (factory or ModelFactory.from_environment()).open(model, api_key, title=True) as llm:
        agent = Agent(
            llm,
            retries=0,
            instructions=(
                "Generate a concise conversation title from the user's first message. "
                "Return only the title as plain text. No markdown, quotes, labels, "
                "or punctuation. Use up to 8 words. Avoid sensitive detail."
            ),
        )
        agent.instrument = False
        result = await agent.run(query)
        return normalize_conversation_title(result.output)
