"""Request-scoped model composition shared by conversations and titles."""

import asyncio
import logging
import os
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx2 as httpx
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, omit
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIStreamedResponse
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.settings import ModelSettings

FIRST_BYTE_TIMEOUT = 35


@dataclass(repr=False)
class _PrefetchedBody(httpx.AsyncByteStream):
    """Pass the first raw block and the same iterator on to the SDK unchanged."""

    original: httpx.AsyncByteStream
    blocks: AsyncIterator[bytes]
    first: bytes | None

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self.first is not None:
            yield self.first
            async for block in self.blocks:
                yield block

    async def aclose(self) -> None:
        try:
            if isinstance(self.blocks, AsyncGenerator):
                await self.blocks.aclose()
        finally:
            await self.original.aclose()


class _ChatClient(DefaultAsyncHttpxClient):
    """Count physical sends, including the SDK's empty-stream fallback."""

    def __init__(self, limit: int, retry_initial: bool):
        super().__init__()
        self.limit = limit
        self.retry_initial = retry_initial
        self.attempts = 0
        self.retried = False

    async def send(
        self, request: httpx.Request, *, stream: bool = False, **kwargs
    ) -> httpx.Response:
        if self.attempts >= self.limit:
            raise RuntimeError("Provider request limit reached")
        # Empty-stream fallback is a separate non-streaming replay. Never
        # stack it on top of a timeout recovery for the same model request.
        if self.retried and not stream:
            raise RuntimeError("Initial request already retried")
        self.attempts += 1
        if not (self.retry_initial and self.attempts == 1 and stream):
            return await super().send(request, stream=stream, **kwargs)
        try:
            return await self._open_stream(request, **kwargs)
        except (httpx.ConnectTimeout, httpx.ReadTimeout, TimeoutError):
            if self.attempts >= self.limit:
                raise
            self.retried = True
            self.attempts += 1
            return await self._open_stream(request, **kwargs)

    async def _open_stream(self, request: httpx.Request, **kwargs) -> httpx.Response:
        # Cover both connection setup and a stall after 200 headers. Once any
        # bytes arrive (even a partial SSE frame), only the SDK consumes them.
        async with asyncio.timeout(FIRST_BYTE_TIMEOUT):
            response = await super().send(request, stream=True, **kwargs)
            if response.is_success and not response.is_stream_consumed:
                try:
                    body = response.stream
                    if not isinstance(body, httpx.AsyncByteStream):
                        raise TypeError("Expected async provider stream")
                    blocks = body.__aiter__()
                    response.stream = _PrefetchedBody(body, blocks, await anext(blocks, None))
                except BaseException:
                    await response.aclose()
                    raise
            return response


def configure_provider_logging() -> None:
    """Suppress automatic HTTP request, payload and SDK diagnostic logging."""
    for name in ("httpx", "httpx2", "httpcore", "httpcore2", "openai", "pydantic_ai"):
        logging.getLogger(name).setLevel(logging.CRITICAL + 1)


def validate_model_name(model: str) -> str:
    if not model or any(ch.isspace() for ch in model) or model.endswith(".env"):
        raise ValueError("Invalid model name")
    return model


class ChatStream(OpenAIStreamedResponse):
    """Reject incomplete indexed fragments before the SDK can drop a batch member."""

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
                if choice.finish_reason:
                    finished = True
                    if choice.finish_reason != ("tool_calls" if indices else "stop"):
                        raise ValueError("Mismatched completion reason")
            yield chunk
        if indices != names or indices != ids.keys() or indices != set(range(len(indices))):
            raise ValueError("Incomplete tool group")


class ChatModel(OpenAIChatModel):
    transport: _ChatClient | None = None

    @property
    def missed_usage(self) -> bool:
        return self.transport is not None and self.transport.retried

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
        return super()._process_response(
            response,
            include_raw_annotations=include_raw_annotations,
            include_unmapped_response_data=include_unmapped_response_data,
        )

    @property
    def streamed_response_cls(self) -> type[OpenAIStreamedResponse]:
        return ChatStream


@dataclass(frozen=True)
class ModelFactory:
    base_url: str | None
    demo: bool = False

    @property
    def request_limit(self) -> int:
        return 6 if self.demo else 13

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
        if title:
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
        transport = None if title else _ChatClient(self.request_limit, retry_initial=not self.demo)
        async with AsyncOpenAI(
            api_key=key, base_url=endpoint, max_retries=0, http_client=transport
        ) as client:
            if url.hostname.endswith(".deepseek.com"):
                provider = DeepSeekProvider(openai_client=client)
            elif url.hostname == "api.openai.com":
                provider = OpenAIProvider(openai_client=client)
            else:
                settings["extra_body"] = {"stream_options": omit}
                provider = OpenAICompatibleProvider("custom", openai_client=client)
            chat = ChatModel(model, provider=provider, profile=profile, settings=settings)
            chat.transport = transport
            yield chat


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
