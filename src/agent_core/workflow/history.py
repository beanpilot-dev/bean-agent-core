"""Project only the public conversation into and out of a single SDK run."""

import base64
from typing import Any

from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    UserContent,
    UserPromptPart,
)

_AFTER_PUBLICATION = (
    "The host verified publication of the reviewed change at the current ledger head. "
    "Continue only the unfinished work in the most recent owner request. "
    "Read fresh evidence from the published ledger. Do not repeat the published edits, "
    "replay earlier tool calls or treat the receipt as a new request. "
    "Any further change requires a new preview and separate owner approval. "
    "If there is no further work, stop after a brief acknowledgement."
)


def model_history(
    prior: list[dict[str, Any]], prompt: str, *, resume_blocks: list[dict[str, Any]] | None = None,
) -> list[ModelMessage]:
    messages: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart(prompt)])]
    last_user: UserPromptPart | None = None
    for item in prior:
        content = item["content"]
        if not isinstance(content, str):
            raise ValueError("Invalid history content")
        match item["role"]:
            case "assistant":
                messages.append(ModelResponse(parts=[TextPart(content)]))
            case "user":
                last_user = UserPromptPart(content)
                messages.append(ModelRequest(parts=[last_user]))
            case "system":
                messages.append(ModelRequest(parts=[SystemPromptPart(content)]))
            case _:
                raise ValueError("Unsupported history role")
    if resume_blocks is not None:
        if last_user is None or not isinstance(last_user.content, str):
            raise ValueError("Missing original user request")
        # A fresh guide is still untrusted user-level context. The event that
        # triggers this run is host-authored and stays out of retained history.
        last_user.content = model_input(last_user.content, resume_blocks)
        messages.append(ModelRequest(parts=[SystemPromptPart(_AFTER_PUBLICATION)]))
    return messages


def model_input(query: str, blocks: list[dict[str, Any]]) -> str | list[UserContent]:
    if not blocks:
        return query
    parts: list[UserContent] = [query]
    for block in blocks:
        if block["type"] == "text":
            parts.append(block["text"])
        elif block["type"] == "image_url":
            header, encoded = block["image_url"]["url"].split(",", 1)
            if header not in {
                "data:image/png;base64",
                "data:image/jpeg;base64",
                "data:image/webp;base64",
            }:
                raise ValueError("Unsupported image")
            parts.append(
                BinaryContent(
                    data=base64.b64decode(encoded, validate=True),
                    media_type=header[5:-7],
                )
            )
        else:
            raise ValueError("Unsupported attachment")
    return parts


def snapshot(prior: list[dict[str, Any]], query: str | None, answer: str) -> list[dict[str, Any]]:
    messages = [{"role": item["role"], "content": item["content"]} for item in prior]
    if query is not None:
        messages.append({"role": "user", "content": query})
    messages.append({"role": "assistant", "content": answer})
    return messages
