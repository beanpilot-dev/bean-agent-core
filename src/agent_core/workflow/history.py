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


def model_history(prior: list[dict[str, Any]], prompt: str) -> list[ModelMessage]:
    messages: list[ModelMessage] = [ModelRequest(parts=[SystemPromptPart(prompt)])]
    for item in prior:
        content = item["content"]
        if not isinstance(content, str):
            raise ValueError("Invalid history content")
        match item["role"]:
            case "assistant":
                messages.append(ModelResponse(parts=[TextPart(content)]))
            case "user":
                messages.append(ModelRequest(parts=[UserPromptPart(content)]))
            case "system":
                messages.append(ModelRequest(parts=[SystemPromptPart(content)]))
            case _:
                raise ValueError("Unsupported history role")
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


def snapshot(prior: list[dict[str, Any]], query: str, answer: str) -> list[dict[str, Any]]:
    return [
        *({"role": item["role"], "content": item["content"]} for item in prior),
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer},
    ]
