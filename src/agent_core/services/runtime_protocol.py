"""Private ledger.v1 request schemas, bounded arguments and error responses."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_QUERY_LIMIT = 100


class RuntimeProtocolError(ValueError):
    """A bounded private-runtime request is malformed or not allowed."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


class RuntimeRepo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2_000)
    token: str = Field(min_length=1, max_length=4_096)


class RuntimeLedger(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_path: str = Field(default="data/main.beancount", max_length=300)
    sidecar_main_path: str | None = Field(default=None, max_length=300)
    sidecar_write_dir: str = Field(default="data/agent_inc", max_length=300)


class RuntimeExecuteRequest(BaseModel):
    """Versioned private execution request; never exposed as an MCP schema."""

    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["ledger.v1"] = "ledger.v1"
    execution_id: str = Field(min_length=1, max_length=128)
    operation: Literal[
        "preflight",
        "search_accounts",
        "search_transactions",
        "get_transaction",
        "run_report",
        "prepare_change_set",
        "apply_sealed_plan",
        "inspect_publication_marker",
    ]
    repo: RuntimeRepo
    user_id: str = Field(min_length=1, max_length=200)
    request_id: str | None = Field(default=None, max_length=128)
    branch: str = Field(min_length=1, max_length=255)
    ledger: RuntimeLedger = RuntimeLedger()
    arguments: dict[str, Any] = Field(default_factory=dict)
    sealed_action: dict[str, Any] | None = None
    expected_head_sha: str | None = Field(default=None, max_length=128)


def argument_keys(arguments: dict[str, Any], allowed: set[str], *, path: str | None = None) -> None:
    unknown = sorted(set(arguments) - allowed)
    if unknown:
        raise RuntimeProtocolError(
            "INVALID_ARGUMENTS",
            "arguments contain unsupported fields",
            details={
                "fields": unknown,
                **({"path": path} if path else {}),
                "remediation": (
                    "Remove unsupported fields and use the canonical schema. "
                    "Do not retry the unchanged payload or invent another shape."
                ),
            },
        )


def require_text(arguments: dict[str, Any], key: str, max_length: int = 500) -> str:
    value = arguments.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be a bounded non-empty string")
    return value.strip()


def optional_text(arguments: dict[str, Any], key: str, max_length: int = 500) -> str | None:
    value = arguments.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > max_length:
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be a bounded string")
    return value.strip()


def single_line(value: object, key: str, max_length: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be a bounded string")
    if any(ord(char) < 32 for char in value):
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be a single-line string")
    return value.strip()


def iso_date(value: object, key: str) -> str:
    if not isinstance(value, str):
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be an ISO date") from exc
    if parsed.isoformat() != value:
        raise RuntimeProtocolError("INVALID_ARGUMENTS", f"{key} must be an ISO date")
    return value


def bounded_limit(arguments: dict[str, Any], maximum: int = MAX_QUERY_LIMIT) -> int:
    value = arguments.get("limit", 20)
    if not isinstance(value, int) or isinstance(value, bool) or value < 1 or value > maximum:
        raise RuntimeProtocolError("INVALID_ARGUMENTS", "limit is outside the supported bound")
    return value


def invalid_argument(message: str, path: str) -> RuntimeProtocolError:
    return RuntimeProtocolError(
        "INVALID_ARGUMENTS",
        message,
        details={
            "path": path,
            "remediation": (
                "Correct this field using the canonical operation schema. "
                "Do not retry the unchanged payload or invent another shape."
            ),
        },
    )


def runtime_error(
    code: str, message: str, *, retryable: bool = False, details: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "status": "error",
        "error": {
            "code": code,
            "message": message,
            "retryable": retryable,
            **({"details": details} if details else {}),
        },
    }
