"""Private ledger.v1 request schemas, bounded arguments and error responses."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RuntimeProtocolError(ValueError):
    """A bounded private-runtime request is malformed or not allowed."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


GitHubRepositoryId = Annotated[str, Field(pattern=r"^[1-9][0-9]{0,18}$")]


class RuntimeRepo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=1, max_length=2_000)
    token: str = Field(min_length=1, max_length=4_096)
    github_repository_id: GitHubRepositoryId | None = None


# Omitted and null grants both mean native read-only, including during upgrades.
ManagementId = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class RuntimeLedger(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entry_path: str = Field(default="data/main.beancount", max_length=300)
    sidecar_main_path: str | None = Field(default=None, max_length=300)
    sidecar_write_dir: str = Field(default="data/agent_inc", max_length=300)
    management_id: ManagementId | None = None


class _RuntimeCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["ledger.v1"] = "ledger.v1"
    execution_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=200)
    request_id: str | None = Field(default=None, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)
    sealed_action: dict[str, Any] | None = None
    expected_head_sha: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def check_guide_request(self) -> "_RuntimeCommand":
        operation = getattr(self, "operation", None)
        if operation == "preflight":
            if set(self.arguments) - {"include_guide"} or not isinstance(
                self.arguments.get("include_guide", False), bool
            ):
                raise ValueError("Only a boolean include_guide is accepted")
        if operation != "apply_sealed_plan" and (
            self.sealed_action is not None or self.expected_head_sha is not None
        ):
            raise ValueError("Only approved apply accepts an action or expected head")
        if operation == "apply_sealed_plan" and self.arguments:
            raise ValueError("An approved apply takes no arguments")
        return self


LedgerRead = Literal[
    "ledger_status",
    "ledger_accounts",
    "ledger_directives",
    "ledger_get_directive",
    "ledger_query",
    "ledger_inventory",
    "ledger_simulate",
]

LedgerOperation = Literal[
    "preflight",
    LedgerRead,
    "prepare_change_set",
    "prepare_guide_change",
    "apply_sealed_plan",
]


class RuntimeExecuteRequest(_RuntimeCommand):
    """Existing private protocol for hosted and developer-local execution."""

    operation: LedgerOperation
    repo: RuntimeRepo
    branch: str = Field(min_length=1, max_length=255)
    ledger: RuntimeLedger = RuntimeLedger()


class DeploymentBinding(BaseModel):
    """Public identity of a deployment, independent of the current commit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    branch: str = Field(min_length=1, max_length=255)
    config_version: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class StandaloneExecuteRequest(_RuntimeCommand):
    """An authenticated host can assert a binding but cannot select a source."""

    # Only bounded correlation IDs can reach the metadata-only stage timers.
    execution_id: str = Field(pattern=r"^[a-zA-Z0-9._:-]{1,128}$")
    request_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9._:-]{1,128}$")
    operation: LedgerOperation | Literal["identify_binding"]
    management_id: ManagementId | None = None
    binding: DeploymentBinding | None = None

    @model_validator(mode="after")
    def check_operation(self) -> "StandaloneExecuteRequest":
        if (self.operation == "identify_binding") != (self.binding is None):
            raise ValueError("A binding is required after identification")
        if self.operation == "identify_binding" and self.arguments:
            raise ValueError("This operation takes no arguments")
        if self.operation == "apply_sealed_plan":
            if (
                not self.expected_head_sha
                or self.sealed_action is None
                or set(self.sealed_action)
                != {
                    "owner_user_id",
                    "branch",
                    "base_head_sha",
                    "payload_digest",
                    "canonical_action",
                }
            ):
                raise ValueError("An exact sealed action and expected head are required")
        return self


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
