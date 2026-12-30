"""Agent Core — stateless Beancount ledger agent HTTP server.

Endpoints:
    GET  /health           → liveness check
    POST /agent/chat       → SSE stream of agent responses (LLM + tools)
    POST /agent/stats      → JSON, spending stats scoped by conversation tag
    POST /agent/accounts   → JSON, valid account prefixes from the ledger
    POST /agent/run        → DEPRECATED, forwards to /agent/chat

The agent accepts per-request credentials (repo URL + short-lived token) and
executes ledger operations in an ephemeral workspace. No persistent state.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

import click
import uvicorn
from anyio import CancelScope
from dotenv import load_dotenv
from fastapi import APIRouter, Body, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from starlette.types import Message, Send

from agent_core.agent import PersonalFinanceAgent
from agent_core.config import WORKSPACE_READ_FRESHNESS_SECONDS, WORKSPACE_TTL_SECONDS
from agent_core.context import (
    agent_api_key,
    agent_model,
    agent_repo_url,
    agent_request_id,
    agent_user_id,
)
from agent_core.provider import (
    ModelFactory,
    RelayProvider,
    configure_provider_logging,
    generate_conversation_title,
    relay_url,
    validate_model_name,
    validate_relay_model,
)
from agent_core.services.demo_git import DemoGitService, prepare_example
from agent_core.services.onboarding.management import manage_ledger
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.operations.lifecycle import (
    RequestWorkspaceLifecycle,
    WorkspaceGitError,
    WorkspacePluginError,
)
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
    StandaloneExecuteRequest,
)
from agent_core.services.runtime_protocol import DeploymentBinding, GitHubRepositoryId, ManagementId
from agent_core.services.standalone_git import StandaloneGitService
from agent_core.services.tool_ports import create_workflow_tool_dependencies
from agent_core.services.types import LedgerConfig
from agent_core.services.uploaded_files import (
    AttachmentStore,
    UploadedFile,
    decode_uploaded_files,
)
from agent_core.services.workspace import CachedWorkspaceManager, GitService

# Load environment from project root (agent-core/).  .env.local overrides .env.
_project_root = Path(__file__).resolve().parent.parent.parent
if os.environ.get("AGENT_MODE", "").strip().lower() not in {"demo", "standalone"}:
    load_dotenv(_project_root / ".env")
    load_dotenv(_project_root / ".env.local", override=True)

logging.basicConfig(level=logging.INFO)
configure_provider_logging()
logger = logging.getLogger(__name__)

if os.environ.get("AGENT_MODE") == "cloud" and not os.environ.get("OPENAI_API_KEY"):
    logger.warning("OPENAI_API_KEY is not set (AGENT_MODE=cloud)")

_mode = os.environ.get("AGENT_MODE", "").strip().lower()
_demo = _mode == "demo"
_standalone = _mode == "standalone"
_relay = None if _demo else relay_url()
_git_service: GitService
if _standalone:
    if WORKSPACE_TTL_SECONDS < 0:
        raise ValueError("Standalone mode requires a finite workspace TTL")
    _git_service = StandaloneGitService.from_deployment()
elif _demo:
    _git_service = DemoGitService()
else:
    _git_service = GitService.from_environment(_mode, os.environ.get("LOCAL_REPO_URL", ""))
_cache_manager = CachedWorkspaceManager(
    _git_service,
    ttl_seconds=3600 if _demo else WORKSPACE_TTL_SECONDS,
    read_freshness_seconds=0 if _demo or _standalone else WORKSPACE_READ_FRESHNESS_SECONDS,
)
_standalone_cache = tempfile.TemporaryDirectory(prefix="bean_standalone_") if _standalone else None
if _standalone_cache:
    # Keep active request copies out of the cache sweeper's orphan scan.
    _cache_manager.CACHE_ROOT = str(Path(_standalone_cache.name) / "cache")
if isinstance(_git_service, DemoGitService):
    _cache_manager.CACHE_ROOT = str(_git_service.root / "cache")


async def _prune_workspaces(interval: float = 300) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            if isinstance(_git_service, DemoGitService):
                await run_blocking(_git_service.cleanup)
            await run_blocking(_cache_manager.cleanup_expired, idle_only=True)
        except Exception:
            logger.warning("workspace cleanup failed")


@asynccontextmanager
async def _lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    cleanup = (
        asyncio.create_task(_prune_workspaces())
        if _standalone or isinstance(_git_service, DemoGitService)
        else None
    )
    try:
        yield
    finally:
        if cleanup:
            cleanup.cancel()
            await asyncio.gather(cleanup, return_exceptions=True)
        await run_blocking(_cache_manager.close)
        if _standalone_cache:
            await run_blocking(_standalone_cache.cleanup)
        if isinstance(_git_service, DemoGitService):
            await run_blocking(_git_service.close)


app = FastAPI(
    title="Agent Core", version="0.2.0", lifespan=_lifespan,
    openapi_url=None if _standalone else "/openapi.json",
)
_agent_routes = APIRouter()
if not _standalone:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

if isinstance(_git_service, DemoGitService):
    demo_git = _git_service

    @app.post("/demo/start", response_model=None)
    async def start_demo(
        workspace_id: str,
        request: Request,
        user_id: str = Body(
            embed=True, min_length=1, max_length=200, pattern=r"^[a-zA-Z0-9._:-]+$"
        ),
    ) -> dict[str, object] | JSONResponse:
        try:
            return await run_blocking(prepare_example, demo_git, workspace_id, user_id)
        except Exception as error:
            request_id = request.headers.get("x-request-id", "")
            logger.warning(
                "demo setup failed request_id=%s error_type=%s",
                request_id
                if request_id.replace("-", "").isalnum() and len(request_id) <= 64
                else "-",
                type(error).__name__,
            )
            return _error_envelope("DEMO_UNAVAILABLE", "Demo unavailable.", 503)


class _LazyAgentOrchestrator:
    """Keep model graph construction off the deterministic private runtime path."""

    def __init__(self, cache_manager: CachedWorkspaceManager, git_service: GitService) -> None:
        self._cache_manager = cache_manager
        self._git_service = git_service
        self._instance: AgentOrchestrator | None = None

    def _ensure(self) -> AgentOrchestrator:
        if self._instance is None:
            agent = PersonalFinanceAgent(
                tool_dependencies_factory=create_workflow_tool_dependencies,
            )
            self._instance = AgentOrchestrator(agent, self._cache_manager, self._git_service)
        return self._instance

    def __getattr__(self, name: str) -> Any:
        return getattr(self._ensure(), name)


_orchestrator = _LazyAgentOrchestrator(_cache_manager, _git_service)


def _ledger_workspace(prefix: str) -> str:
    # GitService.copy recreates the leaf directory. Keep standalone snapshots
    # beneath a private parent throughout copying, replay and cleanup.
    parent = _standalone_cache.name if _standalone_cache else None
    return tempfile.mkdtemp(prefix=prefix, dir=parent)


_ledger_lifecycle = RequestWorkspaceLifecycle(
    _cache_manager, _git_service, workspace_factory=_ledger_workspace,
)
_runtime = PrivateLedgerRuntime(_ledger_lifecycle)

try:
    _cache_manager.cleanup_expired()
except Exception:
    logger.warning("Cache cleanup at startup failed", exc_info=True)


# ---------------------------------------------------------------------------
# Payload sanitization
# ---------------------------------------------------------------------------


def _mask_secret(value: str, prefix: str) -> str:
    """Mask a secret, keeping only the prefix and last 4 characters."""
    if not value:
        return value
    if len(value) <= len(prefix) + 4:
        return value[: len(prefix)] + "***"
    return f"{value[: len(prefix)]}***...***{value[-4:]}"


def sanitize_payload(body: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a copy of the request body with sensitive fields masked.

    Masks api_key (sk-***...***) and repo.token (ghs_***...***) fields.
    Does not mutate the original dict.
    """
    if body is None:
        return None
    sanitized = json.loads(json.dumps(body))  # deep copy via JSON round-trip
    sanitized.pop("grant", None)
    if "api_key" in sanitized and isinstance(sanitized["api_key"], str):
        sanitized["api_key"] = _mask_secret(sanitized["api_key"], "sk-")
    if "repo" in sanitized and isinstance(sanitized["repo"], dict):
        token = sanitized["repo"].get("token")
        if isinstance(token, str):
            sanitized["repo"]["token"] = _mask_secret(token, "ghs_")
    return sanitized


# ---------------------------------------------------------------------------
# Error helpers
# ---------------------------------------------------------------------------


def _error_envelope(
    code: str, message: str, status_code: int, details: dict[str, Any] | None = None
) -> JSONResponse:
    """Build a standard error JSON response envelope."""
    err: dict[str, Any] = {"code": code, "message": message}
    if details:
        err["details"] = details
    return JSONResponse(
        content={"status": "error", "error": err},
        status_code=status_code,
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)


def _digest_object(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _verify_apply_request(
    req: "ApplyPendingActionRequest",
    pending_action: dict[str, Any],
) -> JSONResponse | None:
    if not req.pending_action_id or not req.payload_digest or not req.integrity_digest:
        return _error_envelope(
            "INVALID_PENDING_ACTION",
            "top-level pending_action_id, payload_digest, and integrity_digest are required",
            400,
        )

    embedded_action_id = pending_action.get("pending_action_id")
    if not isinstance(embedded_action_id, str) or not embedded_action_id:
        return _error_envelope(
            "INTEGRITY_FAILED",
            "Pending action payload is missing an immutable identifier.",
            409,
        )
    if req.pending_action_id != embedded_action_id:
        return _error_envelope(
            "INTEGRITY_FAILED",
            "Pending action identifier does not match payload.",
            409,
        )

    expected_payload_digest = _digest_object(pending_action)
    if req.payload_digest != expected_payload_digest:
        return _error_envelope(
            "INTEGRITY_FAILED",
            "Pending action payload digest does not match payload.",
            409,
        )

    embedded_digest = pending_action.get("digest")
    embedded_signature = pending_action.get("signature")
    if embedded_digest != req.integrity_digest:
        return _error_envelope(
            "INTEGRITY_FAILED",
            "Pending action integrity digest does not match payload.",
            409,
        )
    if embedded_signature and embedded_signature != f"sha256:{req.integrity_digest}":
        return _error_envelope(
            "INTEGRITY_FAILED",
            "Pending action signature does not match payload.",
            409,
        )
    return None


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class RepoInfo(BaseModel):
    url: str
    token: str
    branch: str | None = Field(default=None, max_length=255)
    github_repository_id: GitHubRepositoryId | None = None

    @field_validator("branch")
    @classmethod
    def short_branch(cls, value: str | None) -> str | None:
        if value is not None and (
            GitService._validate_branch(value) != value
            or value in {"HEAD", "@"}
            or "@{" in value
            or value.endswith(".")
            or "]" in value or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or any(not part or part.startswith(".") or part.endswith(".lock")
                   for part in value.split("/"))
        ):
            raise ValueError("Expected a short branch name")
        return value


def _selected_repo(repo: RepoInfo) -> RepoInfo:
    # Discovery runs before a ledger is selected. Once selected, a cloud
    # operation must not infer the remote HEAD or key caches by URL alone.
    if _mode == "cloud" and not (repo.branch and repo.github_repository_id):
        raise ValueError("Missing selected ledger identity")
    return repo


SelectedRepo = Annotated[RepoInfo, AfterValidator(_selected_repo)]


def _calendar_day(value: object) -> date:
    if isinstance(value, str) and (parsed := date.fromisoformat(value)).isoformat() == value:
        return parsed
    raise ValueError("Expected a calendar date in YYYY-MM-DD format")


CalendarDay = Annotated[date, BeforeValidator(_calendar_day)]


class ChatStreamResponse(StreamingResponse):
    """Close the generator in its owning task even when ASGI send is interrupted."""

    heartbeat_seconds = 15

    async def stream_response(self, send: Send) -> None:
        # Keep the HTTP connection alive while tools run or the SDK consumes
        # provider comments. Never feed these local pulses to the provider.
        lock = asyncio.Lock()
        streaming = False

        async def write(message: Message) -> None:
            nonlocal streaming
            async with lock:
                await send(message)
                streaming = message["type"] == "http.response.start" or message.get(
                    "more_body", False
                )

        task = asyncio.create_task(self._send_events(write))
        try:
            while not task.done():
                done, _ = await asyncio.wait({task}, timeout=self.heartbeat_seconds)
                if done:
                    break
                async with lock:
                    if streaming and not task.done():
                        await send({
                            "type": "http.response.body",
                            "body": b": keep-alive\n\n",
                            "more_body": True,
                        })
            await task
        finally:
            if not task.done():
                task.cancel()
                with CancelScope(shield=True):
                    await asyncio.gather(task, return_exceptions=True)

    async def _send_events(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            with CancelScope(shield=True):
                if isinstance(self.body_iterator, AsyncGenerator):
                    await self.body_iterator.aclose()


class ChatConversationMeta(BaseModel):
    workflow_id: str | None = None
    id: str | None = None
    tag: str | None = None
    account_whitelist: list[str] | None = None


class StatsConversationMeta(BaseModel):
    tag: str


class LedgerPayload(BaseModel):
    management_id: ManagementId | None = None
    entry_path: str
    sidecar_main_path: str | None = None
    sidecar_write_dir: str


class _BuiltinChat(BaseModel):
    repo: SelectedRepo
    as_of: CalendarDay | None = None
    user_id: str
    request_id: str | None = None
    agent_run_id: str | None = None
    api_key: str
    model: str = os.environ.get("OPENAI_MODEL", "gpt-4o")
    conversation: ChatConversationMeta = ChatConversationMeta()
    messages: list[dict[str, Any]] = []
    ledger: LedgerPayload | None = None
    uploaded_files: list[dict[str, str]] = Field(default_factory=list)


class ChatRequest(_BuiltinChat):
    """Unversioned chat accepts a user message only."""

    query: str
    resume_after_publication: None = None


class _RelayRequest(BaseModel):
    """Authenticated recipient for either private operation."""

    model_config = ConfigDict(extra="forbid")
    grant: str = Field(pattern=r"^[a-zA-Z0-9._~-]{1,2048}$", repr=False)
    provider: RelayProvider
    model: str
    user_id: str = Field(pattern=r"^[a-zA-Z0-9._:-]{1,200}$")
    request_id: str = Field(pattern=r"^[a-zA-Z0-9._:-]{1,128}$")
    binding: DeploymentBinding | None = None

    @model_validator(mode="after")
    def supported_model(self):
        validate_relay_model(self.model)
        if not _standalone and "binding" in self.model_fields_set:
            raise ValueError("Hosted requests do not accept a standalone binding")
        return self


class RelayTitleRequest(_RelayRequest):
    """A single-use title grant has no repository or history fields."""

    query: str


class ChatGuide(BaseModel):
    """Only private, recipient-bound chat may request a transient guide."""

    model_config = ConfigDict(extra="forbid")
    head_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    branch: str = Field(min_length=1, max_length=1024)
    digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class PublishedRevision(BaseModel):
    """The host checked the receipt. No model-authored instruction is accepted."""

    model_config = ConfigDict(extra="forbid")
    commit_sha: str = Field(pattern=r"^[0-9a-f]{40}$")


class _PrivateTurn(BaseModel):
    # A null query also prevents an older worker from replaying a user turn.
    query: str | None
    resume_after_publication: PublishedRevision | None = None
    guide_context: ChatGuide | None = None

    @model_validator(mode="after")
    def one_trigger(self):
        if (self.query is None) != (self.resume_after_publication is not None):
            raise ValueError("Expected one trigger")
        return self


class RelayChatRequest(_RelayRequest, _PrivateTurn):
    management_id: ManagementId | None = None
    as_of: CalendarDay | None = None
    agent_run_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9._:-]{1,128}$")
    conversation: ChatConversationMeta
    messages: list[dict[str, Any]] = Field(default_factory=list)
    uploaded_files: list[dict[str, str]] = Field(default_factory=list)
    repo: SelectedRepo | None = None
    ledger: LedgerPayload | None = None

    @model_validator(mode="after")
    def deployment_source(self):
        if _standalone:
            if (
                self.binding is None
                or {"repo", "ledger"} & self.model_fields_set
                or self.uploaded_files
            ):
                raise ValueError("Standalone chat requires only a binding")
        elif self.repo is None or self.ledger is None:
            raise ValueError("Hosted chat requires repository and ledger")
        return self


class StatsRequest(BaseModel):
    repo: SelectedRepo
    user_id: str
    request_id: str | None = None
    conversation: StatsConversationMeta
    ledger: LedgerPayload | None = None


class AccountsRequest(BaseModel):
    repo: SelectedRepo
    user_id: str
    request_id: str | None = None
    ledger: LedgerPayload | None = None


class CacheWarmRequest(BaseModel):
    repo: SelectedRepo
    user_id: str
    request_id: str | None = None
    ledger: LedgerPayload | None = None


class ApplyPendingActionRequest(BaseModel):
    repo: SelectedRepo
    user_id: str
    request_id: str | None = None
    workflow_id: str | None = None
    pending_action_id: str
    payload_digest: str
    integrity_digest: str
    opaque_payload: dict[str, Any] | None = None
    pending_action: dict[str, Any] | None = None
    approval_proof: dict[str, Any] | None = None
    ledger: LedgerPayload | None = None


class ConversationTitleRequest(BaseModel):
    user_id: str
    request_id: str | None = None
    api_key: str
    model: str = os.environ.get("OPENAI_MODEL", "gpt-4o")
    query: str


class BoundChatRequest(_BuiltinChat, _PrivateTurn):
    builtin_domain: str


class BoundTitleRequest(ConversationTitleRequest):
    builtin_domain: str


class CheckPendingActionBatchRequest(BaseModel):
    pending_actions: list[dict[str, Any]]
    ledger: LedgerPayload | None = None


class OnboardingDiscoveryRequest(BaseModel):
    repo: SelectedRepo
    user_id: str
    request_id: str | None = None
    entry_path: str | None = None
    expected_head_sha: str | None = None


class OnboardingSetupRequest(BaseModel):
    approved_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    repo: SelectedRepo
    user_id: str
    request_id: str | None = None
    operation: str
    entry_path: str | None = None
    sidecar_main_path: str | None = None
    sidecar_write_dir: str | None = None
    ledger_title: str | None = None
    operating_currency: str | None = None
    expected_head_sha: str | None = None


def _ledger_config(payload: LedgerPayload | None) -> LedgerConfig | None:
    if _demo:
        # Guest workspaces have a fixed isolated template with no external origin.
        return LedgerConfig()
    if payload is None:
        return LedgerConfig(management_id=None) if _mode == "cloud" else None
    return LedgerConfig(
        entry_path=payload.entry_path,
        sidecar_main_path=payload.sidecar_main_path,
        sidecar_write_dir=payload.sidecar_write_dir,
        management_id=payload.management_id,
    )


# ---------------------------------------------------------------------------
# Exception handler — sanitize sensitive fields in error responses
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Log metadata-only details on unhandled exceptions."""
    logger.error(
        "Unhandled exception for %s %s request_id=%s error_type=%s",
        request.method,
        request.url.path,
        request.headers.get("x-request-id"),
        type(exc).__name__,
    )
    return _error_envelope("INTERNAL_ERROR", "Internal agent-core error", 500)


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "0.2.0",
        "beancount": "3.0.0",
    }


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.url.path.startswith("/ledger/v1/") or request.url.path.startswith("/agent/"):
        # FastAPI's default validation response includes rejected input values.
        return _error_envelope("INVALID_REQUEST", "Invalid private ledger request", 422)
    return await request_validation_exception_handler(request, exc)


def _private_auth(request: Request) -> JSONResponse | None:
    configured_secret = os.environ.get("LEDGER_RUNTIME_SECRET", "")
    if not configured_secret and not _standalone:
        configured_secret = os.environ.get("AGENT_CORE_PRIVATE_SHARED_SECRET", "")
    presented_secret = request.headers.get("x-agent-core-secret", "")
    if not configured_secret.strip():
        return _error_envelope(
            "PRIVATE_RUNTIME_UNAVAILABLE",
            "Private ledger runtime is not configured",
            503,
        )
    if not presented_secret or not hmac.compare_digest(
        presented_secret.encode(), configured_secret.encode()
    ):
        return _error_envelope("UNAUTHORIZED", "Private ledger runtime authentication failed", 401)
    return None


class ManagementRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=200)
    request_id: str | None = Field(default=None, max_length=128)
    repo: SelectedRepo | None = None
    entry_path: str | None = Field(default=None, min_length=1, max_length=300)
    binding: DeploymentBinding | None = None
    approved_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


@app.post("/ledger/v1/management")
async def ledger_management(req: ManagementRequest, request: Request):
    """Owner setup only. The caller must claim an exact preview before confirmation."""
    if error := _private_auth(request):
        return error
    if isinstance(_git_service, StandaloneGitService):
        if req.repo or req.entry_path or req.binding != _git_service.binding:
            return _error_envelope("BINDING_MISMATCH", "Check the configured binding", 409)
        branch = _git_service.binding.branch
        entry = _git_service.config.entry_path
        url, token, repository_id = _git_service.cache_identity, None, None
    elif (
        not _demo and req.repo and req.repo.branch and req.repo.github_repository_id
        and not req.binding and req.entry_path
    ):
        branch, entry = req.repo.branch, req.entry_path
        url, token, repository_id = req.repo.url, req.repo.token, req.repo.github_repository_id
    else:
        return _error_envelope("INVALID_REQUEST", "Expected a selected ledger", 400)
    try:
        return await run_blocking(
            manage_ledger, _ledger_lifecycle, owner=req.user_id, branch=branch, repo_url=url,
            token=token, repository_id=repository_id, entry=entry, approved=req.approved_digest,
        )
    except RuntimeProtocolError as exc:
        return _error_envelope(exc.code, "Check the ledger setup", 409)
    except WorkspacePluginError:
        return _error_envelope("UNSAFE_LEDGER", "Check the ledger setup", 409)
    except WorkspaceGitError as exc:
        return _error_envelope(exc.code, "Check repository access", 409)
    except Exception as exc:
        logger.error("ledger-management failed error_type=%s", type(exc).__name__)
        code = "PUBLICATION_UNCONFIRMED" if req.approved_digest else "LAYOUT_CONFLICT"
        return _error_envelope(code, "Check the repository before continuing", 409)


@app.post("/ledger/v1/execute")
async def ledger_runtime_execute(
    req: StandaloneExecuteRequest | RuntimeExecuteRequest, request: Request,
):
    """Execute one authenticated, deterministic private ledger command."""
    if error := _private_auth(request):
        return error
    if _standalone != isinstance(req, StandaloneExecuteRequest):
        return _error_envelope("INVALID_REQUEST", "Request does not match deployment mode", 400)
    if _mode == "cloud" and isinstance(req, RuntimeExecuteRequest):
        try:
            if not req.repo.github_repository_id:
                raise ValueError("Missing repository identity")
            RepoInfo.short_branch(req.branch)
        except ValueError:
            return _error_envelope("INVALID_REQUEST", "Invalid private ledger request", 422)
    try:
        result = await _runtime.execute(req)
    except RuntimeProtocolError as error:
        details = error.details
        if _standalone:
            details = {key: value for key, value in details.items() if key != "fields"}
        return _error_envelope(error.code, str(error), 400, details)
    except Exception as error:
        logger.error(
            "ledger-runtime failed execution_id=%s operation=%s error_type=%s",
            req.execution_id,
            req.operation,
            type(error).__name__,
        )
        return _error_envelope("INTERNAL_ERROR", "Private ledger runtime failed", 500)
    return result


def _builtin_domain(factory: ModelFactory) -> str | None:
    endpoint = factory.base_url or "https://api.openai.com/v1"
    return urlparse(endpoint).hostname


# Keep the built-in recipient discoverable after a hosted relay rollback.
if _relay or (not _standalone and not _demo):
    @app.get("/agent/v1/capabilities")
    async def private_capabilities(request: Request):
        if error := _private_auth(request):
            return error
        result: dict[str, Any] = {
            "version": int(bool(_relay)), "standalone": _standalone, "ledger_guide": 1,
        }
        if _relay:
            result["model_catalog"] = 1
        if not _standalone:
            result["builtin_domain"] = _builtin_domain(ModelFactory.from_environment())
        return result


if not _standalone and not _demo:
    # A previously confirmed recipient must still match on the actual worker,
    # including when capabilities and inference hit different revisions.
    @app.post("/agent/v1/builtin/chat")
    async def bound_chat(req: BoundChatRequest, request: Request):
        if error := _private_auth(request):
            return error
        factory = ModelFactory.from_environment()
        if req.builtin_domain != _builtin_domain(factory):
            return _error_envelope("MODEL_UNAVAILABLE", "Model recipient changed", 409)
        return _stream_chat(req, factory, private_request=request)

    @app.post("/agent/v1/builtin/conversation-title")
    async def bound_title(req: BoundTitleRequest, request: Request):
        if error := _private_auth(request):
            return error
        factory = ModelFactory.from_environment()
        if req.builtin_domain != _builtin_domain(factory):
            return _error_envelope("MODEL_UNAVAILABLE", "Model recipient changed", 409)
        return await _generate_title(req, factory)


if _relay:
    @app.post("/agent/v1/chat")
    async def private_chat(req: RelayChatRequest, request: Request):
        if error := _private_auth(request):
            return error
        return _stream_chat(req, private_request=request)

    @app.post("/agent/v1/conversation-title")
    async def private_title(req: RelayTitleRequest, request: Request):
        if error := _private_auth(request):
            return error
        # A restart may change the origin after the application's preflight.
        if _standalone and (
            not isinstance(_git_service, StandaloneGitService)
            or req.binding != _git_service.binding
        ):
            return _error_envelope("BINDING_MISMATCH", "Deployment binding changed", 409)
        rid_token = agent_request_id.set(req.request_id)
        try:
            title = await generate_conversation_title(
                req.query, req.grant, req.model,
                factory=ModelFactory(_relay, relay_provider=req.provider),
            )
        except Exception:
            title = ""
        finally:
            agent_request_id.reset(rid_token)
        if not title:
            return _error_envelope("TITLE_UNAVAILABLE", "Title generation failed", 502)
        return {"status": "ok", "title": title}


# ---------------------------------------------------------------------------
# POST /agent/chat — full agent loop, SSE streaming
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/chat")
async def agent_chat(req: ChatRequest):
    return _stream_chat(req)


def _stream_chat(
    req: ChatRequest | BoundChatRequest | RelayChatRequest, factory: ModelFactory | None = None,
    *, private_request: Request | None = None,
):
    # Only the two authenticated chat routes can opt in. Older workers
    # ignore this header, including the relay's strict request body parser.
    tool_details = bool(
        private_request is not None and not _demo and req.conversation.id
        and re.fullmatch(r"[a-zA-Z0-9._:-]{1,128}", req.agent_run_id or "")
        and private_request.headers.getlist("x-beanpilot-tool-detail") == ["1"]
    )
    publication = req.resume_after_publication
    query = req.query
    if publication:
        # A fresh execution reads only retained conversation messages. An
        # evicted user turn or a stale attachment must not become a new request.
        query = next(
            (m.get("content") for m in reversed(req.messages) if m.get("role") == "user"),
            None,
        )
        if (
            not req.conversation.id
            or not req.agent_run_id
            or req.uploaded_files
            or not isinstance(query, str)
            or not query.strip()
            or req.messages[-1].get("role") not in ("assistant", "system")
        ):
            return _error_envelope("INVALID_REQUEST", "Incomplete publication context", 422)
    if query is None:
        return _error_envelope("INVALID_REQUEST", "Missing trigger", 422)
    start_time = time.monotonic()
    workspace_path: str | None = f"/tmp/bean_workspace_{uuid.uuid4().hex[:12]}"
    token: str | None
    orchestrator = _orchestrator
    if isinstance(req, RelayChatRequest):
        if not _relay:
            return _error_envelope("MODEL_UNAVAILABLE", "Model relay is unavailable", 503)
        api_key = req.grant
        git = _git_service if isinstance(_git_service, StandaloneGitService) else None
        agent = PersonalFinanceAgent(
            model_factory=ModelFactory(_relay, relay_provider=req.provider),
            standalone=_standalone,
        )
        from functools import partial

        orchestrator = AgentOrchestrator(
            agent, _cache_manager, _git_service, workspace_factory=_ledger_workspace,
            branch=git.binding.branch if git else None,
            seal_preview=partial(
                _runtime.seal_chat_preview, management_id=req.management_id
            ) if git else None,
        )
    else:
        api_key = req.api_key
        if factory:
            orchestrator = AgentOrchestrator(
                PersonalFinanceAgent(
                    model_factory=factory,
                    tool_dependencies_factory=create_workflow_tool_dependencies,
                ),
                _cache_manager, _git_service,
            )
    if _standalone:
        if (
            not isinstance(_git_service, StandaloneGitService)
            or not isinstance(req, RelayChatRequest)
            or req.binding != _git_service.binding
        ):
            return _error_envelope("BINDING_MISMATCH", "Deployment binding changed", 409)
        repo_url, token = _git_service.cache_identity, None
        workspace_path = None
        from dataclasses import replace

        ledger_config = replace(
            _git_service.config,
            management_id=req.management_id if _git_service.write_available else None,
        )
    else:
        if req.repo is None:
            return _error_envelope("INVALID_REQUEST", "Repository required", 400)
        repo_url, token = req.repo.url, req.repo.token
        try:
            ledger_config = _ledger_config(req.ledger)
        except ValueError:
            return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)
    try:
        uploaded_files: list[UploadedFile] = decode_uploaded_files(req.uploaded_files)
    except ValueError:
        return _error_envelope("INVALID_ATTACHMENT", "Uploaded file could not be processed", 400)
    try:
        req.model = validate_model_name(req.model)
    except ValueError as e:
        logger.error("agent-chat invalid model configuration: %s", e)
        return _error_envelope("INVALID_MODEL_CONFIG", str(e), 400)

    logger.info(
        "agent-chat user_id=%s request_id=%s conv_id=%s message_count=%s "
        "has_tag=%s whitelist_count=%s model=%s",
        req.user_id,
        req.request_id,
        req.conversation.id,
        len(req.messages),
        bool(req.conversation.tag),
        len(req.conversation.account_whitelist or []),
        # A private model ID may include the owner's organization or project.
        f"relay/{req.provider}" if isinstance(req, RelayChatRequest) else req.model,
    )

    async def event_stream():
        repo_tok = agent_repo_url.set(repo_url)
        model_tok = agent_model.set(req.model)
        api_tok = agent_api_key.set(api_key if isinstance(req, _BuiltinChat) else None)
        uid_tok = agent_user_id.set(req.user_id)
        rid_tok = agent_request_id.set(req.request_id)
        chunk_count = 0
        terminal_code = "OK"
        terminal_status = "incomplete"
        history_snapshot_seen = False
        attachment_store: AttachmentStore | None = None

        try:
            attachment_store = AttachmentStore(uploaded_files)
            stream = orchestrator.run(
                workspace_path=workspace_path,
                repo_url=repo_url,
                token=token,
                branch=req.repo.branch if req.repo else None,
                github_repository_id=req.repo.github_repository_id if req.repo else None,
                as_of=req.as_of,
                agent_run_id=req.agent_run_id,
                user_id=req.user_id,
                request_id=req.request_id,
                api_key=api_key,
                model=req.model,
                query=query,
                conversation_meta={
                    "id": req.conversation.id,
                    "workflow_id": req.conversation.workflow_id,
                    "name": "agent-chat",
                    "tag": req.conversation.tag,
                    "account_whitelist": req.conversation.account_whitelist,
                    "attachment_blocks": attachment_store.manifest_blocks(),
                    "attachment_store": attachment_store,
                    **({"tool_details": True} if tool_details else {}),
                    **({"published_revision": publication.commit_sha} if publication else {}),
                    **({"guide_context": req.guide_context.model_dump(exclude_none=True)}
                       if isinstance(req, (BoundChatRequest, RelayChatRequest))
                       and req.guide_context else {}),
                },
                messages=req.messages,
                ledger_config=ledger_config,
            )
            async with aclosing(stream):
                async for chunk in stream:
                    chunk_count += 1
                    if chunk.get("type") == "history_snapshot":
                        history_snapshot_seen = True
                    if chunk.get("type") == "fatal":
                        terminal_status = "failed"
                        terminal_code = str(chunk.get("code") or "INTERNAL_ERROR")
                    if chunk.get("type") == "history_snapshot":
                        yield f"data: {json.dumps(chunk, default=str)}\n\n"
                    elif chunk.get("type") == "tool_detail":
                        if tool_details:
                            data = json.dumps(chunk, ensure_ascii=False, separators=(",", ":"))
                            yield f"data: {data}\n\n"
                    else:
                        yield f"data: {json.dumps(chunk)}\n\n"
            if terminal_status != "failed":
                if not history_snapshot_seen:
                    raise ValueError("Missing history snapshot")
                terminal_status = "completed"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error("agent-chat error error_type=%s", type(e).__name__)
            terminal_status = "failed"
            terminal_code = "INTERNAL_ERROR"
            fatal = {
                "type": "fatal",
                "code": "INTERNAL_ERROR",
                "message": "Internal agent-core error",
            }
            yield f"data: {json.dumps(fatal)}\n\n"
            yield "data: [DONE]\n\n"
        finally:
            if attachment_store is not None:
                attachment_store.cleanup()
            logger.info(
                "agent-chat completed user_id=%s request_id=%s conv_id=%s "
                "status=%s code=%s chunk_count=%s history_snapshot=%s duration_ms=%s",
                req.user_id,
                req.request_id,
                req.conversation.id,
                terminal_status,
                terminal_code,
                chunk_count,
                history_snapshot_seen,
                int((time.monotonic() - start_time) * 1000),
            )
            agent_request_id.reset(rid_tok)
            agent_user_id.reset(uid_tok)
            agent_api_key.reset(api_tok)
            agent_model.reset(model_tok)
            agent_repo_url.reset(repo_tok)

    return ChatStreamResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store" if tool_details else "no-cache"},
    )


# ---------------------------------------------------------------------------
# POST /agent/conversation-title — lightweight title generation, JSON
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/actions/check-batch")
async def agent_check_pending_action_batch(req: CheckPendingActionBatchRequest):
    from .services.mutations.batches import check_independent_batch

    try:
        config = _ledger_config(req.ledger)
    except ValueError:
        return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)
    code = check_independent_batch(req.pending_actions, config)
    return {
        "status": "error" if code else "ok",
        "publication_outcome": "not_published",
        **(
            {"error": {"code": code, "message": "Prepare and review a new change set."}}
            if code
            else {}
        ),
    }


@_agent_routes.post("/agent/actions/apply")
async def agent_apply_pending_action(req: ApplyPendingActionRequest):
    start_time = time.monotonic()
    try:
        ledger_config = _ledger_config(req.ledger)
    except ValueError:
        return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)

    logger.info(
        "agent-actions-apply user_id=%s request_id=%s action_type=%s",
        req.user_id,
        req.request_id,
        (req.pending_action or req.opaque_payload or {}).get("action_type"),
    )
    pending_action = req.pending_action or req.opaque_payload
    if not pending_action:
        return _error_envelope("INVALID_PENDING_ACTION", "pending action payload is required", 400)
    apply_integrity_error = _verify_apply_request(req, pending_action)
    if apply_integrity_error:
        return JSONResponse(
            content={
                **json.loads(bytes(apply_integrity_error.body)),
                "publication_outcome": "not_published",
            },
            status_code=apply_integrity_error.status_code,
        )
    result = await _orchestrator.run_apply_pending_action(
        repo_url=req.repo.url,
        token=req.repo.token,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        user_id=req.user_id,
        request_id=req.request_id,
        pending_action=pending_action,
        approval_proof=req.approval_proof,
        ledger_config=ledger_config,
    )
    if "usage" not in result:
        result["usage"] = {"duration_ms": int((time.monotonic() - start_time) * 1000)}
    logger.info(
        "agent-actions-apply completed user_id=%s request_id=%s status=%s "
        "error_code=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        result.get("status"),
        (result.get("error") or {}).get("code"),
        result.get("usage", {}).get("duration_ms"),
    )
    if result.get("error"):
        return JSONResponse(
            content=result,
            status_code=409 if result.get("publication_outcome") == "not_published" else 500,
        )
    return result


@_agent_routes.post("/agent/conversation-title")
async def agent_conversation_title(req: ConversationTitleRequest):
    return await _generate_title(req, None)


async def _generate_title(req: ConversationTitleRequest, factory: ModelFactory | None):
    start_time = time.monotonic()
    try:
        model = validate_model_name(req.model)
    except ValueError as e:
        logger.error("agent-conversation-title invalid model configuration: %s", e)
        return _error_envelope("INVALID_MODEL_CONFIG", str(e), 400)

    logger.info(
        "agent-conversation-title user_id=%s request_id=%s model=%s query_length=%s",
        req.user_id,
        req.request_id,
        model,
        len(req.query),
    )
    try:
        if factory:
            title = await generate_conversation_title(
                req.query, req.api_key, model, factory=factory
            )
        else:
            title = await generate_conversation_title(req.query, req.api_key, model)
    except Exception:
        # Provider exceptions may include credentials or prompt text.
        title = ""
    if not title:
        logger.warning(
            "agent-conversation-title completed user_id=%s request_id=%s "
            "status=error error_code=TITLE_UNAVAILABLE duration_ms=%s",
            req.user_id,
            req.request_id,
            int((time.monotonic() - start_time) * 1000),
        )
        return _error_envelope("TITLE_UNAVAILABLE", "Title generation failed", 502)
    logger.info(
        "agent-conversation-title completed user_id=%s request_id=%s status=ok duration_ms=%s",
        req.user_id,
        req.request_id,
        int((time.monotonic() - start_time) * 1000),
    )
    return {
        "status": "ok",
        "title": title,
        "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
    }


# ---------------------------------------------------------------------------
# POST /agent/stats — spending stats scoped by conversation tag, JSON
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/stats")
async def agent_stats(req: StatsRequest):
    start_time = time.monotonic()
    try:
        ledger_config = _ledger_config(req.ledger)
    except ValueError:
        return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)

    logger.info(
        "agent-stats user_id=%s request_id=%s has_tag=%s",
        req.user_id,
        req.request_id,
        bool(req.conversation.tag),
    )

    tag = req.conversation.tag
    if not tag:
        return _error_envelope("INVALID_REQUEST", "conversation.tag is required", 400)

    result = await _orchestrator.run_stats(
        repo_url=req.repo.url,
        token=req.repo.token,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        user_id=req.user_id,
        request_id=req.request_id,
        tag=tag,
        ledger_config=ledger_config,
    )

    if result.get("status") == "error":
        error = result.get("error", {})
        logger.warning(
            "agent-stats completed user_id=%s request_id=%s status=error "
            "error_code=%s duration_ms=%s",
            req.user_id,
            req.request_id,
            error.get("code"),
            int((time.monotonic() - start_time) * 1000),
        )
        return JSONResponse(
            content={
                "status": "error",
                "error": error,
                "tag": tag,
                "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
            },
            status_code=500,
        )

    logger.info(
        "agent-stats completed user_id=%s request_id=%s status=ok row_count=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        len(result.get("rows", [])),
        int((time.monotonic() - start_time) * 1000),
    )
    return {
        "status": "ok",
        "tag": tag,
        "rows": result.get("rows", []),
        "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
    }


# ---------------------------------------------------------------------------
# POST /agent/accounts — valid account prefixes, JSON
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/accounts")
async def agent_accounts(req: AccountsRequest):
    start_time = time.monotonic()
    try:
        ledger_config = _ledger_config(req.ledger)
    except ValueError:
        return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)

    logger.info(
        "agent-accounts user_id=%s request_id=%s",
        req.user_id,
        req.request_id,
    )

    result = await _orchestrator.run_accounts(
        repo_url=req.repo.url,
        token=req.repo.token,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        user_id=req.user_id,
        request_id=req.request_id,
        ledger_config=ledger_config,
    )

    if result.get("status") == "error":
        error = result.get("error", {})
        logger.warning(
            "agent-accounts completed user_id=%s request_id=%s status=error "
            "error_code=%s duration_ms=%s",
            req.user_id,
            req.request_id,
            error.get("code"),
            int((time.monotonic() - start_time) * 1000),
        )
        return JSONResponse(
            content={"status": "error", "error": error},
            status_code=400 if error.get("code") == "SETUP_REQUIRED" else 500,
        )

    logger.info(
        "agent-accounts completed user_id=%s request_id=%s status=ok "
        "account_count=%s raw_account_count=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        len(result.get("accounts", [])),
        len(result.get("raw_accounts", [])),
        int((time.monotonic() - start_time) * 1000),
    )
    return {
        "status": "ok",
        "accounts": result.get("accounts", []),
        "raw_accounts": result.get("raw_accounts", []),
        "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
    }


# ---------------------------------------------------------------------------
# POST /agent/cache/warm — best-effort cache warmup, JSON
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/cache/warm")
async def agent_cache_warm(req: CacheWarmRequest):
    start_time = time.monotonic()
    try:
        ledger_config = _ledger_config(req.ledger)
    except ValueError:
        return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)

    logger.info(
        "agent-cache-warm user_id=%s request_id=%s has_ledger_config=%s",
        req.user_id,
        req.request_id,
        bool(req.ledger),
    )

    result = await _orchestrator.run_cache_warmup(
        repo_url=req.repo.url,
        token=req.repo.token,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        user_id=req.user_id,
        request_id=req.request_id,
        ledger_config=ledger_config,
    )
    status_code = 200
    if result.get("status") == "error":
        code = (result.get("error") or {}).get("code")
        status_code = 409 if code == "CACHE_BUSY" else 400
    logger.info(
        "agent-cache-warm completed user_id=%s request_id=%s status=%s "
        "cache_state=%s preflight_status=%s error_code=%s http_status=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        result.get("status"),
        result.get("cache_state"),
        result.get("preflight_status"),
        (result.get("error") or {}).get("code"),
        status_code,
        int((time.monotonic() - start_time) * 1000),
    )
    return JSONResponse(content=result, status_code=status_code)


# ---------------------------------------------------------------------------
# POST /agent/onboarding/discover — deterministic repo discovery, JSON
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/onboarding/discover")
async def agent_onboarding_discover(req: OnboardingDiscoveryRequest):
    start_time = time.monotonic()
    logger.info(
        "agent-onboarding-discover user_id=%s request_id=%s has_entry_path=%s has_expected_head=%s",
        req.user_id,
        req.request_id,
        bool(req.entry_path),
        bool(req.expected_head_sha),
    )
    result = await _orchestrator.run_onboarding_discovery(
        repo_url=req.repo.url,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        token=req.repo.token,
        user_id=req.user_id,
        request_id=req.request_id,
        entry_path=req.entry_path,
        expected_head_sha=req.expected_head_sha,
    )
    status_code = 200 if result.get("status") != "error" else 400
    result["request_id"] = req.request_id
    result["usage"] = {"duration_ms": int((time.monotonic() - start_time) * 1000)}
    logger.info(
        "agent-onboarding-discover completed user_id=%s request_id=%s status=%s "
        "discovery_status=%s error_code=%s http_status=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        result.get("status"),
        result.get("discovery_status"),
        (result.get("error") or {}).get("code"),
        status_code,
        result["usage"]["duration_ms"],
    )
    return JSONResponse(content=result, status_code=status_code)


def _valid_setup_operation(operation: str) -> bool:
    return operation == "initialize_ledger" or (
        _mode != "cloud" and operation == "install_sidecar"
    )


@_agent_routes.post("/agent/onboarding/setup/preview")
async def agent_onboarding_setup_preview(req: OnboardingSetupRequest):
    start_time = time.monotonic()
    if not _valid_setup_operation(req.operation):
        return _error_envelope("INVALID_REQUEST", "Unsupported setup operation", 400)
    logger.info(
        "agent-onboarding-setup-preview user_id=%s request_id=%s operation=%s",
        req.user_id,
        req.request_id,
        req.operation,
    )
    result = await _orchestrator.run_onboarding_setup_preview(
        repo_url=req.repo.url,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        token=req.repo.token,
        user_id=req.user_id,
        request_id=req.request_id,
        operation=req.operation,  # type: ignore[arg-type]
        entry_path=req.entry_path,
        sidecar_main_path=req.sidecar_main_path,
        sidecar_write_dir=req.sidecar_write_dir,
        ledger_title=req.ledger_title,
        operating_currency=req.operating_currency,
    )
    result["request_id"] = req.request_id
    result["usage"] = {"duration_ms": int((time.monotonic() - start_time) * 1000)}
    status_code = 200 if result.get("status") == "preview" else 400
    logger.info(
        "agent-onboarding-setup-preview completed user_id=%s request_id=%s "
        "operation=%s status=%s error_code=%s http_status=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        req.operation,
        result.get("status"),
        (result.get("error") or {}).get("code"),
        status_code,
        result["usage"]["duration_ms"],
    )
    return JSONResponse(
        content=result,
        status_code=status_code,
    )


@_agent_routes.post("/agent/onboarding/setup/confirm")
async def agent_onboarding_setup_confirm(req: OnboardingSetupRequest):
    start_time = time.monotonic()
    if not _valid_setup_operation(req.operation):
        return _error_envelope("INVALID_REQUEST", "Unsupported setup operation", 400)
    if _mode == "cloud" and not req.approved_digest:
        return _error_envelope("PREVIEW_REQUIRED", "Confirm the current preview", 409)
    if req.expected_head_sha is None:
        return _error_envelope("INVALID_REQUEST", "expected_head_sha is required", 400)
    logger.info(
        "agent-onboarding-setup-confirm user_id=%s request_id=%s operation=%s has_expected_head=%s",
        req.user_id,
        req.request_id,
        req.operation,
        bool(req.expected_head_sha),
    )
    result = await _orchestrator.run_onboarding_setup_confirm(
        repo_url=req.repo.url,
        branch=req.repo.branch,
        github_repository_id=req.repo.github_repository_id,
        token=req.repo.token,
        user_id=req.user_id,
        request_id=req.request_id,
        operation=req.operation,  # type: ignore[arg-type]
        expected_head_sha=req.expected_head_sha,
        approved_digest=req.approved_digest,
        entry_path=req.entry_path,
        sidecar_main_path=req.sidecar_main_path,
        sidecar_write_dir=req.sidecar_write_dir,
        ledger_title=req.ledger_title,
        operating_currency=req.operating_currency,
    )
    result["request_id"] = req.request_id
    result["usage"] = {"duration_ms": int((time.monotonic() - start_time) * 1000)}
    success_statuses = {"success", "stale", "validation_failed"}
    status_code = 200 if result.get("status") in success_statuses else 400
    logger.info(
        "agent-onboarding-setup-confirm completed user_id=%s request_id=%s "
        "operation=%s status=%s error_code=%s http_status=%s duration_ms=%s",
        req.user_id,
        req.request_id,
        req.operation,
        result.get("status"),
        (result.get("error") or {}).get("code"),
        status_code,
        result["usage"]["duration_ms"],
    )
    return JSONResponse(
        content=result,
        status_code=status_code,
    )


# ---------------------------------------------------------------------------
# POST /agent/run — DEPRECATED, forwards to /agent/chat
# ---------------------------------------------------------------------------


class ConversationMeta(BaseModel):
    tag: str | None = None
    account_whitelist: list[str] | None = None


class AgentRunRequest(BaseModel):
    repo_url: str
    token: str
    query: str
    conversation: ConversationMeta = ConversationMeta()
    messages: list[dict[str, Any]] = []
    model: str = os.environ.get("OPENAI_MODEL", "gpt-4o")


@_agent_routes.post("/agent/run")
async def agent_run(req: AgentRunRequest):
    """DEPRECATED — use POST /agent/chat instead. Forwards internally."""
    if _mode == "cloud":
        return _error_envelope("INVALID_REQUEST", "Use a bound ledger request", 422)
    logger.warning(
        "Deprecated /agent/run called; forward to /agent/chat. model=%s",
        req.model,
    )
    chat_req = ChatRequest(
        repo=RepoInfo(url=req.repo_url, token=req.token),
        user_id="deprecated-agent-run",
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        model=req.model,
        query=req.query,
        conversation=ChatConversationMeta(
            tag=req.conversation.tag,
            account_whitelist=req.conversation.account_whitelist,
        ),
        messages=req.messages,
    )
    return await agent_chat(chat_req)


if not _standalone:
    app.include_router(_agent_routes)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


@click.command()
@click.option("--host", default=os.environ.get("AGENT_HOST", "0.0.0.0"))
@click.option("--port", default=int(os.environ.get("AGENT_PORT", "8000")), type=int)
def main(host: str, port: int):
    logger.info(f"Starting agent-core at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
