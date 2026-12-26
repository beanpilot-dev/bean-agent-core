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
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

import click
import uvicorn
from anyio import CancelScope
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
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
    configure_provider_logging,
    generate_conversation_title,
    validate_model_name,
)
from agent_core.services.demo_git import DemoGitService, prepare_example
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.operations.lifecycle import RequestWorkspaceLifecycle
from agent_core.services.orchestrator import AgentOrchestrator
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
    StandaloneExecuteRequest,
)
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
    async def start_demo(workspace_id: str, request: Request) -> dict[str, object] | JSONResponse:
        try:
            return await run_blocking(prepare_example, demo_git, workspace_id)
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


_runtime = PrivateLedgerRuntime(
    RequestWorkspaceLifecycle(
        _cache_manager,
        _git_service,
        workspace_factory=_ledger_workspace,
    )
)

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


def sanitize_payload(body: dict | None) -> dict | None:
    """Return a copy of the request body with sensitive fields masked.

    Masks api_key (sk-***...***) and repo.token (ghs_***...***) fields.
    Does not mutate the original dict.
    """
    if body is None:
        return None
    sanitized = json.loads(json.dumps(body))  # deep copy via JSON round-trip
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
    code: str, message: str, status_code: int, details: dict | None = None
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
    entry_path: str
    sidecar_main_path: str | None = None
    sidecar_write_dir: str


class ChatRequest(BaseModel):
    repo: RepoInfo
    user_id: str
    request_id: str | None = None
    agent_run_id: str | None = None
    api_key: str
    model: str = os.environ.get("OPENAI_MODEL", "gpt-4o")
    query: str
    conversation: ChatConversationMeta = ChatConversationMeta()
    messages: list[dict] = []
    ledger: LedgerPayload | None = None
    uploaded_files: list[dict[str, str]] = Field(default_factory=list)


class StatsRequest(BaseModel):
    repo: RepoInfo
    user_id: str
    request_id: str | None = None
    conversation: StatsConversationMeta
    ledger: LedgerPayload | None = None


class AccountsRequest(BaseModel):
    repo: RepoInfo
    user_id: str
    request_id: str | None = None
    ledger: LedgerPayload | None = None


class CacheWarmRequest(BaseModel):
    repo: RepoInfo
    user_id: str
    request_id: str | None = None
    ledger: LedgerPayload | None = None


class ApplyPendingActionRequest(BaseModel):
    repo: RepoInfo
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


class CheckPendingActionBatchRequest(BaseModel):
    pending_actions: list[dict[str, Any]]
    ledger: LedgerPayload | None = None


class OnboardingDiscoveryRequest(BaseModel):
    repo: RepoInfo
    user_id: str
    request_id: str | None = None
    entry_path: str | None = None
    expected_head_sha: str | None = None


class OnboardingSetupRequest(BaseModel):
    repo: RepoInfo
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
    if payload is None:
        return None
    return LedgerConfig(
        entry_path=payload.entry_path,
        sidecar_main_path=payload.sidecar_main_path,
        sidecar_write_dir=payload.sidecar_write_dir,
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
    if request.url.path == "/ledger/v1/execute":
        # FastAPI's default validation response includes rejected input values.
        return _error_envelope("INVALID_REQUEST", "Invalid private ledger request", 422)
    return await request_validation_exception_handler(request, exc)


@app.post("/ledger/v1/execute")
async def ledger_runtime_execute(
    req: StandaloneExecuteRequest | RuntimeExecuteRequest, request: Request,
):
    """Execute one authenticated, deterministic private ledger command.

    This endpoint is intentionally not an MCP endpoint.  The control plane
    authenticates with a dedicated service secret. A standalone process only
    accepts the deployment binding contract.
    """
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
    if _standalone != isinstance(req, StandaloneExecuteRequest):
        return _error_envelope("INVALID_REQUEST", "Request does not match deployment mode", 400)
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


# ---------------------------------------------------------------------------
# POST /agent/chat — full agent loop, SSE streaming
# ---------------------------------------------------------------------------


@_agent_routes.post("/agent/chat")
async def agent_chat(req: ChatRequest):
    start_time = time.monotonic()
    workspace_path = f"/tmp/bean_workspace_{uuid.uuid4().hex[:12]}"
    try:
        uploaded_files: list[UploadedFile] = decode_uploaded_files(req.uploaded_files)
    except ValueError:
        return _error_envelope("INVALID_ATTACHMENT", "Uploaded file could not be processed", 400)
    try:
        ledger_config = _ledger_config(req.ledger)
    except ValueError:
        return _error_envelope("INVALID_LEDGER_CONFIG", "Invalid ledger config", 400)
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
        req.model,
    )

    async def event_stream():
        repo_tok = agent_repo_url.set(req.repo.url)
        model_tok = agent_model.set(req.model)
        api_tok = agent_api_key.set(req.api_key)
        uid_tok = agent_user_id.set(req.user_id)
        rid_tok = agent_request_id.set(req.request_id)
        chunk_count = 0
        terminal_code = "OK"
        terminal_status = "incomplete"
        history_snapshot_seen = False
        attachment_store: AttachmentStore | None = None

        try:
            attachment_store = AttachmentStore(uploaded_files)
            stream = _orchestrator.run(
                workspace_path=workspace_path,
                repo_url=req.repo.url,
                token=req.repo.token,
                agent_run_id=req.agent_run_id,
                user_id=req.user_id,
                request_id=req.request_id,
                api_key=req.api_key,
                model=req.model,
                query=req.query,
                conversation_meta={
                    "id": req.conversation.id,
                    "workflow_id": req.conversation.workflow_id,
                    "name": "agent-chat",
                    "tag": req.conversation.tag,
                    "account_whitelist": req.conversation.account_whitelist,
                    "attachment_blocks": attachment_store.manifest_blocks(),
                    "attachment_store": attachment_store,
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
        headers={"Cache-Control": "no-cache"},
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
                **json.loads(apply_integrity_error.body),
                "publication_outcome": "not_published",
            },
            status_code=apply_integrity_error.status_code,
        )
    result = await _orchestrator.run_apply_pending_action(
        repo_url=req.repo.url,
        token=req.repo.token,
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
    return operation in {"initialize_ledger", "install_sidecar"}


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
        token=req.repo.token,
        user_id=req.user_id,
        request_id=req.request_id,
        operation=req.operation,  # type: ignore[arg-type]
        expected_head_sha=req.expected_head_sha,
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
    messages: list[dict] = []
    model: str = os.environ.get("OPENAI_MODEL", "gpt-4o")


@_agent_routes.post("/agent/run")
async def agent_run(req: AgentRunRequest):
    """DEPRECATED — use POST /agent/chat instead. Forwards internally."""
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
