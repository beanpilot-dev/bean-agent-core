"""Compose operation handlers and own the measured chat stream."""

import tempfile
from collections.abc import Callable
from contextlib import aclosing
from typing import AsyncGenerator

from .chat_metrics import measure_chat
from .operations.cache import CacheWarmupOperationHandler
from .operations.chat import ChatOperationHandler
from .operations.ledger_reads import LedgerReadOperationHandler
from .operations.lifecycle import RequestWorkspaceLifecycle
from .operations.onboarding import OnboardingOperationHandler
from .operations.pending_actions import PendingActionOperationHandler
from .types import LedgerConfig
from .workspace import CachedWorkspaceManager, GitService

__all__ = ["AgentOrchestrator"]


class AgentOrchestrator:
    """Bind each request entry point to its shared workspace lifecycle."""

    def __init__(
        self,
        agent,
        cache_manager: CachedWorkspaceManager,
        git_service: GitService,
        *,
        workspace_factory: Callable[[str], str] = lambda prefix: tempfile.mkdtemp(prefix=prefix),
    ) -> None:
        lifecycle = RequestWorkspaceLifecycle(cache_manager, git_service, workspace_factory)
        self._chat = ChatOperationHandler(agent, lifecycle)
        reads = LedgerReadOperationHandler(lifecycle)
        onboarding = OnboardingOperationHandler(lifecycle, git_service)
        self.run_stats = reads.run_stats
        self.run_accounts = reads.run_accounts
        self.run_apply_pending_action = PendingActionOperationHandler(lifecycle, git_service).run
        self.run_cache_warmup = CacheWarmupOperationHandler(lifecycle).run
        self.run_onboarding_discovery = onboarding.run_discovery
        self.run_onboarding_setup_preview = onboarding.run_setup_preview
        self.run_onboarding_setup_confirm = onboarding.run_setup_confirm

    async def run(
        self,
        *,
        workspace_path: str,
        repo_url: str,
        token: str | None,
        agent_run_id: str | None,
        user_id: str,
        request_id: str | None,
        api_key: str,
        model: str,
        query: str,
        conversation_meta: dict | None,
        messages: list[dict],
        ledger_config: LedgerConfig | None = None,
    ) -> AsyncGenerator[dict, None]:
        stream = self._chat.run(
            workspace_path=workspace_path,
            repo_url=repo_url,
            token=token,
            agent_run_id=agent_run_id,
            user_id=user_id,
            request_id=request_id,
            api_key=api_key,
            model=model,
            query=query,
            conversation_meta=conversation_meta,
            messages=messages,
            ledger_config=ledger_config,
        )
        async with aclosing(measure_chat(stream, agent_run_id)) as measured:
            async for chunk in measured:
                yield chunk
