"""Read-only stats and account-listing operation handlers."""

import logging
import re
import time

from ..beancount import Beancount
from ..preflight import PreflightService
from ..types import LedgerConfig
from .blocking import run_blocking
from .cache import safe_git_message
from .lifecycle import (
    PreflightMode,
    RequestWorkspaceLifecycle,
    WorkspaceCacheBusyError,
    WorkspaceGitError,
)

logger = logging.getLogger(__name__)


class LedgerReadOperationHandler:
    """Run deterministic ledger reads in isolated request workspaces."""

    def __init__(self, lifecycle: RequestWorkspaceLifecycle) -> None:
        self._lifecycle = lifecycle

    async def run_stats(
        self,
        *,
        repo_url: str,
        token: str | None,
        branch: str | None = None,
        github_repository_id: str | None = None,
        user_id: str,
        request_id: str | None,
        tag: str,
        ledger_config: LedgerConfig | None = None,
    ) -> dict:
        return await run_blocking(
            self._run_stats_sync,
            admitted_at=time.time(),
            repo_url=repo_url,
            token=token,
            branch=branch,
            github_repository_id=github_repository_id,
            user_id=user_id,
            request_id=request_id,
            tag=tag,
            ledger_config=ledger_config,
        )

    def _run_stats_sync(
        self,
        *,
        repo_url: str,
        token: str | None,
        branch: str | None = None,
        github_repository_id: str | None = None,
        user_id: str,
        request_id: str | None,
        tag: str,
        ledger_config: LedgerConfig | None = None,
        admitted_at: float | None = None,
    ) -> dict:
        start_time = time.monotonic()

        try:
            with self._lifecycle.open(
                repo_url=repo_url,
                token=token,
                branch=branch,
                github_repository_id=github_repository_id,
                user_id=user_id,
                read_recent=True,
                reuse_read=True,
                admitted_at=admitted_at,
                prefix="bean_stats_",
                ledger_config=ledger_config,
            ) as prepared:
                tag_clean = tag.lstrip("#")
                if not re.fullmatch(r"[\w./-]{1,100}", tag_clean):
                    return {
                        "status": "error",
                        "error": {"code": "INVALID_TAG", "message": "Invalid conversation tag."},
                    }
                snapshot = Beancount.parsed_ledger(prepared.path, ledger_config)
                if snapshot.account_types.count(snapshot.account_types.expenses) != 1:
                    return {
                        "status": "error",
                        "error": {"code": "INTERNAL_ERROR", "message": "Ambiguous expense root."},
                    }
                bql = (
                    "SELECT account, sum(position) AS total "
                    f'WHERE "{tag_clean}" IN tags '
                    "GROUP BY account ORDER BY total DESC"
                )
                rows, error = snapshot.query(bql)
                if error:
                    return {
                        "status": "error",
                        "error": {"code": "INTERNAL_ERROR", "message": "Statistics unavailable."},
                        "tag": tag,
                        "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
                    }

                # Compare the configured root literally, outside the query language.
                prefix = snapshot.account_types.expenses + ":"
                return {
                    "status": "ok",
                    "tag": tag,
                    "rows": [row for row in rows if row["account"].startswith(prefix)],
                    "usage": {"duration_ms": int((time.monotonic() - start_time) * 1000)},
                }

        except WorkspaceCacheBusyError:
            logger.error(
                "Cache lock timeout in run_stats() user_id=%s request_id=%s",
                user_id,
                request_id,
            )
            return {
                "status": "error",
                "error": {"code": "INTERNAL_ERROR", "message": "Workspace cache is busy"},
            }

        except WorkspaceGitError as error:
            return {
                "status": "error",
                "error": {"code": error.code, "message": safe_git_message(error.code)},
            }

    async def run_accounts(
        self,
        *,
        repo_url: str,
        token: str | None,
        branch: str | None = None,
        github_repository_id: str | None = None,
        user_id: str,
        request_id: str | None,
        ledger_config: LedgerConfig | None = None,
    ) -> dict:
        return await run_blocking(
            self._run_accounts_sync,
            admitted_at=time.time(),
            repo_url=repo_url,
            token=token,
            branch=branch,
            github_repository_id=github_repository_id,
            user_id=user_id,
            request_id=request_id,
            ledger_config=ledger_config,
        )

    def _run_accounts_sync(
        self,
        *,
        repo_url: str,
        token: str | None,
        branch: str | None = None,
        github_repository_id: str | None = None,
        user_id: str,
        request_id: str | None,
        ledger_config: LedgerConfig | None = None,
        admitted_at: float | None = None,
    ) -> dict:
        start_time = time.monotonic()

        try:
            with self._lifecycle.open(
                repo_url=repo_url,
                token=token,
                branch=branch,
                github_repository_id=github_repository_id,
                user_id=user_id,
                read_recent=True,
                reuse_read=True,
                admitted_at=admitted_at,
                prefix="bean_accounts_",
                preflight_mode=PreflightMode.CHECK_SETUP,
                ledger_config=ledger_config,
            ) as prepared:
                if not prepared.setup_ready:
                    return {
                        "status": "error",
                        "error": {
                            "code": "SETUP_REQUIRED",
                            "message": "Sidecar include directive is missing.",
                        },
                    }

                accounts = PreflightService.list_accounts(prepared.path, ledger_config)
                raw = PreflightService.get_raw_open_directives(
                    prepared.path,
                    ledger_config,
                )
                return {
                    "status": "ok",
                    "accounts": accounts,
                    "raw_accounts": raw,
                    "usage": {
                        "duration_ms": int((time.monotonic() - start_time) * 1000),
                    },
                }

        except WorkspaceCacheBusyError:
            logger.error(
                "Cache lock timeout in run_accounts() user_id=%s request_id=%s",
                user_id,
                request_id,
            )
            return {
                "status": "error",
                "error": {"code": "INTERNAL_ERROR", "message": "Workspace cache is busy"},
            }

        except WorkspaceGitError as error:
            return {
                "status": "error",
                "error": {"code": error.code, "message": safe_git_message(error.code)},
            }
