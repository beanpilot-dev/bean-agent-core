"""Narrow service ports consumed by the conversation tools.

Each turn gets one ledger session bound to the host checkout. External prices
and request attachments have no ledger write or publication capability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:
    from .ledger_tools.service import LedgerSession
from .prices import PriceService
from .types import LedgerConfig, PriceResult


class SessionFactory(Protocol):
    def __call__(
        self,
        workspace: str,
        config: LedgerConfig | None,
        scope: list[str] | None,
        guide_access: bool,
    ) -> LedgerSession: ...


class PriceToolPort(Protocol):
    """External price lookup boundary."""

    def fetch_market_price(self, instrument: str) -> PriceResult: ...


class AttachmentToolPort(Protocol):
    """Bounded read-only inspection of current-turn text attachments."""

    def read_lines(
        self,
        attachment_id: str,
        offset_line: int = 1,
        limit_lines: int = 100,
    ) -> dict[str, Any]: ...

    def search(
        self,
        attachment_id: str,
        query: str,
        max_matches: int = 20,
    ) -> dict[str, Any]: ...


class NullAttachmentToolAdapter:
    """Safe default attachment adapter when a turn has no materialized attachments."""

    @staticmethod
    def _not_found(attachment_id: str) -> dict[str, Any]:
        return {
            "status": "ERROR",
            "error_code": "ATTACHMENT_NOT_FOUND",
            "error": "Attachment was not found for this turn",
            "attachment_id": attachment_id if isinstance(attachment_id, str) else "",
        }

    def read_lines(
        self,
        attachment_id: str,
        offset_line: int = 1,
        limit_lines: int = 100,
    ) -> dict[str, Any]:
        return self._not_found(attachment_id)

    def search(
        self,
        attachment_id: str,
        query: str,
        max_matches: int = 20,
    ) -> dict[str, Any]:
        return self._not_found(attachment_id)


@dataclass(frozen=True)
class WorkflowToolDependencies:
    """Request-scoped workflow dependency bundle."""

    open_ledger: SessionFactory
    prices: PriceToolPort
    attachments: AttachmentToolPort = field(default_factory=NullAttachmentToolAdapter)


WorkflowToolDependenciesFactory = Callable[[], WorkflowToolDependencies]


def create_workflow_tool_dependencies() -> WorkflowToolDependencies:
    """Compose fresh concrete tool services for one agent request."""

    from .ledger_tools.service import LedgerSession

    return WorkflowToolDependencies(
        open_ledger=LedgerSession.from_checkout,
        prices=PriceService(),
    )
