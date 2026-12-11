"""Narrow service ports consumed by the LangGraph tool layer.

The workflow owns only LLM-facing schemas. Concrete Beancount, filesystem,
network, and approval implementations are composed per request behind these
protocols and injected through ``RunnableConfig``.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .approvals.gateway import ToolExecutionGateway
from .ledger import LedgerService
from .prices import PriceService
from .queries import LedgerQueryService
from .types import (
    AccountSearchResult,
    LedgerConfig,
    PriceResult,
    QueryResult,
    ServiceResult,
)


class QueryToolPort(Protocol):
    """Read-only ledger operations exposed to workflow tools."""

    def find_accounts(
        self,
        workspace: str,
        query: str,
        account_type: str = "",
        status: str = "open",
        limit: int = 20,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> AccountSearchResult: ...

    def get_balance(
        self,
        workspace: str,
        account: str,
        as_of_date: str | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult: ...

    def find_transactions(
        self,
        workspace: str,
        account: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        narration_contains: str | None = None,
        limit: int = 20,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult: ...

    def get_transaction(
        self,
        workspace: str,
        transaction_ref: str,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult: ...

    def query_bql(
        self,
        workspace: str,
        bql: str,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult: ...


class PriceToolPort(Protocol):
    """External price lookup boundary."""

    def fetch_market_price(self, instrument: str) -> PriceResult: ...


class MutationToolPort(Protocol):
    """Approval-gated mutation operations exposed to the model."""

    def prepare_transaction_update(
        self,
        workspace: str,
        transaction_ref: str,
        revision_fingerprint: str,
        new_transaction_text: str,
        commit_message: str,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_transaction_delete(
        self,
        workspace: str,
        transaction_ref: str,
        revision_fingerprint: str,
        commit_message: str,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_price(
        self,
        workspace: str,
        price_date: str,
        base_commodity: str,
        price: str,
        quote_commodity: str,
        source: str,
        effective_at: str,
        commit_message: str,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_open(
        self,
        workspace: str,
        account_name: str,
        currency: str | None,
        open_date: str,
        display_name: str | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_account_close(
        self,
        workspace: str,
        account_name: str,
        close_date: str,
        commit_message: str = "",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_bulk(
        self,
        workspace: str,
        transactions_text: str = "",
        commit_message: str = "",
        transactions_file: str | None = None,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_change_set(
        self,
        workspace: str,
        operations: list[dict[str, Any]],
        commit_message: str,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def calculate_balance_adjustment(
        self,
        workspace: str,
        observed_date: str,
        account: str,
        amount: str,
        currency: str,
        cutoff: str = "end_of_day",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_balance_reconciliation(
        self,
        workspace: str,
        observed_date: str,
        account: str,
        amount: str,
        currency: str,
        adjustment_account: str,
        cutoff: str = "end_of_day",
        commit_message: str = "",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...

    def prepare_balance_update(
        self,
        workspace: str,
        assertion_date: str,
        account: str,
        currency: str,
        adjustment_account: str,
        commit_message: str = "",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult: ...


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

    queries: QueryToolPort
    prices: PriceToolPort
    mutations: MutationToolPort
    attachments: AttachmentToolPort = field(default_factory=NullAttachmentToolAdapter)


WorkflowToolDependenciesFactory = Callable[[], WorkflowToolDependencies]


class ServiceQueryToolAdapter:
    """Adapt focused query services to the workflow query port."""

    def __init__(self, queries: LedgerQueryService | None = None) -> None:
        self._queries = queries or LedgerQueryService()

    def find_accounts(
        self,
        workspace: str,
        query: str,
        account_type: str = "",
        status: str = "open",
        limit: int = 20,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> AccountSearchResult:
        return self._queries.find_accounts(
            workspace, query, account_type, status, limit, whitelist, ledger_config
        )

    def get_balance(
        self,
        workspace: str,
        account: str,
        as_of_date: str | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult:
        return self._queries.get_balance(workspace, account, as_of_date, ledger_config)

    def find_transactions(
        self,
        workspace: str,
        account: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        narration_contains: str | None = None,
        limit: int = 20,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult:
        return self._queries.find_transactions(
            workspace,
            account,
            date_from,
            date_to,
            narration_contains,
            limit,
            ledger_config,
        )

    def get_transaction(
        self,
        workspace: str,
        transaction_ref: str,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult:
        return self._queries.get_transaction(workspace, transaction_ref, ledger_config)

    def query_bql(
        self,
        workspace: str,
        bql: str,
        ledger_config: LedgerConfig | None = None,
    ) -> QueryResult:
        return self._queries.query_bql(workspace, bql, ledger_config)


def create_workflow_tool_dependencies() -> WorkflowToolDependencies:
    """Compose fresh concrete tool services for one agent request."""

    ledger = LedgerService()
    return WorkflowToolDependencies(
        queries=ServiceQueryToolAdapter(),
        prices=PriceService(),
        mutations=ToolExecutionGateway(ledger),
    )
