"""Deterministic ledger services and request orchestration.

Workflow tools prepare approval-gated changes. Host approval replays the
sealed plan through the application service without a second model turn.
"""

from .approvals.contracts import PendingActionService, digest_payload
from .ledger import LedgerService
from .ledger_tools.service import LedgerSession
from .orchestrator import AgentOrchestrator
from .preflight import PreflightService
from .prices import PriceService
from .queries import LedgerQueryService
from .tool_ports import (
    AttachmentToolPort,
    NullAttachmentToolAdapter,
    PriceToolPort,
    WorkflowToolDependencies,
    WorkflowToolDependenciesFactory,
    create_workflow_tool_dependencies,
)
from .transaction_index import (
    IndexedTransaction,
    TransactionIndex,
    mint_transaction_ref,
    parse_transaction_ref,
)
from .types import (
    DEFAULT_LEDGER_CONFIG,
    AccountSearchResult,
    ApplyReceipt,
    ApprovalProof,
    ApprovalRequired,
    CommitResult,
    DependencyUnavailable,
    IntegrityFailed,
    InvariantViolation,
    LedgerConfig,
    PendingAction,
    PreflightResult,
    Preview,
    PriceResult,
    QueryResult,
    ServiceResult,
    ValidationFailed,
)
from .workspace import GitService

__all__ = [
    # Services
    "AgentOrchestrator",
    "GitService",
    "LedgerService",
    "LedgerQueryService",
    "IndexedTransaction",
    "TransactionIndex",
    "mint_transaction_ref",
    "parse_transaction_ref",
    "PendingActionService",
    "PreflightService",
    "PriceService",
    "LedgerSession",
    "AttachmentToolPort",
    "NullAttachmentToolAdapter",
    "PriceToolPort",
    "WorkflowToolDependencies",
    "WorkflowToolDependenciesFactory",
    "create_workflow_tool_dependencies",
    # Types
    "ApprovalProof",
    "AccountSearchResult",
    "ApprovalRequired",
    "ApplyReceipt",
    "CommitResult",
    "DependencyUnavailable",
    "DEFAULT_LEDGER_CONFIG",
    "IntegrityFailed",
    "InvariantViolation",
    "LedgerConfig",
    "PendingAction",
    "PreflightResult",
    "Preview",
    "PriceResult",
    "QueryResult",
    "ServiceResult",
    "ValidationFailed",
    "digest_payload",
]
