"""Deterministic ledger services and request orchestration.

Workflow tools prepare approval-gated changes. Host approval replays the
sealed plan through the application service without a second model turn.
"""

from .approvals.contracts import PendingActionService, digest_payload
from .approvals.gateway import ToolExecutionGateway
from .ledger import LedgerService
from .orchestrator import AgentOrchestrator
from .preflight import PreflightService
from .prices import PriceService
from .queries import LedgerQueryService
from .tool_ports import (
    AttachmentToolPort,
    MutationToolPort,
    NullAttachmentToolAdapter,
    PriceToolPort,
    QueryToolPort,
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
    ToolApprovalRequired,
    ToolCompleted,
    ToolRepairableError,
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
    "ToolExecutionGateway",
    "AttachmentToolPort",
    "MutationToolPort",
    "NullAttachmentToolAdapter",
    "PriceToolPort",
    "QueryToolPort",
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
    "ToolApprovalRequired",
    "ToolCompleted",
    "ToolRepairableError",
    "ValidationFailed",
    "digest_payload",
]
