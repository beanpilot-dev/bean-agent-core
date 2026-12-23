"""Runtime-neutral tool execution gateway.

The gateway keeps approval policy out of the conversational agent, SSE, and SaaS persistence.
Model-visible mutation tools call prepare_* methods and receive one of three
portable outcomes: completed, repairable_error, or approval_required. Trusted
hosts call apply_approved_action after human approval; that method is not part
of the model tool manifest.
"""

from dataclasses import asdict
from typing import Any

from agent_core.services.approvals.contracts import digest_payload
from agent_core.services.ledger import LedgerService
from agent_core.services.mutations.application import PendingActionApplicationService
from agent_core.services.mutations.preparation import MutationPreparationService
from agent_core.services.reconciliation import ReconciliationCalculator
from agent_core.services.types import (
    ApplyReceipt,
    ApprovalProof,
    ApprovalRequired,
    CommitResult,
    DependencyUnavailable,
    IntegrityFailed,
    InvariantViolation,
    LedgerConfig,
    PendingAction,
    QueryResult,
    ServiceResult,
    ToolApprovalRequired,
    ToolCompleted,
    ToolRepairableError,
    ValidationFailed,
)
from agent_core.services.workspace import GitService


class ToolExecutionGateway:
    """Normalize service-layer tool calls for SaaS, MCP, and local hosts."""

    def __init__(self, ledger_service: LedgerService | None = None) -> None:
        self._preparation = ledger_service or MutationPreparationService()
        self._reconciliation = ledger_service or ReconciliationCalculator()
        self._application = ledger_service or PendingActionApplicationService()

    def normalize(self, tool_name: str, result: ServiceResult) -> ServiceResult:
        """Map service-specific results to portable tool outcomes."""
        if isinstance(result, (ApprovalRequired, PendingAction)):
            pending_action = asdict(result)
            return ToolApprovalRequired(
                tool_name=tool_name,
                action_type=result.action_type,
                pending_action=pending_action,
                display=result.display,
                validation=result.validation,
                policy=result.policy,
                message=result.message or "Approval is required before applying.",
            )

        if isinstance(result, (ValidationFailed, InvariantViolation)):
            return ToolRepairableError(
                tool_name=tool_name,
                error_type=result.status,
                message=getattr(result, "error", "") or getattr(result, "invariant", ""),
                remediation=getattr(result, "remediation", ""),
                result=asdict(result),
            )

        if isinstance(result, (CommitResult, ApplyReceipt, QueryResult)):
            return ToolCompleted(
                tool_name=tool_name,
                result=asdict(result),
            )

        return result

    def prepare_transaction_update(
        self,
        workspace: str,
        transaction_ref: str,
        revision_fingerprint: str,
        new_transaction_text: str,
        commit_message: str,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_transaction_update",
            self._preparation.prepare_transaction_update(
                workspace,
                transaction_ref,
                revision_fingerprint,
                new_transaction_text,
                commit_message,
                whitelist,
                ledger_config,
            ),
        )

    def prepare_transaction_delete(
        self,
        workspace: str,
        transaction_ref: str,
        revision_fingerprint: str,
        commit_message: str,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_transaction_delete",
            self._preparation.prepare_transaction_delete(
                workspace,
                transaction_ref,
                revision_fingerprint,
                commit_message,
                ledger_config,
            ),
        )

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
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_price",
            self._preparation.prepare_price(
                workspace,
                price_date,
                base_commodity,
                price,
                quote_commodity,
                source,
                effective_at,
                commit_message,
                ledger_config,
            ),
        )

    def prepare_open(
        self,
        workspace: str,
        account_name: str,
        currency: str | None,
        open_date: str,
        display_name: str | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_open_account",
            self._preparation.prepare_open(
                workspace,
                account_name,
                currency,
                open_date,
                display_name,
                ledger_config,
            ),
        )

    def prepare_account_close(
        self,
        workspace: str,
        account_name: str,
        close_date: str,
        commit_message: str = "",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_account_close",
            self._preparation.prepare_account_close(
                workspace, account_name, close_date, commit_message, ledger_config
            ),
        )

    def prepare_bulk(
        self,
        workspace: str,
        transactions_text: str = "",
        commit_message: str = "",
        transactions_file: str | None = None,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_import_transactions",
            self._preparation.prepare_bulk(
                workspace,
                transactions_text,
                commit_message,
                transactions_file,
                whitelist,
                ledger_config,
            ),
        )

    def prepare_change_set(
        self,
        workspace: str,
        operations: list[dict[str, Any]],
        commit_message: str,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_change_set",
            self._preparation.prepare_change_set(
                workspace,
                operations,
                commit_message,
                whitelist,
                ledger_config,
            ),
        )

    def calculate_balance_adjustment(
        self,
        workspace: str,
        observed_date: str,
        account: str,
        amount: str,
        currency: str,
        cutoff: str = "end_of_day",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_calculate_balance_adjustment",
            self._reconciliation.calculate_balance_adjustment(
                workspace,
                observed_date,
                account,
                amount,
                currency,
                cutoff,
                ledger_config,
            ),
        )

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
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_balance_reconciliation",
            self._preparation.prepare_balance_reconciliation(
                workspace,
                observed_date,
                account,
                amount,
                currency,
                adjustment_account,
                cutoff,
                commit_message,
                ledger_config,
            ),
        )

    def prepare_balance_update(
        self,
        workspace: str,
        assertion_date: str,
        account: str,
        currency: str,
        adjustment_account: str,
        commit_message: str = "",
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        return self.normalize(
            "ledger_prepare_balance_update",
            self._preparation.prepare_balance_update(
                workspace,
                assertion_date,
                account,
                currency,
                adjustment_account,
                commit_message,
                ledger_config,
            ),
        )

    def apply_approved_action(
        self,
        *,
        workspace: str,
        pending_action: dict[str, Any],
        approval_proof: ApprovalProof | dict[str, Any],
        repo_url: str,
        git_service: GitService,
        github_token: str | None = None,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
    ) -> ServiceResult:
        """Apply an immutable pending action after host-controlled approval."""
        proof = (
            approval_proof
            if isinstance(approval_proof, ApprovalProof)
            else ApprovalProof(
                approved_by=str(approval_proof.get("approved_by") or ""),
                approved_at=str(approval_proof.get("approved_at") or ""),
                approval_id=str(approval_proof.get("approval_id") or ""),
                pending_action_id=str(approval_proof.get("pending_action_id") or ""),
                payload_digest=str(approval_proof.get("payload_digest") or ""),
                integrity_digest=str(approval_proof.get("integrity_digest") or ""),
                host=str(approval_proof.get("host") or ""),
            )
        )
        if not proof.approved_by or not proof.approved_at or not proof.approval_id:
            return IntegrityFailed(
                pending_action_id=str(pending_action.get("pending_action_id") or ""),
                error="Approval proof is required before applying a pending action.",
            )
        pending_action_id = str(pending_action.get("pending_action_id") or "")
        pending_action_digest = str(pending_action.get("digest") or "")
        if (
            not proof.pending_action_id
            or not proof.payload_digest
            or proof.pending_action_id != pending_action_id
            or proof.payload_digest != digest_payload(pending_action)
        ):
            return IntegrityFailed(
                pending_action_id=pending_action_id,
                error="Approval proof does not match the pending action payload.",
            )
        if proof.integrity_digest and proof.integrity_digest != pending_action_digest:
            return IntegrityFailed(
                pending_action_id=pending_action_id,
                error="Approval proof does not match the pending action digest.",
            )

        result = self._application.apply_pending_action(
            workspace,
            pending_action,
            repo_url,
            git_service,
            github_token,
            whitelist,
            ledger_config,
            proof,
        )
        if isinstance(result, DependencyUnavailable | IntegrityFailed):
            return result
        return self.normalize("apply_approved_action", result)
