"""Compatibility facade over focused ledger preparation, apply, and read services."""

from .beancount import Beancount, LedgerServiceError
from .mutations.application import (
    PendingActionApplicationService,
    git_dependency_error,
)
from .mutations.handlers import extract_posting_accounts, validate_posting_accounts
from .mutations.preparation import MutationPreparationService
from .reconciliation import ReconciliationCalculator
from .types import ApprovalProof, LedgerConfig
from .workspace import GitService

_git_dependency_error = git_dependency_error

__all__ = ["Beancount", "LedgerService", "LedgerServiceError", "_git_dependency_error"]


class LedgerService(MutationPreparationService):
    """Compatibility API for callers that also apply or reconcile prepared changes."""

    def __init__(self) -> None:
        super().__init__()
        self._application = PendingActionApplicationService()
        self._reconciliation = ReconciliationCalculator()

    def apply_pending_action(
        self,
        workspace: str,
        action: dict[str, object],
        repo_url: str,
        git_service: GitService,
        github_token: str | None = None,
        whitelist: list[str] | None = None,
        ledger_config: LedgerConfig | None = None,
        approval_proof: ApprovalProof | dict[str, object] | None = None,
    ):
        return self._application.apply_pending_action(
            workspace,
            action,
            repo_url,
            git_service,
            github_token,
            whitelist,
            ledger_config,
            approval_proof,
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
    ):
        return self._reconciliation.calculate_balance_adjustment(
            workspace,
            observed_date,
            account,
            amount,
            currency,
            cutoff,
            ledger_config,
        )

    _extract_accounts = staticmethod(extract_posting_accounts)
    validate_accounts = staticmethod(validate_posting_accounts)
