"""Transaction account policy on the active, approval-gated mutation path."""

from pathlib import Path

import pytest

from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.mutations.preparation import MutationPreparationService
from agent_core.services.types import InvariantViolation, PendingAction


@pytest.mark.parametrize(
    ("expense", "whitelist", "rejection"),
    [
        ("Expenses:Food:Dining", None, None),
        ("Expenses:Unknown:Thing", None, "ACCOUNT_WHITELIST"),
        ("Expenses:Transport:Gas", ["Expenses:Food", "Assets:Cash"], "CONVERSATION_SCOPE"),
        ("Expenses:Food:Dining", ["Expenses:Food", "Assets:Cash"], None),
    ],
)
def test_prepare_inferred_posting_respects_account_scope_without_writing(
    ledger_workspace: Path,
    expense: str,
    whitelist: list[str] | None,
    rejection: str | None,
) -> None:
    target = ledger_workspace / sidecar_target_file()
    original = target.read_bytes()
    transaction = f'2026-05-12 * "Test"\n  {expense}  50 CNY\n  Assets:Cash\n'

    result = MutationPreparationService().prepare_commit(
        str(ledger_workspace), transaction, "test", whitelist
    )

    assert target.read_bytes() == original
    if rejection:
        assert isinstance(result, InvariantViolation)
        assert result.invariant == rejection
        assert result.provided == [expense]
    else:
        assert isinstance(result, PendingAction)
        assert result.validation["accounts"] == ["Assets:Cash", expense]
        assert result.display["diff"] == transaction
