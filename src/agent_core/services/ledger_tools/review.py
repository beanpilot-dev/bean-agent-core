"""Convert only a trusted runtime proposal to a host-owned approval."""

from dataclasses import asdict
from typing import Any

from ..approvals.contracts import PendingActionService
from ..mutations.batches import check_independent_batch
from ..types import LedgerConfig
from .candidate import Proposal
from .catalog import MAX_ACTION_BYTES, require_bound


def chat_preview(proposal: object, head: str, config: LedgerConfig | None) -> dict[str, Any]:
    """Build the same checked approval for conversation tools and the demo seed."""
    if (
        not isinstance(proposal, Proposal)
        or not proposal.plan.output_digest
        or not proposal.diff
        or not proposal.items
        or proposal.validation.get("status") != "validated"
        or proposal.validation.get("operation_count") != len(proposal.plan.operations)
        or len(proposal.items) != len(proposal.plan.operations)
    ):
        raise ValueError("Invalid prepared approval")
    display: dict[str, Any] = {
        "kind": "change_set_preview",
        "summary": f"Review {len(proposal.items)} ledger change"
        + ("s" if len(proposal.items) != 1 else ""),
        "items": proposal.items,
        "diff": proposal.diff,
        "impact": proposal.changes,
        "target_files": proposal.paths,
        "base_head_sha": head,
    }
    action = asdict(
        PendingActionService.create_pending_action(
            action_type="change_set",
            execution_spec={"base_head_sha": head, "mutation_plan": proposal.plan.to_spec()},
            display=display,
            validation=proposal.validation,
        )
    )
    if check_independent_batch([action], config):
        raise ValueError("Invalid prepared approval")
    require_bound(action, MAX_ACTION_BYTES)
    return action
