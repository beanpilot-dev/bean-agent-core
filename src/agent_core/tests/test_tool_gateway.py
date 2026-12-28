"""The registered model adapter delegates to the same snapshot used by MCP."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai import ApprovalRequired

from agent_core.services import LedgerSession
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.ledger_tools.binding import bind_hosted_preview, runtime_binding
from agent_core.services.ledger_tools.catalog import LEDGER_TOOLS
from agent_core.services.mutations.application import PendingActionApplicationService
from agent_core.services.types import ApplyReceipt, IntegrityFailed, LedgerConfig
from agent_core.workflow.tools import MODEL_TOOLS, invoke

from .runtime_fixtures import owner_proof, revision

TXN = '2026-06-15 * "Dinner"\n  Expenses:Food:Dining  100 CNY\n  Assets:Cash  -100 CNY'
TRANSFER = (
    '2026-06-16 * "Savings transfer"\n'
    "  Assets:Bank:Savings   100 CNY\n"
    "  Assets:Cash          -100 CNY"
)


@pytest.fixture
def host(ledger_workspace: Path):
    head = revision(ledger_workspace)
    session = LedgerSession.from_checkout(str(ledger_workspace), LedgerConfig(), None, False)
    assert session.head_sha == head
    ctx = Mock(tool_call_id="call", tool_call_approved=False)
    ctx.deps.ledger = session
    ctx.deps.ledger_config = session.config
    ctx.deps.actions = {}
    ctx.deps.guide_call = None
    return ctx


def inputs(ctx, *directives):
    return {
        "expected_head_sha": ctx.deps.ledger.head_sha,
        "operations": [{"op": "insert", "directive": text} for text in directives],
    }


async def prepare(ctx, *directives):
    with pytest.raises(ApprovalRequired):
        await invoke(ctx, "prepare_change_set", inputs(ctx, *directives))
    action = ctx.deps.actions["call"]
    assert action["action_type"] == "change_set"
    assert "messages" not in action and "sse" not in action
    session = ctx.deps.ledger
    return bind_hosted_preview(
        action, runtime_binding("owner", session.branch, session.head_sha, session.config, "repo")
    )


@pytest.mark.parametrize(
    "mismatch",
    [
        None,
        "missing",
        "approved_by",
        "host",
        "pending_action_id",
        "payload_digest",
        "integrity_digest",
    ],
)
async def test_chat_applies_only_the_reviewed_payload_with_owner_proof(host, mismatch):
    session = host.deps.ledger
    target = Path(session.workspace, sidecar_target_file())
    before = target.read_bytes()
    action = await prepare(host, TXN)
    assert target.read_bytes() == before
    assert action["display"]["items"][0]["diff"] == TXN
    proof = owner_proof(action, "owner")
    if mismatch:
        proof[mismatch] = "wrong"
    publisher = Mock()
    publisher.commit_and_push.return_value = {
        "ok": True,
        "push": "PUSHED: ok",
        "commit_sha": "d" * 40,
    }
    result = PendingActionApplicationService().apply_pending_action(
        session.workspace,
        action,
        "repo",
        publisher,
        approval_proof=None if mismatch == "missing" else proof,
        owner="owner",
    )
    if mismatch:
        assert isinstance(result, IntegrityFailed)
        publisher.commit_and_push.assert_not_called()
        assert target.read_bytes() == before
    else:
        assert isinstance(result, ApplyReceipt)
        publisher.commit_and_push.assert_called_once()
        assert "Dinner" in target.read_text()


async def test_invalid_candidate_has_diagnostics_and_creates_no_approval(host):
    data = inputs(host, '2026-06-15 * "Bad"\n  Expenses:Food:Dining  100 CNY')
    result = await invoke(host, "prepare_change_set", data)
    assert result["status"] == "repairable_error"
    assert result["error"] == "VALIDATION_FAILED"
    assert result["details"]["validation"]["status"] == "failed"
    assert not host.deps.actions


async def test_account_creation_transfer_and_assertion_are_one_complete_review(host):
    action = await prepare(
        host,
        "2026-06-15 open Assets:Bank:Savings CNY",
        TRANSFER,
        "2026-06-17 balance Assets:Bank:Savings 100 CNY",
    )
    assert [i["kind"] for i in action["display"]["items"]] == ["open", "transaction", "balance"]
    assert action["validation"]["operation_count"] == 3
    assert len(host.deps.actions) == 1
    assert action["policy"]["risk"] == "elevated"


async def test_hypothetical_changes_and_reads_return_same_facts_without_approval(host):
    session = host.deps.ledger
    for name, arguments in [
        ("ledger_inventory", {"account": "Assets:Cash"}),
        ("ledger_simulate", inputs(host, TXN)),
        ("ledger_query", {"bql": "SELECT account, sum(position) GROUP BY account"}),
    ]:
        assert await invoke(host, name, arguments) == session.invoke(name, arguments)
    assert not host.deps.actions


async def test_models_cannot_dispatch_approvals_or_legacy_tools(host):
    names = {tool.name for tool in MODEL_TOOLS}
    assert {name for name in names if name.startswith(("ledger_", "prepare_"))} == set(LEDGER_TOOLS)
    for name in [
        "apply_approved_action",
        "confirm_commit",
        "apply_sealed_plan",
        "proposal_apply",
        "publish",
        "commit",
        "ledger_prepare_balance_update",
        "ledger_open_account",
    ]:
        assert name not in names
        with pytest.raises(ValueError, match="Unknown ledger tool"):
            await invoke(host, name, {})
    assert not host.deps.actions
