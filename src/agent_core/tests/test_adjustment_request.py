"""An expense reclassification needs a separate check before the approval gateway."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from pydantic_ai import ApprovalRequired, ModelRetry

from agent_core.tests.test_approval_artifacts import context
from agent_core.workflow.proposals import ledger_import_transactions, ledger_prepare_change_set

DRAFT = """2026-06-01 * "Classify"
  Expenses:Food:Dining  2 CNY
  Expenses:Transport:Gas -2 CNY
"""
NORMAL = """2026-06-02 * "Purchase"
  Expenses:Food:Dining  1 CNY
  Assets:Cash -1 CNY
"""


@pytest.mark.parametrize("batch", [False, True])
async def test_reclassification_checks_current_request_before_dry_run(ledger_workspace, batch):
    ctx = context(ledger_workspace)
    ctx.deps.query = "Please prepare this reclassification. Private marker."
    quote = "prepare this reclassification"
    original = ctx.deps.ports
    mutations = Mock()
    ctx.deps.ports = replace(original, mutations=mutations)

    async def prepare(evidence):
        if batch:
            items = [{"type": "commit_transaction", "transaction_text": DRAFT}]
            return await ledger_prepare_change_set(ctx, items, "fixture", evidence)
        return await ledger_import_transactions(ctx, NORMAL + "\n" + DRAFT, "fixture", evidence)

    for step, text in [(1, quote), (1, quote), (2, " "), (3, "previous turn")]:
        ctx.run_step = step
        with pytest.raises(ModelRetry) as error:
            await prepare(text)
        assert "Private marker" not in str(error.value)
        assert not mutations.mock_calls and not ctx.deps.actions
    ctx.deps.ports = original
    ctx.run_step += 1
    with pytest.raises(ApprovalRequired):
        await prepare(quote)
    assert quote not in str(ctx.deps.actions)
    assert ctx.deps.query not in repr(ctx.deps)


@pytest.mark.parametrize("extra", [{"adjustment_request": "marker"}, {"data": {"quote": "marker"}}])
async def test_nested_request_evidence_never_reaches_a_sealed_plan(tmp_path, extra):
    ctx = context(tmp_path)
    mutations = Mock()
    ctx.deps.ports = replace(ctx.deps.ports, mutations=mutations)
    entry = {"type": "commit_transaction", "transaction_text": NORMAL}
    with pytest.raises(ModelRetry, match="flat operations"):
        await ledger_prepare_change_set(ctx, [entry, {**entry, **extra}], "fixture")
    assert not mutations.mock_calls and not ctx.deps.actions


async def test_challenged_member_blocks_entire_independent_group(ledger_workspace, monkeypatch):
    from agent_core.tests.test_batch_integrity import opening, review
    from agent_core.tests.test_runtime_contract import calls

    request = ("ledger_import_transactions", {"transactions_text": DRAFT})
    events, actions = await review(ledger_workspace, monkeypatch, calls(opening("Other"), request))
    assert not actions and events[-1]["type"] == "fatal"
