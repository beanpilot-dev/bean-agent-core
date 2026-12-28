"""Keep authorization separate from policy and model-supplied evidence."""

import pytest
from pydantic_ai import ApprovalRequired

from agent_core.tests.runtime_fixtures import prepare_call
from agent_core.tests.test_approval_artifacts import context
from agent_core.workflow.tools import invoke

DRAFT = """2026-06-01 * "Classify"
  Expenses:Food:Dining  2 CNY
  Expenses:Transport:Gas -2 CNY"""
NORMAL = """2026-06-02 * "Purchase"
  Expenses:Food:Dining  1 CNY
  Assets:Cash -1 CNY"""


@pytest.mark.parametrize("texts", [[DRAFT], [NORMAL, DRAFT]])
async def test_reclassification_is_an_ordinary_reviewed_transaction(ledger_workspace, texts):
    ctx = context(ledger_workspace)
    ctx.deps.query = "Please prepare this reclassification. Private marker."
    with pytest.raises(ApprovalRequired):
        await invoke(ctx, *prepare_call(ledger_workspace, *texts))
    action = ctx.deps.actions["host"]
    assert [item["diff"] for item in action["display"]["items"]] == texts
    assert action["policy"]["requires_approval"] is True
    assert ctx.deps.query not in str(action)
    assert ctx.deps.query not in repr(ctx.deps)


@pytest.mark.parametrize("key", ["adjustment_request", "owner", "force", "approved", "signature"])
@pytest.mark.parametrize("nested", [False, True])
async def test_user_evidence_never_grants_write_access(ledger_workspace, key, nested):
    ctx = context(ledger_workspace)
    name, args = prepare_call(ledger_workspace, NORMAL, DRAFT)
    target = args["operations"][1] if nested else args
    target[key] = "private quote"
    result = await invoke(ctx, name, args)
    assert result["error"] == "INVALID_ARGUMENTS"
    assert not ctx.deps.actions
    assert "private" not in str(result)
