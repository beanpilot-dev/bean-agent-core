"""Shared-file approval regressions, including actual Git publication."""

import subprocess
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from datetime import date
from pathlib import Path

import httpx
import pytest

from agent_core.main import app
from agent_core.services.approvals.contracts import PendingActionService
from agent_core.services.ledger import LedgerService
from agent_core.services.ledger_tools.binding import bind_hosted_preview, hosted_chat_binding
from agent_core.services.mutations.application import PendingActionApplicationService
from agent_core.services.mutations.batches import (
    IncompatibleChangeSetError,
    check_independent_batch,
    coordinate_prepared_actions,
)
from agent_core.services.mutations.coordinator import MutationCoordinator
from agent_core.services.mutations.planners import MutationPlanner
from agent_core.services.operations.lifecycle import PreparedWorkspace
from agent_core.services.operations.pending_actions import PendingActionOperationHandler
from agent_core.services.transaction_index import TransactionIndex
from agent_core.services.types import (
    ApplyReceipt,
    IntegrityFailed,
    InvariantViolation,
    LedgerConfig,
    PendingAction,
    PreflightResult,
)
from agent_core.services.workspace import LocalGitService

from .conftest import MANAGED_LEDGER
from .runtime_fixtures import owner_proof, revision


def opens(workspace: str) -> list[dict]:
    service = LedgerService()
    return [
        asdict(service.prepare_open(workspace, name, "CNY", "2020-01-01"))
        for name in ["Assets:Test:One", "Assets:Test:Two"]
    ]


def reconciliation(workspace: str, account: str, amount: str) -> dict:
    action = LedgerService().prepare_balance_reconciliation(
        workspace, "2026-05-31", account, amount, "CNY", "Equity:Opening-Balances"
    )
    assert isinstance(action, PendingAction)
    return asdict(action)


def test_four_reconciliations_on_one_sidecar_publish_once(
    bare_ledger_repo: Path, tmp_path: Path
) -> None:
    workspace = tmp_path / "reconciliation-workspace"
    git = LocalGitService(str(bare_ledger_repo))
    git.clone(str(workspace), "ignored")
    path = str(workspace)
    ledger = LedgerService()
    targets = {
        "Assets:Cash": "9900",
        "Assets:Bank:Checking": "5100",
        "Expenses:Food:Dining": "90",
        "Expenses:Transport:Gas": "25",
    }
    actions = [reconciliation(path, account, amount) for account, amount in targets.items()]
    assert check_independent_batch(actions) == "BATCH_REPREPARE_REQUIRED"
    [composite] = coordinate_prepared_actions(path, actions)
    assert PendingActionService.verify_pending_action(composite) is None
    assert composite["policy"]["risk"] == "elevated"
    assert composite["policy"]["reasons"] == ["balance_reconciliation"]
    assert composite["validation"]["balance_reconciliation_count"] == 4
    assert len(composite["execution_spec"]["mutation_plan"]["operations"]) == 4
    items = composite["display"]["items"]
    assert [item["account"] for item in items] == list(targets)
    for index, (item, action) in enumerate(zip(items, actions, strict=True)):
        assert item == {
            **action["display"],
            "type": "balance_reconciliation",
            "operation_index": index,
        }

    sidecar = f"data/agent_inc/{date.today():%Y-%m}.beancount"
    original = (workspace / sidecar).read_bytes()
    assert b" balance " not in original
    result = ledger.apply_pending_action(path, composite, "ignored", git)
    assert isinstance(result, ApplyReceipt)
    remote_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=bare_ledger_repo, text=True
    ).strip()
    assert remote_head == result.receipt["commit_sha"]
    content = subprocess.check_output(
        ["git", "show", f"HEAD:{sidecar}"], cwd=bare_ledger_repo, text=True
    )
    assert content.count("Balance reconciliation adjustment") == 4
    assert content.count(" balance ") == 4
    for account, amount in targets.items():
        assert any(
            line.split() == ["2026-06-01", "balance", account, amount, "CNY"]
            for line in content.splitlines()
        )
    repeated = ledger.apply_pending_action(path, composite, "ignored", git)
    assert isinstance(repeated, InvariantViolation)
    assert repeated.invariant == "MUTATION_PRECONDITION_FAILED"
    assert subprocess.check_output(
        ["git", "rev-list", "--count", "HEAD"], cwd=bare_ledger_repo, text=True
    ).strip() == "2"


def test_duplicate_zero_adjustment_checkpoint_rejected(ledger_workspace: Path) -> None:
    path = str(ledger_workspace)
    action = reconciliation(path, "Assets:Bank:Checking", "5000")
    with pytest.raises(IncompatibleChangeSetError, match="Duplicate balance checkpoint"):
        coordinate_prepared_actions(path, [action, action])


@pytest.mark.parametrize("posting_account", ["Assets:Cash", "Assets:Bank:Checking"])
def test_combined_transaction_and_reconciliation_validate_together(
    ledger_workspace: Path, posting_account: str
) -> None:
    path = str(ledger_workspace)
    service = LedgerService()
    transaction = service.prepare_commit(
        path,
        f'2026-05-31 * "Purchase"\n  Expenses:Food:Dining  10 CNY\n  {posting_account}  -10 CNY',
        "Record purchase",
    )
    assert isinstance(transaction, PendingAction)
    approve = [asdict(transaction), reconciliation(path, "Assets:Bank:Checking", "5100")]
    if posting_account == "Assets:Cash":
        [composite] = coordinate_prepared_actions(path, approve)
        assert [item["type"] for item in composite["display"]["items"]] == [
            "commit_transaction", "balance_reconciliation"
        ]
    else:
        month_file = ledger_workspace / f"data/agent_inc/{date.today():%Y-%m}.beancount"
        original = month_file.read_bytes()
        with pytest.raises(IncompatibleChangeSetError, match="failed validation"):
            coordinate_prepared_actions(path, approve)
        assert month_file.read_bytes() == original


def test_shared_opens_publish_together_once(bare_ledger_repo: Path, tmp_path: Path) -> None:
    workspace = tmp_path / "batch-workspace"
    git = LocalGitService(str(bare_ledger_repo))
    git.clone(str(workspace), "ignored")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    actions = opens(str(workspace))
    assert check_independent_batch(actions) == "BATCH_REPREPARE_REQUIRED"
    coordinated = coordinate_prepared_actions(str(workspace), actions)
    assert len(coordinated) == 1
    composite = coordinated[0]
    assert PendingActionService.verify_pending_action(composite) is None
    assert len(composite["display"]["items"]) == 2
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
        == head
    )
    result = LedgerService().apply_pending_action(str(workspace), composite, "ignored", git)
    assert isinstance(result, ApplyReceipt)
    count = subprocess.check_output(
        ["git", "rev-list", "--count", f"{head}..HEAD"], cwd=workspace, text=True
    ).strip()
    assert count == "1"
    remote_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=bare_ledger_repo, text=True
    ).strip()
    assert remote_head == result.receipt["commit_sha"]
    content = subprocess.check_output(
        ["git", "show", "HEAD:data/agent_inc/main.beancount"], cwd=bare_ledger_repo, text=True
    )
    assert all(f"open {name}" in content for name in ["Assets:Test:One", "Assets:Test:Two"])
    repeated = LedgerService().apply_pending_action(str(workspace), composite, "ignored", git)
    assert isinstance(repeated, InvariantViolation)
    assert repeated.invariant == "MUTATION_PRECONDITION_FAILED"
    assert (
        subprocess.check_output(
            ["git", "rev-list", "--count", f"{head}..HEAD"], cwd=workspace, text=True
        ).strip()
        == "1"
    )


def test_composite_rejects_external_revision_before_publication(ledger_workspace: Path) -> None:
    action = coordinate_prepared_actions(str(ledger_workspace), opens(str(ledger_workspace)))[0]
    sidecar = ledger_workspace / "data/agent_inc/main.beancount"
    sidecar.write_text(sidecar.read_text() + "\n; external revision\n")

    class Publisher:
        def commit_and_push(self, *args):
            pytest.fail("stale plan published")

    result = LedgerService().apply_pending_action(
        str(ledger_workspace), action, "fixture", Publisher()
    )
    assert isinstance(result, InvariantViolation)
    assert result.invariant == "MUTATION_PRECONDITION_FAILED"


def test_combined_invalid_group_never_mutates_workspace(ledger_workspace: Path) -> None:
    path = str(ledger_workspace)
    action = opens(path)[0]
    sidecar = ledger_workspace / "data/agent_inc/main.beancount"
    original = sidecar.read_bytes()
    with pytest.raises(ValueError, match="failed validation"):
        coordinate_prepared_actions(path, [action, action])
    assert sidecar.read_bytes() == original


def test_tampered_or_stale_group_cannot_be_resealed(ledger_workspace: Path) -> None:
    path = str(ledger_workspace)
    actions = opens(path)
    actions[0]["execution_spec"]["mutation_plan"]["commit_message"] = "tampered"
    assert check_independent_batch(actions) == "INTEGRITY_FAILED"
    with pytest.raises(ValueError):
        coordinate_prepared_actions(path, actions)
    actions = opens(path)
    sidecar = ledger_workspace / "data/agent_inc/main.beancount"
    sidecar.write_text(sidecar.read_text() + "\n; changed\n")
    with pytest.raises(ValueError, match="stale"):
        coordinate_prepared_actions(path, actions)


def test_account_closes_preserve_elevated_review(ledger_workspace: Path) -> None:
    sidecar = ledger_workspace / "data/agent_inc/main.beancount"
    sidecar.write_text(
        sidecar.read_text()
        + "\n2020-01-01 open Assets:Test:One CNY\n2020-01-01 open Assets:Test:Two CNY\n"
    )
    path = str(ledger_workspace)
    service = LedgerService()
    actions = [
        asdict(service.prepare_account_close(path, name, "2026-06-01"))
        for name in ["Assets:Test:One", "Assets:Test:Two"]
    ]
    actions.append(reconciliation(path, "Assets:Bank:Checking", "5100"))
    composite = coordinate_prepared_actions(path, actions)[0]
    assert composite["policy"]["requires_elevated_review"] is True
    assert composite["policy"]["risk"] == "high"
    assert "account_closure" in composite["policy"]["reasons"]
    assert "balance_reconciliation" in composite["policy"]["reasons"]
    result = service.apply_pending_action(path, composite, "fixture", object())
    assert isinstance(result, IntegrityFailed)


@pytest.mark.asyncio
async def test_batch_guard_checks_without_publishing(ledger_workspace: Path) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        actions = opens(str(ledger_workspace))
        response = await client.post(
            "/agent/actions/check-batch",
            json={"ledger": MANAGED_LEDGER, "pending_actions": actions}
        )
        assert response.status_code == 200
        assert response.json()["error"]["code"] == "BATCH_REPREPARE_REQUIRED"
        assert response.json()["publication_outcome"] == "not_published"
        composite = coordinate_prepared_actions(str(ledger_workspace), actions)
        response = await client.post(
            "/agent/actions/check-batch",
            json={"ledger": MANAGED_LEDGER, "pending_actions": composite}
        )
        assert response.json()["status"] == "ok"


def _disjoint_edits(workspace: str, config: LedgerConfig, **revision_fields) -> list[dict]:
    """Recreate legacy file-scoped plans using two real, distinct sidecar sources."""
    coordinator = MutationCoordinator()
    actions = []
    for txn in TransactionIndex.build(workspace, config).transactions:
        updated = txn.directive.replace(' * "', ' * "Reviewed ', 1)
        plan = MutationPlanner.transaction_update(
            txn.relative_path, txn.directive, updated, "Review narration"
        )
        checked = coordinator.validate(workspace, plan, config)
        assert not checked.failure
        sealed = coordinator.seal(workspace, plan, config)
        actions.append(asdict(PendingActionService.create_pending_action(
            action_type="update_transaction",
            execution_spec={"mutation_plan": sealed.to_spec(), **revision_fields},
            display={"old_directive": txn.directive, "new_directive": updated},
            validation=asdict(checked.validation),
        )))
    first, second = [a["execution_spec"]["mutation_plan"] for a in actions]
    assert not first["semantic_facts"] and not second["semantic_facts"]
    assert {p["path"] for p in first["preconditions"]}.isdisjoint(
        p["path"] for p in second["preconditions"]
    )
    return actions


async def test_batch_guard_rejects_checkout_dependencies_before_publish(bare_ledger_repo, tmp_path):
    workspace = tmp_path / "bound"
    LocalGitService(str(bare_ledger_repo)).clone(str(workspace), "local")
    path = str(workspace)
    config = LedgerConfig(**MANAGED_LEDGER)
    binding = hosted_chat_binding(path, "owner", "local", config)
    assert binding
    head = binding["base_head_sha"]
    legacy = _disjoint_edits(path, config)
    bound = [bind_hosted_preview(action, binding) for action in legacy]
    base_only = _disjoint_edits(path, config, base_head_sha=head)
    hosted = [bind_hosted_preview(action, binding) for action in base_only]
    [combined] = coordinate_prepared_actions(path, opens(path), config)
    single = bind_hosted_preview(combined, binding)
    assert len(single["execution_spec"]["mutation_plan"]["operations"]) == 2
    assert all(not PendingActionService.verify_pending_action(a) for a in [*bound, *hosted])
    original = deepcopy(hosted)
    assert check_independent_batch(hosted, config) == "BATCH_REPREPARE_REQUIRED"
    assert hosted == original

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        async def check(actions):
            response = await client.post("/agent/actions/check-batch", json={
                "ledger": MANAGED_LEDGER, "pending_actions": actions,
            })
            assert response.status_code == 200
            result = response.json()
            assert result["publication_outcome"] == "not_published"
            return result.get("error", {}).get("code")

        assert await check(legacy) is None
        assert await check([single]) is None
        for group in (hosted, bound, base_only, [bound[0], legacy[1]], [legacy[0], bound[1]]):
            assert await check(group) == "BATCH_REPREPARE_REQUIRED"
        assert await check([bound[0], {**bound[1], "signature": "bad"}]) == "INTEGRITY_FAILED"
    assert revision(workspace) == head
    assert subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=bare_ledger_repo, text=True
    ).strip() == head


@pytest.mark.parametrize("bound", [False, True])
def test_only_unbound_disjoint_plans_survive_a_sibling_commit(
    bare_ledger_repo, tmp_path, bound
):
    workspace = tmp_path / "edits"
    git = LocalGitService(str(bare_ledger_repo))
    git.clone(str(workspace), "local")
    path = str(workspace)
    config = LedgerConfig(**MANAGED_LEDGER)
    actions = _disjoint_edits(path, config)
    if bound:
        binding = hosted_chat_binding(path, "owner", "local", config)
        assert binding
        actions = [bind_hosted_preview(action, binding) for action in actions]

    # Bypass the batch guard in this disposable repo to exercise the exact
    # apply-time failure which the preflight above must prevent.
    def apply(action):
        return PendingActionApplicationService().apply_pending_action(
            path, action, "local", git, ledger_config=config,
            approval_proof=owner_proof(action, "owner"), owner="owner",
        )

    first = apply(actions[0])
    assert isinstance(first, ApplyReceipt)
    second = apply(actions[1])
    if bound:
        assert isinstance(second, InvariantViolation)
        assert second.invariant == "MUTATION_PRECONDITION_FAILED"
        assert revision(workspace) == first.receipt["commit_sha"]
    else:
        assert isinstance(second, ApplyReceipt)
        assert revision(workspace) == second.receipt["commit_sha"] != first.receipt["commit_sha"]


@pytest.mark.asyncio
async def test_operation_distinguishes_no_publication_from_publisher_exception(ledger_workspace):
    path = str(ledger_workspace)

    class Lifecycle:
        @contextmanager
        def open(self, **kwargs):
            yield PreparedWorkspace(path, preflight=PreflightResult())

    class Publisher:
        def commit_and_push(self, *args):
            raise ValueError("ambiguous publication adapter failure")

    operation = PendingActionOperationHandler(Lifecycle(), Publisher())
    action = coordinate_prepared_actions(path, opens(path))[0]
    unknown = await operation.run(
        repo_url="fixture",
        token=None,
        user_id="fixture",
        request_id="fixture",
        pending_action=action,
    )
    assert unknown["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
    assert "publication_outcome" not in unknown
    sidecar = ledger_workspace / "data/agent_inc/main.beancount"
    sidecar.write_text(sidecar.read_text() + "\n; external revision\n")
    rejected = await operation.run(
        repo_url="fixture",
        token=None,
        user_id="fixture",
        request_id="fixture",
        pending_action=action,
    )
    assert rejected["error"]["code"] == "MUTATION_PRECONDITION_FAILED"
    assert rejected["publication_outcome"] == "not_published"
