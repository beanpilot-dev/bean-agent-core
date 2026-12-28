"""Explicit lot costs through native directives, reads, and approved apply."""

import copy
import subprocess
import tempfile
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_core.services.approvals.contracts import digest_payload
from agent_core.services.beancount import Beancount
from agent_core.services.mutations.applier import MutationApplier
from agent_core.services.operations.lifecycle import RequestWorkspaceLifecycle
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
)
from agent_core.services.transaction_index import TransactionIndex, _posting_cost_basis
from agent_core.services.types import LedgerConfig
from agent_core.services.workspace import CachedWorkspaceManager, LocalGitService


def _git(workspace: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=workspace, check=True, capture_output=True, text=True
    ).stdout.strip()


PURCHASE = (
    '2026-10-06 * "Synthetic employer" "Share purchase"\n'
    "  Assets:Test:Shares  1.20820 TESTSHARE {188.79365 EUR}\n"
    "  Assets:Test:Shares  0.59764 TESTSHARE {188.79365 EUR}\n"
    "  Income:Test:Benefit  -340.93 EUR"
)


def _session(workspace: Path):
    from agent_core.services.ledger_tools.service import LedgerSession

    return LedgerSession.from_checkout(str(workspace), LedgerConfig(), None, False)


@pytest.fixture
def cost_workspace(ledger_workspace: Path) -> Path:
    main = ledger_workspace / "data" / "main.beancount"
    main.write_text(
        main.read_text()
        + (
            "\n2020-01-01 open Assets:Test:Shares TESTSHARE\n"
            "2020-01-01 open Income:Test:Benefit EUR\n"
        )
    )
    _git(ledger_workspace, "init", "-b", "main")
    _git(ledger_workspace, "config", "user.email", "test@example.com")
    _git(ledger_workspace, "config", "user.name", "Test")
    _git(ledger_workspace, "add", "data")
    _git(ledger_workspace, "commit", "-m", "seed")
    return ledger_workspace


def _propose(workspace, edits):
    session = _session(workspace)
    return session.invoke(
        "prepare_change_set",
        {
            "expected_head_sha": session.head_sha,
            "operations": edits,
        },
    )


@pytest.mark.parametrize("cost", ["188.79365", "188.79365000", "188.79365000000000000001"])
def test_decimal_precision_and_date_round_trip(cost_workspace, cost):
    item = PURCHASE.replace("188.79365 EUR", f"{cost} EUR, 2026-10-01")
    proposal = _propose(cost_workspace, [{"op": "insert", "directive": item}])
    assert item == proposal.items[0]["diff"]
    assert proposal.plan.operations[0].text == item
    assert f"1.20820 TESTSHARE {{{cost} EUR, 2026-10-01}}" in proposal.diff


@pytest.mark.parametrize(
    "failure", ["missing_cost", "unbalanced", "unmatched_lot", "ambiguous_lot", "bad_date"]
)
def test_costs_do_not_bypass_booking_or_balance_validation(cost_workspace, failure):
    transaction = PURCHASE
    if failure == "missing_cost":
        transaction = transaction.replace(" {188.79365 EUR}", "")
    elif failure == "bad_date":
        transaction = transaction.replace("188.79365 EUR", "188.79365 EUR, 2026-02-31")
    elif failure == "unbalanced":
        transaction = transaction.replace("-340.93", "-300.00")
    else:
        sidecar = cost_workspace / "data" / "agent_inc" / "main.beancount"
        seed = PURCHASE
        if failure == "ambiguous_lot":
            seed += "\n\n" + seed.replace("2026-10-06", "2026-10-05")
        sidecar.write_text(sidecar.read_text() + "\n" + seed + "\n")
        Beancount.invalidate_workspace(str(cost_workspace))
        cost = "190.00000" if failure == "unmatched_lot" else "188.79365"
        transaction = (
            '2026-10-07 * "reduction"\n'
            f"  Assets:Test:Shares  -1.00000 TESTSHARE {{{cost} EUR}}\n"
            f"  Income:Test:Benefit  {cost} EUR"
        )
    before = {p: p.read_bytes() for p in cost_workspace.rglob("*.beancount")}
    with pytest.raises(RuntimeProtocolError) as err:
        _propose(cost_workspace, [{"op": "insert", "directive": transaction}])
    assert err.value.code in {"INVALID_DIRECTIVE", "VALIDATION_FAILED"}
    assert {p: p.read_bytes() for p in cost_workspace.rglob("*.beancount")} == before


def _target(workspace):
    session = _session(workspace)
    (row,) = session.invoke("ledger_directives", {"text": "Share purchase"})["rows"]
    return session.invoke("ledger_get_directive", {"ref": row["ref"]})["entry"]


def test_explicit_date_reduction_and_cost_update_remain_revision_bound(cost_workspace):
    purchase = _propose(cost_workspace, [{"op": "insert", "directive": PURCHASE}])
    MutationApplier().apply(str(cost_workspace), purchase.plan, LedgerConfig())
    target = _target(cost_workspace)
    replacement = PURCHASE.replace("Share purchase", "Reviewed purchase").replace(
        "188.79365 EUR", "188.79365 EUR, 2026-10-06"
    )
    update = {
        "op": "replace",
        "reason": "verify date",
        "ref": target["ref"],
        "revision": target["revision"],
        "directive": replacement,
    }
    reduction = (
        '2026-10-07 * "Return one share at cost"\n'
        "  Assets:Test:Shares  -1.00000 TESTSHARE {188.79365 EUR, 2026-10-06}\n"
        "  Income:Test:Benefit  188.79365 EUR"
    )
    result = _propose(cost_workspace, [update, {"op": "insert", "directive": reduction}])
    assert "{188.79365 EUR, 2026-10-06}" in result.items[0]["diff"]
    assert target["directive"] == result.items[0]["old_directive"]
    assert target["postings"][0]["cost_basis"]["number"] == "188.79365"
    update["revision"] = "sha256:" + "0" * 64
    with pytest.raises(RuntimeProtocolError) as captured:
        _propose(cost_workspace, [update])
    assert captured.value.code == "STALE_REVISION"


def test_cost_purchase_approved_apply_and_tamper_rejection(
    cost_workspace: Path,
    tmp_path: Path,
) -> None:
    from .conftest import MANAGED_LEDGER, mark_managed_files

    mark_managed_files(cost_workspace)
    _git(cost_workspace, "commit", "-am", "managed")
    config = LedgerConfig(**MANAGED_LEDGER)
    remote = tmp_path / "cost-remote.git"
    _git(tmp_path, "clone", "--bare", str(cost_workspace), str(remote))
    git_service = LocalGitService(str(remote))
    cache = CachedWorkspaceManager(git_service, ttl_seconds=0)
    cache.CACHE_ROOT = str(tmp_path / "cache")
    lifecycle = RequestWorkspaceLifecycle(
        cache,
        git_service,
        lambda prefix: tempfile.mkdtemp(prefix=prefix, dir=tmp_path),
    )
    runtime = PrivateLedgerRuntime(lifecycle)
    base_head = _git(cost_workspace, "rev-parse", "HEAD")
    prepared = runtime._execute_sync(
        RuntimeExecuteRequest.model_validate(
            {
                "execution_id": "cost_prepare",
                "ledger": MANAGED_LEDGER,
                "operation": "prepare_change_set",
                "repo": {"url": str(remote), "token": "ignored-local-mode"},
                "branch": "main",
                "user_id": "user_cost",
                "arguments": {
                    "expected_head_sha": base_head,
                    "operations": [{"op": "insert", "directive": PURCHASE}],
                },
            }
        )
    )
    envelope = {
        "canonical_action": prepared["action"],
        "owner_user_id": "user_cost",
        "branch": "main",
        "base_head_sha": base_head,
        "payload_digest": "sha256:" + digest_payload(prepared["action"]),
    }
    request = RuntimeExecuteRequest(
        execution_id="cost_apply",
        ledger=MANAGED_LEDGER,
        operation="apply_sealed_plan",
        user_id="user_cost",
        branch="main",
        repo={"url": str(remote), "token": "ignored-local-mode"},
        expected_head_sha=base_head,
        sealed_action=envelope,
    )
    tampered = copy.deepcopy(request)
    action = tampered.sealed_action["canonical_action"]
    action["execution_spec"]["mutation_plan"]["operations"][0]["text"] = "changed cost"
    # Even if the outer transport digest is recalculated, the signed action must fail.
    tampered.sealed_action["payload_digest"] = "sha256:" + digest_payload(action)
    try:
        with pytest.raises(RuntimeProtocolError) as captured:
            runtime._apply_sealed(tampered, "main", config)
        assert captured.value.code == "PROPOSAL_INTEGRITY_FAILED"
        assert _git(remote, "rev-parse", "HEAD") == base_head
        result = runtime._apply_sealed(request, "main", config)
        assert result["status"] == "ok"
        assert result["receipt"]["commit_sha"] == _git(remote, "rev-parse", "HEAD")
        checkout = tmp_path / "published"
        _git(tmp_path, "clone", str(remote), str(checkout))
        assert Beancount.bean_check(str(checkout))[0]
        target = TransactionIndex.build(str(checkout)).search(narration_contains="Share purchase")[
            0
        ]
        assert [p.get("cost_basis") for p in target.detail()["postings"]] == [
            {"number": "188.79365", "currency": "EUR", "date": "2026-10-06"},
            {"number": "188.79365", "currency": "EUR", "date": "2026-10-06"},
            None,
        ]
        assert "1.20820 TESTSHARE" in target.directive
        assert "0.59764 TESTSHARE" in target.directive
        assert _git(cost_workspace, "rev-parse", "HEAD") == base_head
    finally:
        cache.close()


def test_cost_detail_enrichment_preserves_legacy_identity(cost_workspace: Path) -> None:
    sidecar = cost_workspace / "data" / "agent_inc" / "main.beancount"
    text = PURCHASE.replace("{188.79365 EUR}", '{188.79365 EUR, "lot-A"}')
    sidecar.write_text(sidecar.read_text() + "\n" + text + "\n")
    Beancount.invalidate_workspace(str(cost_workspace))
    target = TransactionIndex.build(str(cost_workspace)).search(
        narration_contains="Share purchase"
    )[0]
    legacy = replace(target, posting_cost_basis=())
    assert target.directive_identity == legacy.directive_identity
    detail = target.detail()
    legacy_detail = legacy.detail()
    assert detail["transaction_ref"] == legacy_detail["transaction_ref"]
    assert detail["revision_fingerprint"] == legacy_detail["revision_fingerprint"]
    assert detail["postings"][0]["cost_basis"]["label"] == "lot-A"
    assert "cost_basis" not in target.facts["postings"][0]
    for posting in detail["postings"]:
        posting.pop("cost_basis", None)
    assert detail == legacy_detail


@pytest.mark.parametrize("with_optional_fields", [False, True])
def test_booked_cost_detail_keeps_high_precision_and_optional_fields(
    with_optional_fields: bool,
) -> None:
    cost = SimpleNamespace(
        number=Decimal("188.79365000000000000001"),
        currency="EUR",
        date=date(2026, 10, 6) if with_optional_fields else None,
        label="lot-A" if with_optional_fields else None,
    )
    expected = {"number": "188.79365000000000000001", "currency": "EUR"}
    if with_optional_fields:
        expected.update(date="2026-10-06", label="lot-A")
    assert _posting_cost_basis(SimpleNamespace(cost=cost)) == expected
    assert _posting_cost_basis(SimpleNamespace(cost=None)) is None


def test_cost_update_cannot_target_user_authored_file(cost_workspace: Path) -> None:
    main = cost_workspace / "data" / "main.beancount"
    main.write_text(main.read_text() + "\n" + PURCHASE + "\n")
    Beancount.invalidate_workspace(str(cost_workspace))
    target = _target(cost_workspace)
    before = main.read_bytes()
    with pytest.raises(RuntimeProtocolError) as captured:
        _propose(
            cost_workspace,
            [
                {
                    "op": "replace",
                    "ref": target["ref"],
                    "revision": target["revision"],
                    "reason": "verify",
                    "directive": PURCHASE.replace("Share", "Share2"),
                }
            ],
        )
    assert captured.value.code == "READ_ONLY_DIRECTIVE"
    assert main.read_bytes() == before
