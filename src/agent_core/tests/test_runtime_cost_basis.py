"""Explicit lot costs through structured preparation, reads, and approved apply."""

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
from agent_core.services.mutations.plans import MutationPlan
from agent_core.services.operations.lifecycle import RequestWorkspaceLifecycle
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
    _render_transaction,
)
from agent_core.services.transaction_index import TransactionIndex, _posting_cost_basis
from agent_core.services.types import LedgerConfig
from agent_core.services.workspace import CachedWorkspaceManager, LocalGitService


def _git(workspace: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=workspace, check=True, capture_output=True, text=True
    ).stdout.strip()


def _purchase() -> dict:
    return {
        "date": "2026-10-06",
        "payee": "Synthetic employer",
        "narration": "Share purchase",
        "postings": [
            {
                "account": "Assets:Test:Shares",
                "units": {"number": number, "currency": "TESTSHARE"},
                "cost": {"number": "188.79365", "currency": "EUR"},
            }
            for number in ("1.20820", "0.59764")
        ]
        + [
            {
                "account": "Income:Test:Benefit",
                "units": {"number": "-340.93", "currency": "EUR"},
            }
        ],
    }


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


def _prepare(workspace: Path, transaction: dict) -> dict:
    return PrivateLedgerRuntime(object())._prepare(
        {"operations": [{"kind": "create_transaction", "transaction": transaction}]},
        str(workspace),
        LedgerConfig(),
        owner="user_cost",
        branch="main",
    )


@pytest.mark.parametrize(
    ("cost", "suffix"),
    [
        (None, "cost"),
        ({}, "cost.number"),
        ({"number": 188.79365, "currency": "EUR"}, "cost.number"),
        ({"number": "-1", "currency": "EUR"}, "cost.number"),
        ({"number": "NaN", "currency": "EUR"}, "cost.number"),
        ({"number": "1e2", "currency": "EUR"}, "cost.number"),
        ({"number": "١", "currency": "EUR"}, "cost.number"),
        ({"number": "1\n2020-01-01 open Assets:Injected", "currency": "EUR"}, "cost.number"),
        ({"number": "1"}, "cost.currency"),
        ({"number": "1", "currency": "EUR}"}, "cost.currency"),
        ({"number": "1", "currency": "EUR", "date": "2026-02-30"}, "cost.date"),
        ({"number": "1", "currency": "EUR", "date": None}, "cost.date"),
        ({"number": "1", "currency": "EUR", "date": "2026-1-01"}, "cost.date"),
        ({"number": "1", "currency": "EUR", "total": "100"}, "cost"),
        ({"number": "1", "currency": "EUR", "label": "lot"}, "cost"),
    ],
)
def test_malformed_costs_have_exact_safe_paths(cost: object, suffix: str) -> None:
    transaction = _purchase()
    transaction["postings"][0]["cost"] = cost
    with pytest.raises(RuntimeProtocolError) as captured:
        _render_transaction(transaction, "operations[2].transaction")
    assert captured.value.code == "INVALID_ARGUMENTS"
    assert captured.value.details["path"] == f"operations[2].transaction.postings[0].{suffix}"
    assert "Injected" not in str(captured.value)


@pytest.mark.parametrize("number", ["0", "0.00000", "+188.7936500"])
def test_cost_renderer_preserves_decimal_spelling_and_optional_date(number: str) -> None:
    transaction = _purchase()
    transaction["postings"][0]["cost"].update(number=number, date="2026-10-01")
    assert f"1.20820 TESTSHARE {{{number} EUR, 2026-10-01}}" in _render_transaction(transaction)


def test_purchase_seals_complete_costs_without_changing_source(cost_workspace: Path) -> None:
    before = {p: p.read_bytes() for p in cost_workspace.rglob("*.beancount")}
    head = _git(cost_workspace, "rev-parse", "HEAD")
    result = _prepare(cost_workspace, _purchase())
    assert result["status"] == "approval_required"
    action = result["action"]
    assert action["policy"]["requires_approval"] is True
    expected = _render_transaction(_purchase())
    assert result["review"]["operations"][0]["diff"] == expected
    plan = MutationPlan.from_spec(action["execution_spec"]["mutation_plan"])
    assert plan.operations[0].text == expected
    assert {p: p.read_bytes() for p in cost_workspace.rglob("*.beancount")} == before
    assert _git(cost_workspace, "rev-parse", "HEAD") == head


@pytest.mark.parametrize(
    "failure", ["missing_cost", "unbalanced", "unmatched_lot", "ambiguous_lot"]
)
def test_costs_do_not_bypass_booking_or_balance_validation(
    cost_workspace: Path,
    failure: str,
) -> None:
    transaction = _purchase()
    if failure == "missing_cost":
        for posting in transaction["postings"]:
            posting.pop("cost", None)
    elif failure == "unbalanced":
        transaction["postings"][-1]["units"]["number"] = "-300.00"
    else:
        sidecar = cost_workspace / "data" / "agent_inc" / "main.beancount"
        seed = _render_transaction(_purchase())
        if failure == "ambiguous_lot":
            seed += "\n\n" + seed.replace("2026-10-06", "2026-10-05")
        sidecar.write_text(sidecar.read_text() + "\n" + seed + "\n")
        Beancount.invalidate_workspace(str(cost_workspace))
        transaction["date"] = "2026-10-07"
        transaction["postings"] = [transaction["postings"][0], transaction["postings"][-1]]
        transaction["postings"][0]["units"]["number"] = "-1.00000"
        cost_number = "190.00000" if failure == "unmatched_lot" else "188.79365"
        transaction["postings"][0]["cost"]["number"] = cost_number
        transaction["postings"][-1]["units"]["number"] = cost_number
    before = {p: p.read_bytes() for p in cost_workspace.rglob("*.beancount")}
    result = _prepare(cost_workspace, transaction)
    assert result["status"] == "error"
    assert result["error"]["code"] == "VALIDATION_FAILED"
    assert {p: p.read_bytes() for p in cost_workspace.rglob("*.beancount")} == before


def test_explicit_date_reduction_and_cost_update_remain_revision_bound(
    cost_workspace: Path,
) -> None:
    purchase = _prepare(cost_workspace, _purchase())
    MutationApplier().apply(
        str(cost_workspace),
        MutationPlan.from_spec(purchase["action"]["execution_spec"]["mutation_plan"]),
        LedgerConfig(),
    )
    Beancount.invalidate_workspace(str(cost_workspace))
    target = TransactionIndex.build(str(cost_workspace)).search(
        narration_contains="Share purchase"
    )[0]
    replacement = _purchase()
    replacement["narration"] = "Reviewed purchase"
    for posting in replacement["postings"][:2]:
        posting["cost"]["date"] = "2026-10-06"
    update = {
        "kind": "update_transaction",
        "transaction_ref": target.transaction_ref,
        "revision_fingerprint": target.revision_fingerprint,
        "transaction": replacement,
    }
    reduction = {
        "date": "2026-10-07",
        "narration": "Return one share at cost",
        "postings": [
            {
                "account": "Assets:Test:Shares",
                "units": {"number": "-1.00000", "currency": "TESTSHARE"},
                "cost": {"number": "188.79365", "currency": "EUR", "date": "2026-10-06"},
            },
            {"account": "Income:Test:Benefit", "units": {"number": "188.79365", "currency": "EUR"}},
        ],
    }
    runtime = PrivateLedgerRuntime(object())
    result = runtime._prepare(
        {"operations": [update, {"kind": "create_transaction", "transaction": reduction}]},
        str(cost_workspace),
        LedgerConfig(),
    )
    assert result["status"] == "approval_required"
    assert "{188.79365 EUR, 2026-10-06}" in result["review"]["operations"][0]["diff"]
    assert target.directive in result["review"]["operations"][0]["old_directive"]
    update["revision_fingerprint"] = "sha256:" + "0" * 64
    with pytest.raises(RuntimeProtocolError) as captured:
        runtime._prepare({"operations": [update]}, str(cost_workspace), LedgerConfig())
    assert captured.value.code == "STALE_TRANSACTION_REVISION"


def test_cost_purchase_approved_apply_and_tamper_rejection(
    cost_workspace: Path,
    tmp_path: Path,
) -> None:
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
    prepared = _prepare(cost_workspace, _purchase())
    base_head = _git(cost_workspace, "rev-parse", "HEAD")
    envelope = {
        "canonical_action": prepared["action"],
        "owner_user_id": "user_cost",
        "branch": "main",
        "base_head_sha": base_head,
        "payload_digest": "sha256:" + digest_payload(prepared["action"]),
    }
    request = RuntimeExecuteRequest(
        execution_id="cost_apply",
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
            runtime._apply_sealed(tampered, "main", LedgerConfig())
        assert captured.value.code == "PROPOSAL_INTEGRITY_FAILED"
        assert _git(remote, "rev-parse", "HEAD") == base_head
        result = runtime._apply_sealed(request, "main", LedgerConfig())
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
    text = _render_transaction(_purchase()).replace("{188.79365 EUR}", '{188.79365 EUR, "lot-A"}')
    sidecar.write_text(sidecar.read_text() + "\n" + text + "\n")
    Beancount.invalidate_workspace(str(cost_workspace))
    target = TransactionIndex.build(str(cost_workspace)).search(
        narration_contains="Share purchase"
    )[0]
    legacy = replace(target, posting_cost_basis=())
    # Captured from the pre-feature index for this same parsed directive.
    assert target.directive_identity == (
        "19ce290653b4f598757eb1266ed96e55e903b3887a126ff21dbb72ab28b84eb6"
    )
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
    main.write_text(main.read_text() + "\n" + _render_transaction(_purchase()) + "\n")
    Beancount.invalidate_workspace(str(cost_workspace))
    target = TransactionIndex.build(str(cost_workspace)).search(
        narration_contains="Share purchase"
    )[0]
    update = {
        "kind": "update_transaction",
        "transaction_ref": target.transaction_ref,
        "revision_fingerprint": target.revision_fingerprint,
        "transaction": _purchase(),
    }
    before = main.read_bytes()
    with pytest.raises(RuntimeProtocolError) as captured:
        PrivateLedgerRuntime(object())._prepare(
            {"operations": [update]},
            str(cost_workspace),
            LedgerConfig(),
        )
    assert captured.value.code == "SIDECAR_WRITE_ISOLATION"
    assert main.read_bytes() == before
