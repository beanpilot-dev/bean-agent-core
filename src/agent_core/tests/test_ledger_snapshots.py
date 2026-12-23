"""Regression checks for snapshot identity, isolation and work per ledger version."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from beancount import loader

from agent_core.services.beancount import Beancount
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.mutations.facts import (
    capture_checkpoint_fact,
    capture_price_state_fact,
    semantic_facts_hold,
)
from agent_core.services.mutations.plans import MutationPlan
from agent_core.services.mutations.preparation import MutationPreparationService
from agent_core.services.preflight import PreflightService
from agent_core.services.price_directives import PriceIdentity
from agent_core.services.queries import LedgerQueryService
from agent_core.services.types import LedgerConfig, PendingAction


def test_preflight_queries_and_sealed_account_facts_share_one_base_parse(
    ledger_workspace: Path,
) -> None:
    ws = str(ledger_workspace)
    with (
        patch.object(loader, "_uncached_load_file", wraps=loader._uncached_load_file) as loads,
        patch.object(Beancount, "run_bql_rows", side_effect=AssertionError("unexpected CLI")),
    ):
        assert PreflightService.validate(ws).status == "CLEAN"
        assert PreflightService.list_accounts(ws)
        assert LedgerQueryService.find_accounts(ws, "Cash").count == 1
        capture_checkpoint_fact(ws, "Assets:Cash", "2026-05-01", "CNY")
        capture_price_state_fact(ws, PriceIdentity("2026-05-01", "USD", "CNY", "7"))
        draft = MutationPreparationService().prepare_bulk(
            ws,
            '2026-06-01 * "Test"\n  Assets:Cash  -3 CNY\n'
            "  Expenses:Transport:Gas  2 CNY\n  Expenses:Food:Dining  1 CNY\n",
            "test",
        )
        assert isinstance(draft, PendingAction)
        plan = MutationPlan.from_spec(draft.execution_spec["mutation_plan"])
        assert len(plan.semantic_facts) == 3
        assert semantic_facts_hold(ws, plan.semantic_facts)
        assert loads.call_count == 2
        first, second = (Path(call.args[0]) for call in loads.call_args_list)
        assert first == ledger_workspace / "data/main.beancount"
        assert second != first and not second.exists()
        assert (str(second.parents[1]), "data/main.beancount") not in Beancount._parsed_cache


def test_preflight_rejects_dangling_monthly_include(ledger_workspace: Path) -> None:
    target = ledger_workspace / sidecar_target_file()
    target.unlink()
    ws = str(ledger_workspace)
    assert PreflightService.validate(ws).status == "ERROR"
    assert not target.exists()
    assert not Beancount.bean_check(ws)[0]


def test_account_scope_and_entry_point_are_part_of_snapshot_identity(
    ledger_workspace: Path,
) -> None:
    ws = str(ledger_workspace)
    (ledger_workspace / "other.beancount").write_text("2020-01-01 open Assets:Other CNY\n")
    alternate = LedgerConfig(entry_path="other.beancount")
    assert "Assets:Other" not in PreflightService.list_accounts(ws)
    assert not any("Other" in line for line in PreflightService.get_raw_open_directives(ws))
    assert PreflightService.list_accounts(ws, alternate) == ["Assets:Other"]
    assert PreflightService.get_raw_open_directives(ws, alternate) == [
        "2020-01-01 open Assets:Other CNY"
    ]
    Beancount.invalidate_workspace(ws)
    assert not any(key[0] == ws for key in Beancount._parsed_cache)


def test_fingerprint_includes_nonstandard_glob_members_and_same_size_edits(
    ledger_workspace: Path,
) -> None:
    ws = str(ledger_workspace)
    root = ledger_workspace / "data/main.beancount"
    root.write_text(root.read_text() + 'include "*.extra"\n')
    extra = root.with_suffix(".extra")
    extra.write_text("2020-01-01 open Assets:Other CNY\n")
    assert "Assets:Other" in PreflightService.list_accounts(ws)
    before = extra.stat()
    extra.write_text("2020-01-01 open Assets:Third CNY\n")
    os.utime(extra, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert "Assets:Third" in PreflightService.list_accounts(ws)
    (extra.parent / "more.extra").write_text("2020-01-01 open Assets:More CNY\n")
    assert "Assets:More" in PreflightService.list_accounts(ws)


def test_parallel_reads_coalesce_and_late_completion_cannot_revive_invalidated_cache(
    ledger_workspace: Path,
) -> None:
    ws = str(ledger_workspace)
    original = loader._uncached_load_file
    entered, release = Event(), Event()

    def wait_for_concurrent_reader(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    with (
        patch.object(loader, "_uncached_load_file", side_effect=wait_for_concurrent_reader) as spy,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        one = pool.submit(Beancount.parsed_ledger, ws)
        assert entered.wait(5)
        two = pool.submit(Beancount.parsed_ledger, ws)
        release.set()
        assert one.result() is two.result()
        assert spy.call_count == 1
        Beancount.invalidate_workspace(ws)
        entered.clear()
        release.clear()
        late = pool.submit(Beancount.parsed_ledger, ws)
        assert entered.wait(5)
        Beancount.invalidate_workspace(ws)
        release.set()
        assert late.result() is not Beancount.parsed_ledger(ws)


def test_in_process_parse_never_uses_repository_disk_cache(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disk_cache = ledger_workspace / "data/.main.beancount.picklecache"
    disk_cache.write_bytes(b"test marker")
    assert PreflightService.validate(str(ledger_workspace)).status == "CLEAN"
    assert disk_cache.read_bytes() == b"test marker"
    monkeypatch.delattr(loader, "_uncached_load_file")
    Beancount.invalidate_workspace(str(ledger_workspace))
    assert PreflightService.validate(str(ledger_workspace)).status == "ERROR"


def test_balance_repair_classification_requires_only_checkpoint_mismatches(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = str(ledger_workspace)
    root = ledger_workspace / "data/main.beancount"
    root.write_text(root.read_text() + "2026-07-01 balance Assets:Cash  120 CNY\n")
    assert PreflightService.validate(ws).balance_errors_only
    with patch("agent_core.services.inspection.build_ledger_context", side_effect=ValueError):
        assert PreflightService.validate(ws).balance_errors_only
    with monkeypatch.context() as cli:
        cli.setenv("BEANPILOT_BEANCOUNT_VALIDATE_MODE", "cli")
        cli.setattr(Beancount, "_bean_check_cli", lambda *_: (False, "test"))
        assert not PreflightService.validate(ws).balance_errors_only
    root.write_text(root.read_text() + "2026-07-01 balance Assets:Cash  120 USD\n")
    assert not PreflightService.validate(ws).balance_errors_only
    root.write_text(root.read_text() + "invalid\n")
    assert not PreflightService.validate(ws).balance_errors_only


@pytest.mark.parametrize("leaf", ["401K", "A"])
def test_numeric_and_short_account_components_survive_approval_replay(
    ledger_workspace: Path, leaf: str
) -> None:
    account = f"Assets:Retirement:{leaf}"
    main = ledger_workspace / "data/main.beancount"
    with main.open("a") as stream:
        stream.write(f"2020-01-01 open {account} CNY\n")
    ws = str(ledger_workspace)
    tx = f'2026-06-01 * "Test"\n  ! {account}  1 CNY\n  Assets:Cash  -1 CNY\n'
    service = MutationPreparationService()
    action = service.prepare_bulk(ws, tx, "test")
    assert isinstance(action, PendingAction)
    plan = MutationPlan.from_spec(action.execution_spec["mutation_plan"])
    assert {fact.subject for fact in plan.semantic_facts} == {account, "Assets:Cash"}
    assert semantic_facts_hold(ws, plan.semantic_facts)
    denied = service.prepare_commit(ws, tx, "test", ["Assets:Cash"])
    assert getattr(denied, "invariant", None) == "CONVERSATION_SCOPE"
