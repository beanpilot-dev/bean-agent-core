"""Cross-request reuse must be narrower than authorization and validation."""

import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import localcontext
from pathlib import Path
from typing import Self
from unittest.mock import Mock, patch

import pytest

from agent_core.services import beancount as bc
from agent_core.services import inspection, preflight_context, read_versions
from agent_core.services.account_lifecycle import inspect_account_close
from agent_core.services.beancount import Beancount
from agent_core.services.ledger_tools.analysis import inventory
from agent_core.services.ledger_tools.catalog import Directives, Inventory
from agent_core.services.ledger_tools.source import SourceIndex, included_sources
from agent_core.services.operations import lifecycle
from agent_core.services.preflight import PreflightService
from agent_core.services.read_versions import ReadVersions
from agent_core.services.runtime import PrivateLedgerRuntime, RuntimeExecuteRequest
from agent_core.services.transaction_index import TransactionIndex
from agent_core.services.types import LedgerConfig
from agent_core.services.workspace import CachedWorkspaceManager, LocalGitService

_CFG = LedgerConfig()
_COUNT = "SELECT count(*) AS n FROM #postings"


@pytest.fixture
def copies(
    ledger_workspace: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[Path]]:
    folder = tmp_path_factory.mktemp("disposable")
    workspaces = [shutil.copytree(ledger_workspace, folder / str(i)) for i in range(6)]
    monkeypatch.setattr(read_versions, "checkout_revision", lambda _: ("a" * 40, "main"))
    monkeypatch.delenv("BEANPILOT_BEANCOUNT_VALIDATE_MODE", raising=False)
    yield workspaces
    for root in workspaces:
        Beancount.invalidate_workspace(str(root))


@pytest.fixture
def versions() -> Iterator[ReadVersions]:
    cache = ReadVersions(-1)
    yield cache
    cache.invalidate()


def _read(
    cache: ReadVersions,
    root: Path | str,
    owner: bytes = b"one",
    branch: str = "main",
    cfg: LedgerConfig = _CFG,
):
    cache.bind(str(root), owner, branch, cfg)
    return Beancount.parsed_ledger(str(root), cfg)


def test_current_copy_scope_and_date_after_origin_cleanup(
    copies: list[Path], versions: ReadVersions, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = map(str, copies[:2])
    original = _read(versions, old)
    native = TransactionIndex.build(old)
    search = Directives(kind="transaction")
    source = SourceIndex(old, _CFG)
    first = source.search(search)["rows"][0]
    assert first["editable"]
    old_detail = source.get(first["ref"]).detail()
    Beancount.invalidate_workspace(old)
    shutil.rmtree(old)

    assert _read(versions, new) is original
    assert all(p.is_relative_to(Path(new)) for p in included_sources(new, _CFG))
    assert TransactionIndex.build(new) is native
    restricted = SourceIndex(new, _CFG, ["Assets"])
    assert restricted._table is source._table
    assert not restricted.get(first["ref"]).editable
    assert SourceIndex(new, _CFG).get(first["ref"]).detail() == old_detail
    # Invalidate the derived indexes only for this check: even the very first
    # lookup after warmup must be able to locate the current source.
    original._indexes.clear()
    assert SourceIndex(new, _CFG).get(first["ref"]).detail() == old_detail
    assert TransactionIndex.build(new).transactions[0].detail() == native.transactions[0].detail()
    spy = Mock(wraps=inspection.build_ledger_context)
    monkeypatch.setattr(inspection, "build_ledger_context", spy)
    lean = PreflightService.validate(new, as_of=date(2026, 1, 1), include_context=False)
    assert lean.status == "CLEAN" and lean.ledger_meta == {"as_of": "2026-01-01"}
    spy.assert_not_called()
    full = PreflightService.validate(new, as_of=date(2026, 1, 2))
    assert full.status == "CLEAN" and full.ledger_meta and full.ledger_meta["as_of"] == "2026-01-02"
    spy.assert_called_once()


def test_day_facts_are_isolated_and_target_text_is_always_fresh(
    copies: list[Path], versions: ReadVersions, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = map(str, copies[:2])
    assert _read(versions, a) is _read(versions, b)
    build = Mock(wraps=preflight_context._derive_day_facts)
    monkeypatch.setattr(preflight_context, "_derive_day_facts", build)
    earlier = date(2026, 5, 11)
    later = date(2026, 5, 12)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda w: PreflightService.validate(w, as_of=earlier), [a, b]))
    build.assert_called_once()
    first, second = results
    assert first.balance_snapshot and first.balance_snapshot == second.balance_snapshot
    first.balance_snapshot["accounts"].clear()
    assert second.balance_snapshot and second.balance_snapshot["accounts"]
    read = inspection._read_target
    monkeypatch.setattr(
        inspection,
        "_read_target",
        lambda root, filename: "fresh" if filename == first.target else read(root, filename),
    )
    refreshed = PreflightService.validate(b, as_of=earlier)
    assert refreshed.recent == "fresh" and refreshed.balance_snapshot == second.balance_snapshot
    build.assert_called_once()
    following = PreflightService.validate(b, as_of=later)
    assert following.flow_summary != second.flow_summary
    assert following.balance_snapshot != second.balance_snapshot
    assert PreflightService.validate(a, as_of=earlier).balance_snapshot == second.balance_snapshot
    assert build.call_count == 3


def test_account_positions_keep_each_leg_once_and_remap_future_evidence(
    copies: list[Path], versions: ReadVersions
) -> None:
    old, new = copies[:2]
    assert _CFG.sidecar_main_path is not None
    account = "Expenses:Food:Dining"
    for root in (old, new):
        with (root / _CFG.sidecar_main_path).open("a") as out:
            out.write(
                '2026-05-13 * "Split"\n'
                "  Expenses:Food:Dining   4 CNY\n"
                "  Expenses:Food:Dining   6 CNY\n"
                "  Assets:Cash\n"
            )
    parsed = _read(versions, old)
    Beancount.invalidate_workspace(str(old))
    shutil.rmtree(old)
    assert _read(versions, new) is parsed
    assert len(list(parsed.account_transactions(account))) == 3
    assert inventory(parsed, Inventory(account=account))["units"] == {"CNY": "95"}
    assert inventory(parsed, Inventory(account="Expenses:Food", descendants=True))["units"] == {
        "CNY": "95"
    }
    cutoff = "2026-05-13"
    assert inventory(parsed, Inventory(account=account, before=cutoff))["units"] == {"CNY": "85"}
    state = inspect_account_close(str(new), account, date(2026, 5, 12))
    assert state and state.last_posting_date == cutoff
    assert state.last_posting_date_at_or_before_close == "2026-05-12"
    assert state.inventory == ("85 CNY",)
    assert len(state.future_postings) == 2
    assert all(f.source_path == _CFG.sidecar_main_path for f in state.future_postings)
    assert len({f.source_line for f in state.future_postings}) == 2


def test_identity_includes_input_bytes_layout_branch_owner_and_actual_head(
    copies: list[Path], versions: ReadVersions, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _read(versions, copies[0])
    assert _read(versions, copies[1], owner=b"two") is not original
    assert _read(versions, copies[2], branch="other") is not original
    layout = LedgerConfig(sidecar_write_dir="alternate")
    assert _read(versions, copies[3], cfg=layout) is not original
    main = copies[4] / _CFG.entry_path
    previous = main.stat()
    main.write_text(main.read_text().replace("Test Ledger", "Next Ledger"))
    os.utime(main, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    assert main.stat().st_size == previous.st_size
    changed = _read(versions, copies[4])
    assert changed is not original and changed.options["title"] == "Next Ledger"
    monkeypatch.setattr(read_versions, "checkout_revision", lambda _: ("b" * 40, "main"))
    assert _read(versions, copies[5]) is not original


def test_one_initial_load_only_and_new_glob_matches_change_the_input(
    copies: list[Path], versions: ReadVersions
) -> None:
    for root in copies:
        main = root / _CFG.entry_path
        main.write_text(main.read_text() + 'include "extra*.bean"\n')
        (root / "data/extra.bean").write_text("; first\n")
    first = _read(versions, copies[0])
    assert not first.errors and _read(versions, copies[1]) is first
    extra = copies[1] / "data/extra-two.bean"
    extra.write_text("2025-01-01 open Assets:Extra\n")
    assert len(Beancount.parsed_ledger(str(copies[1])).entries) == len(first.entries) + 1
    extra.unlink()
    assert Beancount.parsed_ledger(str(copies[1])) is not first
    (copies[2] / "data/extra-two.bean").write_text("; different match\n")
    assert _read(versions, copies[2]) is not first
    assert _read(versions, copies[3]) is first
    versions.invalidate(b"one")
    assert _read(versions, copies[4]) is not first


@pytest.mark.parametrize(
    "reason", ["disabled", "cli", "invalid", "raw", "link", "bytes", "records", "timer"]
)
def test_uncertain_or_out_of_budget_loads_are_request_local(
    copies: list[Path], versions: ReadVersions, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    if reason == "disabled":
        versions = ReadVersions(0)
    if reason == "cli":
        monkeypatch.setenv("BEANPILOT_BEANCOUNT_VALIDATE_MODE", "cli")
    if reason == "timer":
        monkeypatch.setattr(read_versions.Timer, "start", Mock(side_effect=RuntimeError))
    if reason in ("bytes", "records"):
        monkeypatch.setattr(read_versions, "_MAX_" + reason.upper(), 1)
    for root in copies[:2]:
        main = root / _CFG.entry_path
        if reason == "raw":
            main.write_text('option "plugin_processing_mode" "raw"\n' + main.read_text())
        if reason == "invalid":
            main.write_text("invalid directive\n")
        if reason == "link":
            (root / "unrelated").symlink_to(main)
    assert _read(versions, copies[0]) is not _read(versions, copies[1])
    assert not versions._slots


def test_include_enumeration_is_part_of_booking_identity(
    copies: list[Path], versions: ReadVersions, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both files contribute a transaction with the same date and line.
    # Selling before the purchase has exactly one possible cost lot. Selling
    # after the purchase has two, so the native loader rejects the ambiguity.
    for root in copies[:3]:
        directory = root / "data"
        (root / _CFG.entry_path).write_text(
            "2024-01-01 open Assets:Stock ITEM\n2024-01-01 open Assets:Cash USD\n"
            '2024-01-02 * "start"\n  Assets:Stock  2 ITEM {10 USD}\n'
            '  Assets:Cash  -20 USD\ninclude "part-*.bean"\n'
        )
        (directory / "part-a.bean").write_text(
            '2024-01-03 * "sell"\n  Assets:Stock  -1 ITEM {}\n  Assets:Cash\n'
        )
        (directory / "part-b.bean").write_text(
            '2024-01-03 * "add"\n  Assets:Stock  1 ITEM {20 USD}\n  Assets:Cash  -20 USD\n'
        )

    scandir = os.scandir

    # Python 3.13's os.walk calls next() on the scan itself inside the with block.
    class OrderedScan:
        def __init__(self, entries: list[os.DirEntry[str]]) -> None:
            self.entries: Iterator[os.DirEntry[str]] = iter(entries)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc_info: object) -> None:
            pass  # The real scandir stream is already closed.

        def __iter__(self) -> Self:
            return self

        def __next__(self) -> os.DirEntry[str]:
            return next(self.entries)

    def ordered(root: str | Path | bytes | int):
        if not isinstance(root, (str, Path)) or Path(root).name != "data":
            return scandir(root)
        reverse = Path(root).parent != copies[0]
        with scandir(root) as stream:
            return OrderedScan(sorted(stream, key=lambda x: x.name, reverse=reverse))

    monkeypatch.setattr(os, "scandir", ordered)
    clean = _read(versions, copies[0])
    actual = _read(versions, copies[1])
    fresh = Beancount.parsed_ledger(str(copies[2]))
    assert not clean.errors and fresh.errors
    assert actual is not clean
    assert [type(e) for e in actual.errors] == [type(e) for e in fresh.errors]


def test_expiry_eviction_and_old_timer_do_not_discard_new_load(
    copies: list[Path], versions: ReadVersions, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(read_versions, "_MAX_VERSIONS", 1)
    old = _read(versions, copies[0])
    ((key, slot),) = versions._slots.items()
    slot.expires = 0
    current = _read(versions, copies[1])
    assert old is not current and slot.snapshot is None
    versions._expire(key, slot)
    assert _read(versions, copies[2]) is current
    _read(versions, copies[3], owner=b"two")
    assert len(versions._slots) == 1
    assert _read(versions, copies[4]) is not current


def test_native_booking_follows_effective_decimal_context(
    copies: list[Path], versions: ReadVersions
) -> None:
    for root in copies[:3]:
        with (root / _CFG.entry_path).open("a") as out:
            out.write(
                "2025-01-01 open Assets:Part CNY\n"
                '2025-01-02 * "Division"\n'
                "  Assets:Part   (1 / 3) CNY\n"
                "  Income:Salary\n"
                "2025-01-03 balance Assets:Part 0.333333 ~ 0 CNY\n"
            )
    with localcontext(prec=6):
        rounded = _read(versions, copies[0])
        assert not rounded.errors
    with localcontext(prec=28):
        fresh = Beancount.parsed_ledger(str(copies[2]))
        assert fresh.balance_errors_only
        assert _read(versions, copies[1]).balance_errors_only
        assert Beancount.parsed_ledger(str(copies[0])).balance_errors_only


@pytest.mark.parametrize("stage", ["bound", "checking"])
@pytest.mark.parametrize("owner", [None, b"one", b"unrelated"])
def test_delayed_admission_obeys_invalidation(
    copies: list[Path],
    versions: ReadVersions,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    owner: bytes | None,
) -> None:
    versions.bind(str(copies[0]), b"one", "main", _CFG)
    if stage == "bound":
        versions.invalidate(owner)
    else:
        original = read_versions._inputs

        def verify(workspace: str):
            monkeypatch.setattr(read_versions, "_inputs", original)
            versions.invalidate(owner)
            return original(workspace)

        monkeypatch.setattr(read_versions, "_inputs", verify)
    delayed = Beancount.parsed_ledger(str(copies[0]))
    assert not delayed.errors
    assert bool(versions._slots) == (owner == b"unrelated")
    current = _read(versions, copies[1])
    assert (delayed is current) == (owner == b"unrelated")


def test_concurrent_load_coalesces_but_invalidation_blocks_republication(
    copies: list[Path], versions: ReadVersions
) -> None:
    with patch.object(bc, "_parse_snapshot", wraps=bc._parse_snapshot) as parse:
        with ThreadPoolExecutor(4) as pool:
            result = list(pool.map(lambda p: _read(versions, p), copies[:4]))
        assert parse.call_count == 1 and all(x is result[0] for x in result)
    versions.invalidate()
    entered, finish = threading.Event(), threading.Event()
    real = bc._parse_snapshot

    def blocked(main: str, root: str):
        entered.set()
        assert finish.wait(5)
        return real(main, root)

    with ThreadPoolExecutor(1) as pool, patch.object(bc, "_parse_snapshot", blocked):
        job = pool.submit(_read, versions, copies[4])
        assert entered.wait(5)
        versions.invalidate()
        finish.set()
        stale = job.result(timeout=5)
    assert not versions._slots
    assert _read(versions, copies[5]) is not stale


def test_private_rechecks_each_checkout_and_disposes_local_state(
    bare_ledger_repo: Path, tmp_path: Path
) -> None:
    git = LocalGitService(str(bare_ledger_repo))
    manager = CachedWorkspaceManager(git, -1, 30)
    manager.CACHE_ROOT = str(tmp_path / "cache")
    runtime = PrivateLedgerRuntime(
        lifecycle.RequestWorkspaceLifecycle(
            manager, git, lambda prefix: tempfile.mkdtemp(dir=tmp_path, prefix=prefix)
        )
    )
    branch = subprocess.check_output(
        ["git", "symbolic-ref", "--short", "HEAD"], cwd=bare_ledger_repo, text=True
    ).strip()

    def query(user: str):
        request = RuntimeExecuteRequest.model_validate(
            dict(
                operation="ledger_query",
                user_id=user,
                execution_id="read",
                repo=dict(url="https://example.invalid/synthetic", token="dummy"),
                branch=branch,
                arguments=dict(bql=_COUNT),
            )
        )
        return runtime._execute_sync(request, time.time())

    try:
        with (
            patch.object(bc, "_parse_snapshot", wraps=bc._parse_snapshot) as parse,
            patch.object(
                lifecycle, "enforce_plugin_policy", wraps=lifecycle.enforce_plugin_policy
            ) as policy,
            patch.object(
                git, "validate_request_credentials", wraps=git.validate_request_credentials
            ) as auth,
        ):
            first = query("one")
            assert first["status"] == "ok" and query("one")["rows"] == first["rows"]
            assert parse.call_count == 1
            assert query("two")["rows"] == first["rows"]
            assert parse.call_count == 2 and policy.call_count == 3 and auth.call_count >= 3
            paths = [call.args[0] for call in policy.call_args_list]
            assert len(set(paths)) == 3 and all(not Path(w).exists() for w in paths)
            assert all((w, _CFG.entry_path) not in Beancount._parsed_cache for w in paths)
            manager.invalidate("one", "", branch=branch)
            assert query("one")["rows"] == first["rows"]
            assert parse.call_count == 3
    finally:
        manager.close()
    assert not manager._versions._slots
