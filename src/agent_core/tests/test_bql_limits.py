"""Budget tests using only synthetic ledger rows and local query workers."""

import asyncio
import gc
import io
import json
import logging
import signal
import subprocess
import threading
from pathlib import Path
from time import monotonic
from unittest.mock import Mock

import pytest
from beancount.core.data import Transaction

from agent_core.services import bql
from agent_core.services.beancount import Beancount
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.queries import LedgerQueryService
from agent_core.workflow.read_results import MAX_BQL_RESULT_BYTES, bql_result

_COUNT = "SELECT count(*) AS n"
# A read-only expression with a non-yielding regex matcher tests the OS timer.
_EXPENSIVE = 'SELECT "' + "a" * 42 + '!" ~ "^(a+)+$" AS heavy FROM #'


_Processes = tuple[list[subprocess.Popen[bytes]], threading.Event]


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> _Processes:
    seen: list[subprocess.Popen[bytes]] = []
    entered = threading.Event()
    execute = bql._Worker.query

    def observe(worker: bql._Worker, statement: str, deadline: float):
        seen.append(worker.process)
        entered.set()
        return execute(worker, statement, deadline)

    monkeypatch.setattr(bql._Worker, "query", observe)
    return seen, entered


async def test_parallel_query_and_cancellation_reap_only_the_busy_worker(
    ledger_workspace: Path,
    workers: _Processes,
) -> None:
    processes, entered = workers
    workspace = str(ledger_workspace)
    slow = asyncio.create_task(run_blocking(Beancount.run_bql_rows, workspace, _EXPENSIVE))
    assert await asyncio.to_thread(entered.wait, 2)
    rows, error = await run_blocking(Beancount.run_bql_rows, workspace, _COUNT)
    assert rows and not error and not slow.done()
    assert len(processes) == 2 and processes[0] != processes[1]
    start = monotonic()
    slow.cancel()
    with pytest.raises(asyncio.CancelledError):
        await slow
    assert monotonic() - start < 1
    assert processes[0].returncode == -signal.SIGKILL
    assert bql._slots.qsize() == bql._slots.maxsize
    assert Beancount.run_bql_rows(workspace, _COUNT) == (rows, None)


@pytest.mark.parametrize("budget", ["cpu", "wall"])
def test_deadline_reaps_and_restores_capacity(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch, workers: _Processes, budget: str
) -> None:
    if budget == "wall":
        monkeypatch.setattr(bql, "WALL_SECONDS", 0.1)
    error = Beancount.run_bql_rows(str(ledger_workspace), _EXPENSIVE)
    assert error == ([], bql.QueryFailure.LIMIT)
    processes, _ = workers
    expected = signal.SIGPROF if budget == "cpu" else signal.SIGKILL
    assert processes[0].returncode == -expected
    assert bql._slots.qsize() == bql._slots.maxsize


def test_dead_idle_worker_is_replaced_before_dispatch(
    ledger_workspace: Path, workers: _Processes
) -> None:
    processes, _ = workers
    snapshot = Beancount.parsed_ledger(str(ledger_workspace))
    rows, error = snapshot.query(_COUNT)
    assert rows and error is None
    processes[0].terminate()
    processes[0].wait(timeout=2)
    assert snapshot.query(_COUNT) == (rows, None)
    assert len(processes) == 2 and processes[0] != processes[1]
    assert bql._slots.qsize() == bql._slots.maxsize


def test_no_partial_result_or_false_count(
    ledger_workspace: Path, caplog: pytest.LogCaptureFixture
) -> None:
    workspace = str(ledger_workspace)
    caplog.set_level(logging.INFO, logger=bql.__name__)
    # Generate a high-cardinality data set with one loaded snapshot.
    main = ledger_workspace / "data/main.beancount"
    with main.open("a") as ledger:
        for index in range(2100):
            ledger.write(
                f'2026-01-01 * "private-{index}"\n'
                "  Assets:Cash  -1 CNY\n  Expenses:Food:Dining  1 CNY\n"
            )
    snapshot = Beancount.parsed_ledger(workspace)
    assert not snapshot.errors
    expected_count = sum(len(getattr(e, "postings", [])) for e in snapshot.entries)

    def query(text: str):
        return LedgerQueryService.query_bql(workspace, text)

    # Check result count, rendered bytes, encoded bytes and input limits separately.
    for text in (
        "SELECT narration",
        'SELECT "' + "x" * 5000 + '" AS wide LIMIT 200',
        'SELECT account AS "' + "wide" * 500 + '" LIMIT 300',
        "SELECT " + "x" * bql.MAX_QUERY,
    ):
        result = query(text)
        assert result.status == "ERROR" and not result.rows
        visible = bql_result(result)
        assert visible["error_code"] == "BQL_LIMIT_EXCEEDED" and visible["hint"]
        assert not {"count", "rows", "total", "truncated"} & visible.keys()
    wide = query('SELECT "' + "界" * 500 + '" AS wide LIMIT 50')
    assert wide.status == "SUCCESS"
    limited = bql_result(wide)
    assert limited["error_code"] == "BQL_LIMIT_EXCEEDED"
    assert len(json.dumps(limited).encode()) < MAX_BQL_RESULT_BYTES
    assert "private" not in caplog.text and "SELECT" not in caplog.text
    assert "peak_rss_kib=" in caplog.text
    assert bql_result(query(_COUNT)) == {
        "status": "SUCCESS",
        "rows": [{"n": str(expected_count)}],
        "count": 1,
    }
    assert Beancount.parsed_ledger(workspace) is snapshot


def test_single_field_obeys_csv_limit_in_worker(ledger_workspace: Path) -> None:
    snapshot = Beancount.parsed_ledger(str(ledger_workspace))
    transaction = next(item for item in snapshot.entries if isinstance(item, Transaction))

    def query(size: int):
        entry = transaction._replace(narration="a" * size)
        return bql.query_rows((entry,), snapshot.options, "SELECT narration LIMIT 1")

    rows, error = query(131080)
    assert error is None and len(rows[0]["narration"]) == 131080
    assert query(524288) == ([], bql.QueryFailure.LIMIT)


def test_snapshot_limit_does_not_suggest_retrying_query(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bql, "MAX_SNAPSHOT", 128)
    result = LedgerQueryService.query_bql(str(ledger_workspace), _COUNT)
    assert result.error is bql.QueryFailure.SNAPSHOT
    assert bql_result(result)["error_code"] == "BQL_SNAPSHOT_TOO_LARGE"
    assert not result.rows


def test_reuse_transfer_only_not_results_or_mutable_query_state(
    ledger_workspace: Path, workers: _Processes, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = Beancount.parsed_ledger(str(ledger_workspace))
    processes, _ = workers
    sent: list[int] = []
    original = bql.QuerySnapshot.send

    def send(snapshot: bql.QuerySnapshot, transfer: bql._Transfer) -> None:
        original(snapshot, transfer)
        sent.append(transfer.sent)

    monkeypatch.setattr(bql.QuerySnapshot, "send", send)
    first, error = snapshot.query(_COUNT)
    assert first and error is None
    assert snapshot.query("SELECT count(*) AS n WHERE FALSE") != (first, None)
    assert snapshot.query("SELECT invalid_column")[1]
    assert snapshot.query(_COUNT) == (first, None)
    assert len(sent) == 1 and len(processes) == 4 and len(set(processes)) == 1
    duplicate = bql.QuerySnapshot(snapshot.entries, snapshot.options)
    assert duplicate.query(_COUNT) == (first, None)
    assert processes[-1] is not processes[0] and len(sent) == 2
    del duplicate
    gc.collect()
    assert processes[-1].poll() is not None
    assert processes[0].poll() is None

    # A hit must charge the complete snapshot plus the current command.
    monkeypatch.setattr(bql, "MAX_SNAPSHOT", sent[0] + 1)
    assert snapshot.query(_COUNT) == ([], bql.QueryFailure.SNAPSHOT)
    assert processes[0].poll() is not None


def test_expiry_and_retirement_when_a_process_cannot_be_kept(
    ledger_workspace: Path, workers: _Processes, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = Beancount.parsed_ledger(str(ledger_workspace))
    processes, _ = workers
    monkeypatch.setattr(bql, "_MAX_AGE", 0)
    assert snapshot.query(_COUNT)[0]
    assert processes[0].poll() is not None
    monkeypatch.setattr(bql, "_MAX_AGE", 120)
    monkeypatch.setattr(bql.Timer, "start", Mock(side_effect=RuntimeError))
    assert snapshot.query(_COUNT)[0]
    assert processes[1].poll() is not None
    assert bql._slots.qsize() == bql._slots.maxsize


def test_worker_retires_at_use_limit_without_retaining_a_mutated_snapshot(
    ledger_workspace: Path, workers: _Processes
) -> None:
    workspace = str(ledger_workspace)
    processes, _ = workers
    snapshot = Beancount.parsed_ledger(workspace)
    first = snapshot.query(_COUNT)
    for _ in range(31):
        assert snapshot.query(_COUNT) == first
    assert len(set(processes)) == 1 and processes[0].poll() is not None
    assert snapshot.query(_COUNT) == first
    assert processes[-1] is not processes[0]
    with (ledger_workspace / "data/main.beancount").open("a") as source:
        source.write(
            '2026-03-04 * "another"\n  Assets:Cash  -1 CNY\n  Expenses:Food:Dining  1 CNY\n'
        )
    new = Beancount.parsed_ledger(workspace)
    assert new.query(_COUNT)[0] == [{"n": str(int(first[0][0]["n"]) + 2)}]
    assert processes[-1] is not processes[-2]
    assert snapshot.query(_COUNT) == first
    assert processes[-1] is processes[-3]


def test_projection_removes_native_paths_before_transfer(ledger_workspace: Path) -> None:
    from beancount.core import data

    snapshot = Beancount.parsed_ledger(str(ledger_workspace))
    doc = data.Document(
        {"filename": str(ledger_workspace / "data/main.beancount"), "lineno": 1},
        snapshot.entries[0].date,
        "Assets:Cash",
        str(ledger_workspace / "report.pdf"),
        frozenset(),
        frozenset(),
    )
    outside = doc._replace(filename="/private/other.pdf")
    projected = bql.QuerySnapshot(
        (*snapshot.entries, doc, outside), snapshot.options, ledger_workspace
    )
    payload = io.BytesIO()
    projected.send(payload)
    assert bytes(ledger_workspace) not in payload.getvalue()
    assert b"/private/" not in payload.getvalue()
    assert b"data/main.beancount" in payload.getvalue()
    assert b"report.pdf" in payload.getvalue() and b"<generated>" in payload.getvalue()
