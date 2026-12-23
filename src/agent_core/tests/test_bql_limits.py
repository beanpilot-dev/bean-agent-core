"""Budget tests using only synthetic ledger rows and local query workers."""

import asyncio
import json
import logging
import signal
import threading
from time import monotonic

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


@pytest.fixture
def workers(monkeypatch):
    seen = []
    entered = threading.Event()
    execute = bql._Worker.query

    def observe(worker, *args):
        seen.append(worker.process)
        entered.set()
        return execute(worker, *args)

    monkeypatch.setattr(bql._Worker, "query", observe)
    return seen, entered


async def test_parallel_query_and_cancellation_reap_only_the_busy_worker(
    ledger_workspace,
    workers,
):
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
def test_deadline_reaps_and_restores_capacity(ledger_workspace, monkeypatch, workers, budget):
    if budget == "wall":
        monkeypatch.setattr(bql, "WALL_SECONDS", 0.1)
    error = Beancount.run_bql_rows(str(ledger_workspace), _EXPENSIVE)
    assert error == ([], bql.QueryFailure.LIMIT)
    processes, _ = workers
    expected = signal.SIGPROF if budget == "cpu" else signal.SIGKILL
    assert processes[0].returncode == -expected
    assert bql._slots.qsize() == bql._slots.maxsize


def test_no_partial_result_or_false_count(ledger_workspace, caplog):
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

    def query(text):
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


def test_single_field_obeys_csv_limit_in_worker(ledger_workspace):
    snapshot = Beancount.parsed_ledger(str(ledger_workspace))
    transaction = next(item for item in snapshot.entries if isinstance(item, Transaction))

    def query(size):
        entry = transaction._replace(narration="a" * size)
        return bql.query_rows((entry,), snapshot.options, "SELECT narration LIMIT 1")

    rows, error = query(131080)
    assert error is None and len(rows[0]["narration"]) == 131080
    assert query(524288) == ([], bql.QueryFailure.LIMIT)


def test_snapshot_limit_does_not_suggest_retrying_query(ledger_workspace, monkeypatch):
    monkeypatch.setattr(bql, "MAX_SNAPSHOT", 128)
    result = LedgerQueryService.query_bql(str(ledger_workspace), _COUNT)
    assert result.error is bql.QueryFailure.SNAPSHOT
    assert bql_result(result)["error_code"] == "BQL_SNAPSHOT_TOO_LARGE"
    assert not result.rows
