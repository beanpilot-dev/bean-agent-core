"""Exercise the read-only adapter with the real parser, compiler and renderer."""

import csv
import io
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import beanquery
import pytest
from beancount import loader
from beanquery.sources.beancount import PostingsTable

from agent_core.services.beancount import Beancount
from agent_core.services.queries import LedgerQueryService
from agent_core.services.types import LedgerConfig

_FIXTURE = Path(__file__).parents[3] / "benchmark/fixtures/investments-us-v1"
_BQL = "SELECT date, position, balance, balance AS duplicate"
_COUNT = "SELECT count(*) AS n"


@pytest.mark.parametrize(
    "query",
    [
        _BQL,
        "SELECT account, sum(position) AS balance GROUP BY account ORDER BY account",
        "SELECT date, payee, narration, position, price ORDER BY date",
        "SELECT position FROM OPEN ON 2026-06-01 CLOSE ON 2026-06-22",
        "SELECT account WHERE FALSE",
        'SELECT "semi;colon,comma" AS label FROM #;',
        "JOURNAL",
        "BALANCES",
    ],
)
def test_csv_matches_installed_cli(query: str, tmp_path: Path) -> None:
    workspace = shutil.copytree(_FIXTURE, tmp_path / "workspace")
    config = LedgerConfig(entry_path="main.beancount")
    rows, error = Beancount.run_bql_rows(str(workspace), query, config)
    assert error is None
    result = subprocess.run(
        [
            Beancount._bean_bin(str(workspace), "bean-query"),
            "-f",
            "csv",
            str(workspace / config.entry_path),
            query,
        ],
        cwd=workspace,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0
    expected = [
        {name: value.strip() for name, value in row.items()}
        for row in csv.DictReader(io.StringIO(result.stdout))
    ]
    assert rows == expected


def test_parallel_readers_share_one_load_but_isolate_balance_caches(
    ledger_workspace: Path,
) -> None:
    workspace = str(ledger_workspace)
    config = LedgerConfig(entry_path="alternate.beancount")
    alternate = ledger_workspace / config.entry_path
    alternate.write_text("")
    with (
        patch.object(loader, "_uncached_load_file", wraps=loader._uncached_load_file) as loads,
        patch("subprocess.run", side_effect=AssertionError("unexpected process")),
        patch("beanquery.sources.beancount.loader.load_file", side_effect=AssertionError("reload")),
        ThreadPoolExecutor(max_workers=6) as pool,
    ):
        global_cache = PostingsTable.balance.cache_info()
        reads = [pool.submit(Beancount.run_bql_rows, workspace, _BQL) for _ in range(12)]
        expected, error = reads[0].result()
        assert error is None and expected
        assert all(row["balance"] == row["duplicate"] for row in expected)
        assert all(f.result() == (expected, None) for f in reads)
        assert PostingsTable.balance.cache_info() == global_cache
        account = LedgerQueryService.get_accounts(workspace)[0]
        assert LedgerQueryService.get_balance(workspace, account).status == "SUCCESS"
        assert loads.call_count == 1
        assert Beancount.run_bql_rows(workspace, "SELECT account", config) == ([], None)
        assert loads.call_count == 2
        alternate.write_text('include "data/main.beancount"\n')
        assert Beancount.run_bql_rows(workspace, _BQL, config) == (expected, None)
        assert loads.call_count == 3
        Beancount.invalidate_cache(workspace, config)
        assert Beancount.run_bql_rows(workspace, _BQL, config) == (expected, None)
        assert loads.call_count == 4


@pytest.mark.parametrize(
    "query",
    [
        "INSERT INTO postings VALUES (1)",
        "CREATE TABLE scratch (n int)",
        "SELECT 1; CREATE TABLE scratch (n int)",
        ".output private-marker",
        ".run private-marker",
        "PRINT",
        "not a query",
    ],
)
def test_rejects_non_read_commands_before_execution(query: str, ledger_workspace: Path) -> None:
    with patch.object(beanquery.Connection, "execute") as execute:
        rows, error = Beancount.run_bql_rows(str(ledger_workspace), query)
        assert not rows and error and "private-marker" not in error
        execute.assert_not_called()


def test_query_failure_does_not_reveal_private_details(ledger_workspace: Path) -> None:
    workspace = str(ledger_workspace)
    assert Beancount.run_bql_rows(workspace, "SELECT private_marker") == ([], "BQL query failed")
    (ledger_workspace / "data/main.beancount").write_text("private-marker")
    assert Beancount.run_bql_rows(workspace, _COUNT) == ([], "Ledger unavailable for queries")
