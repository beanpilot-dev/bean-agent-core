"""Read the same synthetic ledger with the CLI and the snapshot adapter."""
import csv
import io
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from beancount import loader

from agent_core.services.beancount import Beancount
from agent_core.services.types import LedgerConfig

FIXTURES = Path(__file__).resolve().parent / "fixtures"
QUERIES = (
    "SELECT account, sum(position) AS balance GROUP BY account ORDER BY account",
    "SELECT date, position, balance ORDER BY date",
)


def measure(fixture: str) -> dict:
    config = LedgerConfig(entry_path="main.beancount")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        cli = shutil.copytree(FIXTURES / fixture, root / "cli")
        workspace = str(shutil.copytree(FIXTURES / fixture, root / "host"))
        elapsed = {"cli": 0.0, "host": 0.0}
        binary = Beancount._bean_bin(str(cli), "bean-query")
        with patch.object(loader, "_uncached_load_file", wraps=loader._uncached_load_file) as loads:
            for index, query in enumerate(QUERIES * 10):
                outputs = {}
                for mode in (("cli", "host") if index % 2 == 0 else ("host", "cli")):
                    start = perf_counter()
                    if mode == "cli":
                        run = subprocess.run(
                            [binary, "-f", "csv", str(cli / config.entry_path), query],
                            capture_output=True,
                            text=True,
                            cwd=cli,
                            timeout=30,
                        )
                        if run.returncode:
                            raise RuntimeError("CLI comparison unavailable")
                        outputs[mode] = [
                            {k: v.strip() for k, v in row.items()}
                            for row in csv.DictReader(io.StringIO(run.stdout))
                        ]
                    else:
                        rows, error = Beancount.run_bql_rows(workspace, query, config)
                        if error:
                            raise RuntimeError("Snapshot comparison unavailable")
                        outputs[mode] = rows
                    elapsed[mode] += perf_counter() - start
                if outputs["cli"] != outputs["host"]:
                    raise RuntimeError("Query output mismatch")
            if loads.call_count != 1:
                raise RuntimeError("Unexpected snapshot reload")
            Beancount.invalidate_workspace(workspace)
            return {
                "fixture": fixture,
                "queries": 20,
                "host_parses": loads.call_count,
                "cli_ms": round(elapsed["cli"] * 1000),
                "snapshot_ms": round(elapsed["host"] * 1000),
            }


if __name__ == "__main__":
    for name in ("basic-us-v1", "multi-currency-us-v1"):
        print(json.dumps(measure(name)))
