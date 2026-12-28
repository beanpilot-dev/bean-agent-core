"""Synthetic BQL resource measurements, using only counts and byte sizes."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_core.services import bql
from agent_core.services.beancount import Beancount
from agent_core.services.queries import LedgerQueryService
from agent_core.workflow.read_results import bql_result


class ResourceReport(logging.Handler):
    def emit(self, record):
        self.elapsed, self.peak, self.hit, self.snapshot_bytes = record.args


def main():
    with TemporaryDirectory() as workspace:
        source = Path(workspace) / "data" / "main.beancount"
        source.parent.mkdir()
        with source.open("w") as ledger:
            ledger.write("2020-01-01 open Assets:Cash\n2020-01-01 open Expenses:Food\n")
            for index in range(2500):
                ledger.write(
                    f'2026-01-01 * "fixture {index}"\n'
                    "  Assets:Cash  -1 CNY\n  Expenses:Food  1 CNY\n"
                )
        assert not Beancount.parsed_ledger(workspace).errors
        report = ResourceReport()
        bql.logger.setLevel(logging.INFO)
        bql.logger.addHandler(report)
        for case, query in (
            ("aggregate_cold", "SELECT count(*) AS n"),
            ("aggregate_warm", "SELECT count(*) AS n"),
            ("high_cardinality", "SELECT narration"),
            ("wide_csv", 'SELECT "' + "x" * 5000 + '" AS wide LIMIT 200'),
            ("wide_model", 'SELECT "' + "界" * 500 + '" AS wide LIMIT 50'),
        ):
            output = bql_result(LedgerQueryService.query_bql(workspace, query))
            visible = json.dumps(output, ensure_ascii=False, separators=(",", ":"))
            print(
                json.dumps(
                    dict(
                        case=case,
                        status=output["status"],
                        worker_ms=report.elapsed,
                        snapshot_hit=report.hit,
                        snapshot_bytes=report.snapshot_bytes,
                        process_peak_rss_kib=report.peak,
                        visible_bytes=len(visible.encode()),
                    )
                )
            )
        Beancount.invalidate_workspace(workspace)


if __name__ == "__main__":
    main()
