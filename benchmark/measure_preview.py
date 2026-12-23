"""Measure synthetic bulk approval preparation in a disposable workspace.

Run from agent-core with BEANCOUNT_DISABLE_LOAD_CACHE=1 PYTHONPATH=src
and the project interpreter. Supply the same environment to the baseline.
"""

import os
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from agent_core.services.beancount import Beancount
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.mutations.preparation import MutationPreparationService


def benchmark(n: int) -> None:
    with TemporaryDirectory() as d:
        p = Path(d) / "data"
        (p / "agent_inc").mkdir(parents=True)
        (p / "main.beancount").write_text(
            "2000-01-01 open Assets:Test USD\n"
            "2000-01-01 open Expenses:Test USD\n"
            'include "agent_inc/main.beancount"\ninclude "history.beancount"\n'
        )
        target = Path(d) / sidecar_target_file()
        (p / "agent_inc/main.beancount").write_text('include "' + target.name + '"\n')
        target.touch()

        def tx(i: int) -> str:
            return (
                f'{date.today() - timedelta(days=i // 4)} * "Test" "synthetic {i}" #test\n'
                "  Expenses:Test  1.00 USD\n  Assets:Test  -1.00 USD\n\n"
            )

        (p / "history.beancount").write_text("".join(tx(i) for i in reversed(range(n))))
        with (p / "main.beancount").open("a") as h:
            for i in range(6):
                h.write(f"2000-01-01 open Expenses:More{i} USD\n")
        for k in (2, 8):
            txs = "".join(
                tx(i)
                .replace("synthetic", "fresh")
                .replace("Expenses:Test", f"Expenses:More{i - 1}" if i else "Expenses:Test")
                for i in range(k - 1)
            )

            times = []
            expected = None
            for _ in range(3):
                Beancount.invalidate_workspace(d)
                now = perf_counter()
                draft = MutationPreparationService().prepare_bulk(d, txs, "test")
                times.append(round((perf_counter() - now) * 1000, 1))
                assert draft.status == "PENDING_ACTION"
                if expected is None:
                    expected = draft.execution_spec
                assert draft.execution_spec == expected
            print(n, k, "ms", times, "median", median(times), flush=True)
        Beancount.invalidate_workspace(d)


if __name__ == "__main__":
    if os.getenv("BEANCOUNT_DISABLE_LOAD_CACHE") != "1":
        raise SystemExit("Set BEANCOUNT_DISABLE_LOAD_CACHE=1 for comparable cold runs.")
    benchmark(1000)
    benchmark(10000)
