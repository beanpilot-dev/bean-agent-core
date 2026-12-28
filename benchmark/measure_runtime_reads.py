"""Synthetic, local measurements for Core. No real ledger, credentials or model.

From agent-core:
    PYTHONPATH=src .venv/bin/python benchmark/measure_runtime_reads.py \
        --mode tool --transactions 12000 30000 60000 120000
Use the same script and interpreter on both trees. Run each size in a
separate process for comparable peak resident memory.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import platform
import resource
import subprocess
import tempfile
from datetime import date
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import beanquery

from agent_core.services import bql
from agent_core.services.account_lifecycle import inspect_account_close
from agent_core.services.beancount import Beancount
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.ledger_tools.analysis import inventory
from agent_core.services.ledger_tools.catalog import Inventory
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.mutations.applier import MutationApplier
from agent_core.services.mutations.plans import MutationOperation, MutationPlan
from agent_core.services.operations.blocking import run_blocking
from agent_core.services.operations.lifecycle import RequestWorkspaceLifecycle
from agent_core.services.plugin_policy import enforce_plugin_policy
from agent_core.services.preflight import PreflightService
from agent_core.services.runtime import PrivateLedgerRuntime, RuntimeExecuteRequest
from agent_core.services.runtime_protocol import RuntimeProtocolError
from agent_core.services.transaction_index import TransactionIndex
from agent_core.services.types import LedgerConfig
from agent_core.services.workspace import CachedWorkspaceManager, LocalGitService

_COUNT = "SELECT count(*) AS n FROM #postings"
_GROUP = "SELECT account, count(*) AS n GROUP BY account"
_MONTHS = 120


def fixture(root: Path, count: int, single: bool, many_accounts: bool = False) -> None:
    data = root / "data"
    folder = data / "agent_inc"
    folder.mkdir(parents=True)
    (data / "main.beancount").write_text(
        'option "operating_currency" "USD"\n'
        "2001-01-01 open Assets:Cash USD\n2001-01-01 open Expenses:Food USD\n"
        'include "agent_inc/main.beancount"\n'
    )
    today = date.today()
    per_month = count // _MONTHS
    with (
        (folder / "main.beancount").open("w") as includes,
        (data / "main.beancount").open("a") as entry,
    ):
        for i in range(_MONTHS):
            account = "Expenses:Food"
            if many_accounts:
                account += f":Type{i}"
                entry.write(f"2001-01-01 open {account} USD\n")
            year, month = divmod(today.year * 12 + today.month - _MONTHS + i, 12)
            prefix = f"{year:04d}-{month + 1:02d}"
            filename = f"{today:%Y-%m}.beancount" if single else f"{prefix}.beancount"
            if i == 0 or not single:
                includes.write(f'include "{filename}"\n')
            with (folder / filename).open("a") as part:
                for j in range(per_month):
                    day = 1 + j * 28 // per_month
                    part.write(
                        f'{prefix}-{day:02d} * "S{i * per_month + j:06d}"\n'
                        f"  Assets:Cash    -1 USD\n  {account}   1 USD\n\n"
                    )


def elapsed(start: float) -> float:
    return round((perf_counter() - start) * 1000, 2)


def measured(report, key, task):
    start = perf_counter()
    try:
        return task()
    finally:
        report[key + "_ms"] = elapsed(start)


def check(answer, n: int, statement: str) -> str:
    if answer.get("status") != "ok":
        return answer["error"]["code"]
    counts = [int(row["n"]) for row in answer["rows"]]
    if counts != ([n, n] if statement == _GROUP else [2 * n]):
        raise RuntimeError("Incorrect result")
    return "ok"


def series(report, query, rounds):
    status = measured(report, "first", lambda: query(_COUNT))
    report["status"] = status
    if status != "ok":
        return
    times = []
    for _ in range(rounds):
        start = perf_counter()
        status = query(_COUNT)
        times.append(elapsed(start))
        if status != "ok":
            report["status"] = status
            return
    report["repeat_ms"] = times
    report["median_ms"] = median(times)
    report["group_status"] = measured(report, "group", lambda: query(_GROUP))


def tool(root, n, rounds, report, burst):
    workspace = str(root)
    measured(report, "policy", lambda: enforce_plugin_policy(workspace))
    preflight = measured(report, "preflight", lambda: PreflightService.validate(workspace))
    if preflight.status != "CLEAN":
        raise RuntimeError("Invalid fixture")
    parsed = Beancount.parsed_ledger(workspace)
    session = LedgerSession(workspace, LedgerConfig(), "a" * 40, "main", guide_access=False)

    def direct():
        connection = beanquery.connect(
            "beancount:", entries=list(parsed.entries), options=dict(parsed.options), errors=[]
        )
        try:
            if int(connection.execute(_COUNT).fetchone()[0]) != n * 2:
                raise RuntimeError("Incorrect native count")
        finally:
            connection.close()

    def query(statement):
        try:
            return check(session.invoke("ledger_query", {"bql": statement}), n, statement)
        except RuntimeProtocolError as exc:
            return exc.code

    async def batch():
        return await asyncio.gather(*(run_blocking(query, _COUNT) for _ in range(burst)))

    measured(report, "native", direct)
    if burst:
        report["burst"] = burst
        for label in ("first", "repeat"):
            results = measured(report, label, lambda: asyncio.run(batch()))
            report[label + "_ok"] = results.count("ok")
    else:
        series(report, query, rounds)


def private(root, n, rounds, report):
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, check=True, text=True
        ).stdout.strip()

    git("init", "-q", "--initial-branch=main")
    git("add", "data")
    git("-c", "user.name=Local", "-c", "user.email=local@example.invalid", "commit", "-qm", "seed")
    revision = git("rev-parse", "HEAD")
    local = LocalGitService(str(root))
    manager = CachedWorkspaceManager(local, ttl_seconds=900, read_freshness_seconds=30)
    manager.CACHE_ROOT = str(root.parent / "cache")
    runtime = PrivateLedgerRuntime(
        RequestWorkspaceLifecycle(
            manager, local, lambda prefix: tempfile.mkdtemp(prefix=prefix, dir=root.parent)
        )
    )

    def query(statement):
        arguments = {"bql": statement}
        if statement == _GROUP:
            arguments["expected_head_sha"] = revision
        request = RuntimeExecuteRequest.model_validate(
            dict(
                operation="ledger_query",
                user_id="synthetic",
                execution_id="synthetic",
                repo=dict(url="https://example.invalid/synthetic", token="dummy"),
                branch="main",
                arguments=arguments,
            )
        )
        try:
            answer = asyncio.run(runtime.execute(request))
        except RuntimeProtocolError as exc:
            return exc.code
        status = check(answer, n, statement)
        if status == "ok" and answer["head_sha"] != revision:
            raise RuntimeError("Incorrect revision")
        return status

    try:
        series(report, query, rounds)
    finally:
        manager.close()


def facts(root, n, report):
    workspace = str(root)
    parsed = measured(report, "load", lambda: Beancount.parsed_ledger(workspace))
    assert not parsed.errors

    def sparse():
        for i in range(0, _MONTHS, 5):
            result = inventory(parsed, Inventory(account=f"Expenses:Food:Type{i}"))
            assert int(result["units"]["USD"]) == n // _MONTHS

    for label in ("first", "repeat"):
        result = measured(
            report,
            label + "_summary",
            lambda: PreflightService.validate(workspace, as_of=date.today()),
        )
        assert result.status == "CLEAN" and result.flow_summary and result.balance_snapshot
    for label in ("first", "repeat"):
        measured(report, label + "_sparse", sparse)
        dense = measured(
            report, label + "_dense", lambda: inventory(parsed, Inventory(account="Assets:Cash"))
        )
        assert int(dense["units"]["USD"]) == -n
        closing = measured(
            report,
            label + "_close",
            lambda: inspect_account_close(workspace, "Assets:Cash", date.max),
        )
        assert closing and not closing.future_postings and closing.inventory


def sources(root, n, single, report):
    workspace = str(root)
    config = LedgerConfig()
    session = LedgerSession(workspace, config, "a" * 40, "main", guide_access=False)
    assert (
        measured(report, "preflight", lambda: PreflightService.validate(workspace)).status
        == "CLEAN"
    )

    def page(offset=0):
        reply = session.invoke(
            "ledger_directives", dict(offset=offset, limit=1, kind="transaction")
        )
        assert reply["total"] == n
        return reply["rows"][0]["ref"]

    ref = measured(report, "first", page)
    assert ref != measured(report, "next", lambda: page(n // 2))
    item = measured(report, "detail", lambda: session.invoke("ledger_get_directive", {"ref": ref}))[
        "entry"
    ]
    assert item["editable"] and item["ref"] == ref and len(item["postings"]) == 2
    if not single:
        return
    for label in ("first", "repeat"):
        index = measured(report, label + "_index", lambda: TransactionIndex.build(workspace))
        assert len(index.transactions) == n
    # Exercise only the file applier against disposable input. No proposal or Git publication.
    target = sidecar_target_file(config)
    path = root / target
    lines = path.read_text().splitlines(keepends=True)
    ops = []
    for row in reversed(range(0, n, n // 120)):
        line = 4 * row
        ops.append(
            MutationOperation(
                kind="replace",
                target_file=target,
                target_start_line=line + 1,
                old_text=lines[line],
                text=lines[line].replace("S", "T"),
            )
        )
    ops.extend(
        MutationOperation(kind="append", text='2026-01-01 note Assets:Cash "Test"')
        for _ in range(8)
    )
    plan = MutationPlan(tuple(ops), "summary", "hint")
    changed = measured(report, "apply", lambda: MutationApplier().apply(workspace, plan, config))
    assert changed == (target,)
    result = path.read_bytes()
    assert result.count(b'"T') == 128 and result.count(b"note") == 8
    report["synthetic_output_sha256"] = hashlib.sha256(result).hexdigest()


def main():
    if not __debug__:
        raise SystemExit("Run without -O so result and consistency checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", type=int, nargs="+", default=[12_000])
    parser.add_argument("--mode", choices=["tool", "private", "facts", "sources"], default="tool")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--burst", type=int, default=0)
    parser.add_argument("--single", action="store_true", help="use one monthly file")
    args = parser.parse_args()
    if args.rounds < 1 or args.burst < 0 or (args.burst and args.mode != "tool"):
        parser.error("Use positive rounds and a nonnegative tool-only burst")
    logging.disable(logging.CRITICAL)
    for n in args.transactions:
        if n <= 0 or n % _MONTHS:
            parser.error("Use positive multiples of 120 transactions")
        info = dict(
            transactions=n,
            mode=args.mode,
            months=1 if args.single else _MONTHS,
            beancount=version("beancount"),
            beanquery=version("beanquery"),
            python=platform.python_version(),
        )
        with tempfile.TemporaryDirectory() as work:
            root = Path(work) / "seed"
            fixture(root, n, args.single, many_accounts=args.mode == "facts")
            try:
                if args.mode == "tool":
                    tool(root, n, args.rounds, info, args.burst)
                elif args.mode == "facts":
                    facts(root, n, info)
                elif args.mode == "sources":
                    sources(root, n, args.single, info)
                else:
                    private(root, n, args.rounds, info)
            finally:
                Beancount.invalidate_workspace(str(root))
                bql._shutdown()
        info["parent_peak_rss"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
