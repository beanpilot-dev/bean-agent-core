# Core performance checks

These scripts run from the Core checkout with `uv sync --locked --extra dev`.
The [BeanBench repository](https://github.com/beanpilot-dev/beanbench)
maintains the evaluation CLI, case definitions and scripted-provider tests.
Core builds and tests require no BeanBench checkout.

## Local measurements

- `measure_runtime_reads.py` measures BQL, source lookup, tools and runtime overhead on generated ledgers.
- `measure_bql_limits.py` checks resource limits on synthetic queries.
- `measure_preview.py` measures preparing a preview on a cold ledger.
- `summarize_chat_metrics.py` aggregates operational metrics from standard input.
- [Scoped code mode](scoped-code-mode.md) documents the isolated runtime experiments.

Keep the synthetic basic and multi-currency fixtures for snapshot measurements.
The investment fixture covers Core query and agent failure tests.

## Runtime overhead

From agent-core run `PYTHONPATH=src:. .venv/bin/python benchmark/measure_runtime_overhead.py`
with the synced development environment. The script uses the local test
provider to replay fixed responses for text, two dependent reads, parallel
reads and an approval. Each group includes a first trial (index zero) and 20
measured trials. For the old runtime follow the archive instructions in
`src/agent_core/tests/test_runtime_contract.py` and use the same script.
The interval covers orchestration and tools and excludes model network time.

## Snapshot regression check

From the agent-core root, run `BEANCOUNT_DISABLE_LOAD_CACHE=1 PYTHONPATH=src .venv/bin/python benchmark/measure_snapshot_reads.py`. Each synthetic ledger is copied twice. The command alternates execution order, compares every returned row with the installed CLI, checks one host load and reports aggregate times. It uses no model. See `test_snapshot_bql.py` for the concurrent and failure cases.
