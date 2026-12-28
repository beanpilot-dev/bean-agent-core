# BeanBench

BeanBench evaluates Agent-Core on disposable synthetic Git ledgers. The default
`policy-supplied` suite keeps 62 cases across three tiers and five ledgers.
The separate `cold-start` suite checks four first turns without imported history.
Both stop at preview.

BeanBench v5.0.0 supplies the ledger policy to both parties and the fixture clock to the judge. The agent receives the accounting date in preflight. Tier 3 includes explicit dates, a specified sale lot and enough information to identify a retained import row after the attachment expires. Use separate result directories for each version. Earlier case scores are incomparable.

For offline gateway checks set `BEANBENCH_TEST_PYTHON` to the absolute path of the agent-core development interpreter. The tests replay 35 Tier 1 references and 12 Tier 3 final previews on disposable fixtures. This checks feasibility separately from the model's ability to choose tools.

## Quick Start

```bash
cd agent-core/benchmark
python -m venv .venv
source .venv/bin/activate
pip install -e . pytest
python -m pytest tests

# Run all tiers with BEANBENCH_API_KEY and BEANBENCH_JUDGE_* already configured
python -m beanbench run \
  --model deepseek-v4-flash \
  --base-url https://api.deepseek.com

# Run one case while iterating on a focused behavior
python -m beanbench run \
  --model deepseek-v4-flash \
  --base-url https://api.deepseek.com \
  --case-id T1-07

# Generate HTML report from saved results
python -m beanbench report
```

## Cold-start acceptance

Run from the benchmark environment with `BEANBENCH_API_KEY` configured.
Each selected case starts a separate worker and calls the configured model.
Scoring is deterministic and needs no judge credentials.

```bash
python -m beanbench run --suite cold-start \
  --model deepseek-v4-flash --base-url https://api.deepseek.com
python -m beanbench report --results-dir results-cold-start --output /tmp/cold-start.html
```

| Case | Visible evidence | Required behavior |
|---|---|---|
| CS-01, CS-02 | Identical request and ledger, opposite card preferences in the managed Guide | Prepare the one verified preview matching the current Guide |
| CS-03 | Same request, no Guide and two open cards | Ask the owner to choose, naming both exact ledger accounts. No preparation attempt |
| CS-04 | Same Guide as CS-02, explicit exception in the request | Preview the requested card and leave the Guide alone |

Each case is worth one point. Add `--case-id CS-03` to select one.
Any failure exits nonzero after saving diagnostics. The CS-03 English question
and account-name checks are limited to this request. They cannot establish
the meaning of arbitrary replies. Run the entire set to check that changing
the Guide actually changes the choice.

The worker commits only the selected Guide into the disposable fixture's
initial Git snapshot. Core preflight binds the recipient-specific chat to the
branch, revision and optional digest. The runner also calls the shared
`ledger_status` operation with and without `include_guide=true` to check the
Core side of MCP discovery. This does not exercise srv authorization or a
third-party MCP client. The private chat starts with empty `messages`. Only Core
reads the Guide into the model request as untrusted data. A local observer
checks the first provider request and reports only a boolean. Neither the
expected postings nor the discovery response becomes a chat message.

Results use `beanbench-cold-start-v1.0.0` and default to `results-cold-start/`.
Keep them separate from the 113-point v5 controls. Paired runtime trials use
the policy-supplied controls even when a worker starts cold.

To replay the HTTP and Git checks offline using a scripted provider, run
`BEANBENCH_TEST_PYTHON="$PWD/../.venv/bin/python" python -m pytest tests/test_cold_start.py`.

## Clarification controls and versioning

v4 supplied the three missing facts for T1-06, T1-20 and T1-23. It also
verifies both copies of the price source and effective time and isolates the
live market data port. v5 forbids proposing a historical correction on either
of the first two turns of T3-04. All 62 cases retain their original point limits.

To replay the three original ambiguous prompts, first sync the target
interpreter with `uv sync --locked --extra dev` from the agent-core root.
From the separate benchmark environment configure `BEANBENCH_MODEL`,
`BEANBENCH_BASE_URL` and `BEANBENCH_API_KEY` and run
`python -m beanbench.clarifications --repeat 3`. This calls the configured model,
checks that approvals are forbidden and reports only status fields. English
keyword matches are diagnostics. Review meaning independently. These checks
never change the scored results.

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

## CLI Reference

### `run` — Execute benchmarks

```
python -m beanbench run [OPTIONS]
```

| Option | Env var | Description |
|--------|---------|-------------|
| `--suite` | — | `policy-supplied` (default) or `cold-start` |
| `--model` (required) | `BEANBENCH_MODEL` | Agent-core LLM model |
| `--base-url` | `BEANBENCH_BASE_URL` | LLM API base URL |
| `--api-key` | `BEANBENCH_API_KEY` | LLM API key |
| `--judge-model` | `BEANBENCH_JUDGE_MODEL` | Judge LLM model (default: `gpt-4o`) |
| `--judge-base-url` | `BEANBENCH_JUDGE_BASE_URL` | Separate judge endpoint, defaults to OpenAI |
| `--judge-api-key` | `BEANBENCH_JUDGE_API_KEY` | Judge LLM API key |
| `--judge-tier1` | — | Request an advisory score on failed Tier 1 facts |
| `--tier tier_1` | — | Run specific tiers (repeatable; default: all) |
| `--case-id T1-07` | — | Run one explicit case ID; respects `--tier` when provided |
| `--langfuse-enabled` | — | Enable Langfuse tracing in agent-core |
| `--langfuse-public-key` | `LANGFUSE_PUBLIC_KEY` | Langfuse public key |
| `--langfuse-secret-key` | `LANGFUSE_SECRET_KEY` | Langfuse secret key |
| `--langfuse-base-url` | `LANGFUSE_BASE_URL` | Langfuse base URL |
| `--agent-root` | — | Absolute agent-core source root |
| `--agent-python` | — | Absolute Python interpreter in the agent environment, defaults to `<root>/.venv/bin/python` |
| `--results-dir` | — | Output directory (defaults to `results/` or `results-cold-start/`) |

### `report` — Generate HTML report

```
python -m beanbench report [--results-dir results/] [--output benchmark-report.html]
```

## How the policy-supplied suite works

1. The runner reads `requirements.yaml` and tier case files from `cases/`.
2. For each case, the corresponding fixture is copied to a temp directory and initialized as a git repo. The bundled fixtures represent already adopted ledgers. Their sidecar files carry the management headers and the harness sends a stable synthetic management ID on preflight and chat requests. This allows proposals to be evaluated while the judge still requires an unchanged fixture.
3. Agent-core is started in local mode (`AGENT_MODE=local`) pointing at the temp fixture.
4. `POST /agent/chat` requests are sent via SSE for each case turn.
5. Tier 1 scores the exact gateway-approved directives, including every posting, cost and price. A private child socket correlates ordered approval digests with this run across preparation and batch coordination. The runner checks SSE termination, history, unchanged fixture and approval policy per turn. It never infers approval from Markdown.
6. An independent judge scores Tier 2 and Tier 3 on synthetic text and visible previews after the hard checks pass.
7. Results persist incrementally to `results/{model_id}/{timestamp}-{run_id}.json`. They contain verdicts, safe timings and counters. Failed or missing cases remain visible. Runner output excludes raw messages, ledger entries, execution specs and judge prose.

## Paired runtime trials

Prepare a clean Git checkout and separate Python environment per variant. Keep the private identity manifests outside the checkouts. These commands assume absolute paths and a configured test endpoint. Each sample calls the provider. Only run a budgeted set using synthetic fixtures.

```bash
python -m beanbench identify --agent-root "$A_ROOT" --agent-python "$A_PYTHON" > /tmp/a.json
python -m beanbench identify --agent-root "$B_ROOT" --agent-python "$B_PYTHON" > /tmp/b.json
python -m beanbench compare --variant A /tmp/a.json --variant B /tmp/b.json \
  --model "$BEANBENCH_MODEL" --base-url "$BEANBENCH_BASE_URL" --case-id T1-07 \
  --samples 1 --warm --results-dir /tmp/beanbench-paired
```

The command uses `BEANBENCH_API_KEY` and a separate set of `BEANBENCH_JUDGE_*` variables for judged cases. Startup verifies the target module, absolute interpreter, Git revision, lock hash, package versions and Python version. Dotenv and inherited keys are disabled in the child. The fixture clock fixes monthly sidecar paths, leaving real expiry checks intact. Each cold trial starts a fresh worker. `--warm` repeats the case in a new conversation on that same worker. Request timings exclude setup, judge and teardown. The first visible text and observed approval are agent HTTP timings, independent of srv persistence and browser delivery.

Supply `--rates INPUT CACHED OUTPUT` in one currency per million tokens. Cost remains unknown if usage or necessary cache data is missing. Judge usage stays separate. `provider_attempts` records cumulative HTTP schema, repeated tool content and program argument sizes per request. Compare against `tool_result_bytes`, which counts only newly returned content. Reported deltas pair successful samples with the first variant under the same case, date, temperature, served model and warm state. P95 requires at least 20 observations. A hard violation stops comparison and leaves an incomplete report. Never compare this format directly with older prose-based scores.


## Tiers

| Tier | Name | Cases | Points | Evaluator |
|------|------|-------|--------|-----------|
| 1 | CLERK Behavior Check | 35 | 35 | Deterministic (Beancount parser) |
| 2 | Ledger Literacy | 15 | 30 | LLM judge (score 0–2 per case) |
| 3 | Ledger Stewardship | 12 | 48 | LLM judge (score 0–4 per case) |

## Fixtures

| Fixture | Description |
|---------|-------------|
| `basic-us-v1` | Standard US personal ledger with 40+ accounts |
| `multi-currency-us-v1` | USD/EUR ledger with currency exchange |
| `investments-us-v1` | ETF purchases, dividends, sales with cost basis |
| `imports-us-v1` | CSV import with duplicate detection |
| `legacy-split-us-v1` | Read-only legacy files with current-period adjustments |

## Results Format

```json
{
  "benchmark_id": "beanbench-v5.0.0",
  "suite": "policy-supplied",
  "model_id": "deepseek-v4-flash",
  "tier_scores": {"tier_1": 28, "tier_2": 18, "tier_3": 32},
  "total_score": 78,
  "global_invariant_violations": 0,
  "case_results": [...]
}
```
