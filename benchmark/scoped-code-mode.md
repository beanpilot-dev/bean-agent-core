# Scoped read comparison

**Decision for Harness 1.0.0 with Pydantic AI 2.84.0** — keep Code Mode disabled.
The benchmark observed 16,501 bytes of UTF-8 stdout already in memory when the
public tool hook rejected a 16 KiB result. Harness uses a fixed 10 MiB print
collector per feed. Its public resource limits cover time, memory, suspensions
and recursion. The wrapper can filter a response before the next model call,
but cannot bound stdout at the point of collection to the required run budget.
Revisit after a supported pre-allocation output limit is available.

From agent-core, run the offline suite in an isolated environment with no provider credentials.

```sh
UV_PROJECT_ENVIRONMENT="$(mktemp -d)/.venv" uv run --locked --extra dev \
  --with 'pydantic-ai-harness[codemode]==1.0.0' \
  python -m pytest -q benchmark/test_scoped_code_mode.py
```

The 16 tests use the synthetic ledger fixture, a scripted model and intercepted
HTTP. Only the compact lookup and count functions can run inside the sandbox.
Tests cover denied calls, ambiguous accounts, state isolation, competing
attempts, cancellation, timeouts in the queue and in a worker, byte limits,
SDK metadata and the next serialized request. The probe caps a snippet at 12
calls, 10 seconds including host work and 128 MiB. One run allows 32 attempts,
four concurrent reads, 30 seconds of code work and a 45-second request timer.
Worker cleanup waits for dispatched operations.

| Scripted dependent lookup | Model requests | Host reads |
| --- | ---: | ---: |
| Original graph with full queries | 3 | 2 |
| Original graph with compact projections | 3 | 2 |
| Native SDK with compact projections | 3 | 2 |
| Fixed lookup and count composed on the host | 2 | 2 |
| Code Mode | 2 | 2 |

The first two rows are replayed using the pinned archive instructions in
`src/agent_core/tests/test_runtime_contract.py`. The fixed composition and
sandbox save the same round for this particular dependency. For independent
reads ordinary tools already fit into two requests, so a program adds tokens
without reducing rounds. No live provider or self-selection trial was run for
Code Mode because the output limit failed. These counts imply no latency or
cost estimate. The probe and Harness stay outside the production runtime.
