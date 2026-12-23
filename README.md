# Agent Core

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat)](https://fastapi.tiangolo.com/)
[![Pydantic AI](https://img.shields.io/badge/Pydantic_AI-2.84.0-orange?style=flat)](https://ai.pydantic.dev/)
[![Beancount](https://img.shields.io/badge/Beancount-3.0-brightgreen?style=flat)](https://beancount.github.io/)
[![License: GPL 2.0](https://img.shields.io/badge/License-GPL%202.0-blue.svg)](./LICENSE)

**Stateless Beancount ledger agent — execution plane for personal finance AI.**

Agent Core is the open-source (GPL 2.0) execution plane of [BeanPilot](https://beanpilot.wbw1537.dev). It is a FastAPI HTTP server that receives per-request credentials and executes Beancount ledger operations (git clone, bean-check, LLM tool-calls, git push) in an ephemeral workspace. It holds no user state, no conversation history, and no database connections — it is purely an execution engine that returns results and destroys its workspace.

Agent Core can run standalone in **local mode** (your own machine, your own ledger, your own API key) or as a worker in **cloud mode** (receiving per-request tokens from an upstream dispatcher).

---

## Quick Start (Local Mode)

Run agent-core against a local Git repository — no cloud infrastructure needed.

### Prerequisites

- Python 3.11+
- `uv` (recommended) or `pip` + `venv`
- A local Git repository containing Beancount ledger files

### Setup

```bash
cd agent-core

# Install dependencies
uv sync

# Configure environment (copy and edit)
cp .env.example .env.local
```

Edit `.env.local`:

```env
AGENT_MODE=local
LOCAL_REPO_URL=/path/to/your/ledger/repo
OPENAI_MODEL=deepseek-chat
OPENAI_BASE_URL=https://api.deepseek.com
```

Supply the model key as `api_key` on each chat or title request.

### Run

```bash
uv run python -m agent_core.main --port 8000
```

Agent Core is now available at `http://localhost:8000`. Verify with:

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.2.0","beancount":"3.0.0"}
```

---

## Local Mode vs Cloud Mode

The two standard deployment modes use different repository credentials. Set `AGENT_MODE` at startup. The separate `demo` mode uses a disposable ledger and restricts tools.

| | **Local Mode** (`AGENT_MODE=local`) | **Cloud Mode** (`AGENT_MODE=cloud`) |
|---|---|---|
| **Credential source** | Startup config (`LOCAL_REPO_URL`) | Per-request OAuth token |
| **Repository selection** | `LOCAL_REPO_URL` only; request `repo_url` is ignored | Request payload `repo.url` (HTTPS only) |
| **Git authentication** | None (bare local repository or accept-push config) | `GIT_ASKPASS` helper with short-lived token |
| **Token TTL** | N/A | ~1 hour, scoped to a single repository |
| **Typical use case** | Self-hosted: single user, their own API key, their own repo | Multi-tenant: per-request tokens from upstream dispatcher |
| **Blast radius** | Local filesystem | Contained to one user's ledger repo; container is ephemeral |

### Which mode should I use?

- **Local mode:** You're running agent-core on your own machine, for yourself, with your own ledger and API key. No external services needed.
- **Cloud mode:** Agent-core runs as an ephemeral worker receiving per-request tokens. It never holds credentials or secrets between requests.

In local mode, the running agent-core process ignores the `repo` field in incoming API requests and always operates on `LOCAL_REPO_URL`. This prevents a malicious or misconfigured client from redirecting Git operations to an unintended repository.

---

## Single-loop chat workflow

This checkout contains the local Pydantic AI candidate. Production rollout remains pending. The build uses one conversation loop with no runtime switch. The optional compact lookup tools and Code Mode experiments are outside the default tool set.

```mermaid
flowchart TD
    Chat["POST /agent/chat"] --> Check["Prepare workspace and run preflight"]
    Check -->|clean or balance repair| Model["Pydantic AI agent"]
    Check -->|other failure| Fatal["Fatal event"]
    Model -->|read| Tools["Request-scoped services"]
    Tools --> Model
    Model -->|proposal| Prepare["Validate and seal preview"]
    Prepare -->|repairable input| Model
    Prepare -->|deferred| Verify["Verify and coordinate the full group"]
    Verify -->|valid| Preview["approval_required"]
    Preview --> Snapshot["history_snapshot"]
    Model -->|answer| Snapshot
    Preview -->|explicit user approval| Apply["POST /agent/actions/apply"]
```

1. The chat handler checks the isolated workspace before calling the model. A balance-only failure restricts the turn to account lookup and checkpoint repair.
2. `PersonalFinanceAgent.stream` builds a fresh agent with `Turn` dependencies. Its 18 ordinary tools cover analysis, attachment inspection and proposal preparation. Independent reads can run concurrently. Demo disables market prices and both attachment tools.
3. Each successful proposal stays on the host, keyed by tool call ID. The SDK pauses. The host matches requested proposals, prepared actions and deferred calls before coordinating a batch in model order. An incomplete group yields no partial approval.
4. The caller owns conversation history and pending actions. Only a separate apply request after explicit approval can publish a chat proposal. Apply runs deterministic validation, formatting and Git operations without resuming the model.

See [BeanBench](benchmark/README.md) for synthetic ledger checks and paired runtime comparisons.

---

## API Reference

All endpoints except `/health` accept per-request credentials. Agent-core holds no authentication state between requests.

| Method | Path | Response | Description |
|--------|------|----------|-------------|
| `GET` | `/health` | JSON | Liveness check with version info |
| `POST` | `/agent/chat` | **SSE** (text/event-stream) | Chat runs preflight, model and tools. Writes require separate approval and apply. Streams `data:` chunks ending with `[DONE]`. |
| `POST` | `/agent/actions/apply` | JSON | Verify and apply a previously approved pending action |
| `POST` | `/agent/stats` | JSON | Per-account spending totals scoped by conversation tag (BQL-backed) |
| `POST` | `/agent/accounts` | JSON | Valid account prefixes discovered from the ledger |
| `POST` | `/agent/conversation-title` | JSON | Lightweight LLM title generation for a new conversation |
| `POST` | `/agent/onboarding/discover` | JSON | Inspect a repository to determine what setup steps are needed (deterministic, no LLM) |
| `POST` | `/agent/onboarding/setup/preview` | JSON | Preview repository setup changes (initialize ledger or install sidecar include) |
| `POST` | `/agent/onboarding/setup/confirm` | JSON | Apply approved repository setup changes |
| `POST` | `/agent/run` | **SSE** | **Deprecated** — internally forwards to `/agent/chat` |

### SSE chunk format (`/agent/chat`)

A successful stream ends in a `history_snapshot` containing the run ID, conversation messages and usage, followed by `data: [DONE]`. The host retains the sealed pending action from each `approval_required` event. A proposal can have an empty final assistant message. Use the snapshot for the final reply and treat earlier text as provisional. A `fatal` event terminates a failed turn. Never infer success from EOF or an older answer.

### Request shape (`POST /agent/chat`)

```json
{
  "repo": {
    "url": "https://github.com/user/ledger.git",
    "token": "ghs_xxxxxxxxxxxx"
  },
  "user_id": "usr_abc",
  "api_key": "sk-...",
  "model": "deepseek-chat",
  "query": "Record lunch, 85 CNY at Din Tai Fung",
  "conversation": {
    "id": "conv_abc",
    "tag": "conv_shanghai_trip",
    "account_whitelist": ["Expenses:Food:Dining"]
  },
  "messages": [{"role": "user", "content": "..."}],
  "ledger": {
    "entry_path": "data/main.beancount",
    "sidecar_main_path": "data/agent_inc/main.beancount",
    "sidecar_write_dir": "data/agent_inc"
  }
}
```

In local mode, `repo.url` and `repo.token` are ignored — agent-core always operates on `LOCAL_REPO_URL`.

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `AGENT_MODE` | **Yes** | — | `local` or `cloud` |
| `LOCAL_REPO_URL` | Local only | — | Path to local Git repository (required when `AGENT_MODE=local`) |
| `AGENT_HOST` | No | `0.0.0.0` | Server bind address |
| `AGENT_PORT` | No | `8000` | Server bind port |
| `OPENAI_API_KEY` | Legacy route only | — | The deprecated `/agent/run` reads this key. Chat and title requests supply `api_key` directly. |
| `OPENAI_MODEL` | No | `gpt-4o` | Default LLM model name (overridable per-request) |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `WORKSPACE_TTL_SECONDS` | No | `900` | Clone cache TTL in seconds. `0` = no caching (fresh clone every request). `-1` = unlimited TTL (self-hosted). Recommended: `86400` (24h) for local mode, `900` (15m) for cloud mode. |
| `LANGFUSE_ENABLED` | No | `false` | Enable Langfuse LLM observability tracing |
| `LANGFUSE_HOST` | No | — | Langfuse host URL |
| `LANGFUSE_PUBLIC_KEY` | No | — | Langfuse public key |
| `LANGFUSE_SECRET_KEY` | No | — | Langfuse secret key |

---

## Docker

### Build

```bash
docker build -t agent-core .
```

### Run (cloud mode)

```bash
docker run -d \
  --name agent-core \
  -p 8000:8000 \
  -e AGENT_MODE=cloud \
  -e WORKSPACE_TTL_SECONDS=900 \
  agent-core
```

### Run (local mode, standalone)

```bash
docker run -d \
  --name agent-core \
  -p 8000:8000 \
  -e AGENT_MODE=local \
  -e LOCAL_REPO_URL=/data/ledger \
  -e OPENAI_MODEL=deepseek-chat \
  -e WORKSPACE_TTL_SECONDS=86400 \
  -v /home/user/my-ledger:/data/ledger:rw \
  agent-core
```

### Docker Compose

A `deploy/compose.yml` template is available in the BeanPilot monorepo. Agent-core runs as the `agent-core` service, configured via `secrets.agent.*.env` and exposed on an internal network port 8000.

---

## Development

```bash
cd agent-core

# Install with dev dependencies
uv sync --locked --extra dev

# Lint
uv run ruff check src/

# Run tests
uv run pytest src/agent_core/tests/ -v
```

### Architecture

Agent-core follows a **Deterministic-First** layered architecture:

```
API Layer (main.py)
  └── Pydantic validation, ContextVar lifecycle, SSE/JSON responses

Service Layer (services/)
  └── Deterministic: Git clone, bean-check, preflight, business logic

Agent Layer (agent.py, provider.py)
  └── Pydantic AI event loop and request-scoped model factory

Tool Layer (workflow/)
  └── Typed adapters delegate to injected services through RunContext[Turn]
```

The service prepares the workspace and runs preflight before the first model call. It checks proposals again during preparation and approved apply.

### Python API migration

The direct confirmation modules under `agent_core.ledger` have been retired. Use `services.queries.LedgerQueryService` for reads, `services.mutations.preparation.MutationPreparationService` for drafts and `services.mutations.application.PendingActionApplicationService` for approved actions. The `workflow` package exports `MODEL_TOOLS` and `Turn`. Import individual adapters from `workflow.analysis`, `workflow.attachments` or `workflow.proposals`. Title generation lives in `provider.py` and uses a separate tool-free request.

### Key invariants

- Never writes outside `data/agent_inc/` in the ledger repo
- Two-phase commit: every write has separate `preview` and `confirm` phases
- `bean-check` after every write; auto-revert on failure
- Fail closed on formatter errors and revalidate rewritten files before publication
- Token never stored to disk; passed through `GIT_ASKPASS` helper script
- Request workspace cleaned after each operation. A disposable clone cache may survive within its TTL.

---

## License

Agent Core is free software licensed under the GNU General Public License v2.0. See [LICENSE](./LICENSE) for the full text.

The SaaS backend and frontend are proprietary — only agent-core is open source.
