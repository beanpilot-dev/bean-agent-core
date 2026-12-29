<p align="center">
  <a href="https://beanpilot.wbw1537.dev">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/brand/beanpilot-white.svg">
      <img src="docs/brand/beanpilot.svg" alt="BeanPilot" width="360">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://beanpilot.wbw1537.dev/demo/">Try the demo</a> ·
  <a href="https://beanpilot.wbw1537.dev/guide">Guide</a> ·
  <a href="https://beanpilot.wbw1537.dev/security">Security</a>
</p>

# BeanPilot Agent Core

Agent Core is the open-source engine behind [BeanPilot](https://beanpilot.wbw1537.dev). Ask how much you spent on groceries last month, or describe a purchase and review the double-entry transaction before it goes into Git.

The Python service uses FastAPI and Pydantic AI to query Beancount ledgers and prepare changes. Your application keeps the conversation history, presents the preview and requests approval. Agent Core checks each approved change against the ledger, formats the files and publishes the commit.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat)](https://fastapi.tiangolo.com/)
[![Pydantic AI](https://img.shields.io/badge/Pydantic_AI-orange?style=flat)](https://ai.pydantic.dev/)
[![Beancount](https://img.shields.io/badge/Beancount-brightgreen?style=flat)](https://beancount.github.io/)
[![License: GPL 2.0](https://img.shields.io/badge/License-GPL%202.0-blue.svg)](./LICENSE)

## Quick Start (Local Mode)

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), Git and a Beancount ledger in a local Git repository. Chat also needs an OpenAI-compatible model endpoint and a key supplied with each request.

### Setup

```bash
git clone https://github.com/beanpilot-dev/bean-agent-core.git agent-core
cd agent-core
uv sync --locked
```

In the default layout, `data/main.beancount` includes a separate file for entries managed by BeanPilot. Make sure the following line appears once in your ledger and that the included file exists. Commit both files before running Agent Core.

```beancount
include "agent_inc/main.beancount"
```

For a first run, create a bare copy of your ledger. Agent Core can push approved changes to this copy while your original repository stays untouched.

```bash
git clone --bare /path/to/your/ledger "$HOME/beanpilot-test.git"
```

Set the following values in `.env.local` in the Agent Core checkout. Replace the example path with the absolute path to your bare repository. See [the example configuration](.env.example) for model provider settings.

```dotenv
AGENT_MODE=local
LOCAL_REPO_URL=/absolute/path/to/beanpilot-test.git
```

### Run

```bash
uv run python -m agent_core.main --host 127.0.0.1 --port 8000
```

In another terminal, check the service with `curl http://127.0.0.1:8000/health`. A healthy service returns `"status": "ok"`. For a first query, see the [chat request](#chat-request) below.

## Local Mode vs Cloud Mode

Set `AGENT_MODE` at startup. In either mode the caller supplies the model key for chat and title generation.

| | Local | Cloud |
|---|---|---|
| Repository | Fixed by `LOCAL_REPO_URL` at startup | Selected by `repo.url` on each request |
| Git access | Filesystem access to a local repository | HTTPS with a short-lived token supplied in `repo.token` |
| Typical use | A single user running their own ledger | A host such as BeanPilot that authorizes access through a GitHub App |

Each request uses an isolated workspace. A disposable clone cache can survive between requests until its configured expiry. The caller owns durable state, including conversation history and pending actions. The separate demo mode uses a disposable ledger and a restricted tool set.

## Dedicated standalone ledger service

Use [the standalone protocol](docs/standalone.md) for a Linux process bound to one local bare repository or [fixed SSH origin](docs/standalone.md#bind-an-ssh-origin), branch and ledger layout. It exposes health and the authenticated private ledger endpoint. The host owns authentication, explicit approval and receipts. This mode needs no model key or GitHub App. Browser onboarding and a public MCP endpoint require a separate host.

## Single-loop chat workflow

A Pydantic AI agent handles each turn. It can use read tools and propose changes. After user approval, the host submits the proposal in a separate apply request.

```mermaid
flowchart TD
    Chat["POST /agent/chat"] --> Check["Prepare workspace and run preflight"]
    Check -->|clean or balance-only errors| Model["Pydantic AI agent"]
    Check -->|other failure| Fatal["Fatal event"]
    Model -->|read| Tools["Request-scoped services"]
    Tools --> Model
    Model -->|proposal| Prepare["Validate and seal preview"]
    Prepare -->|repairable input| Model
    Prepare -->|deferred| Verify["Verify one complete change set"]
    Verify -->|valid| Preview["approval_required"]
    Preview --> Snapshot["history_snapshot"]
    Model -->|answer| Snapshot
    Preview -->|explicit user approval| Apply["POST /agent/actions/apply"]
```

1. The handler validates an isolated snapshot. A ledger with only failed balance assertions can still be inspected and simulated. The final candidate must pass validation.
2. Chat and MCP share eight ledger tools. Read the current revision, browse accounts, inspect authored sources and booked positions, run custom BQL, simulate a complete candidate or request an owner review. Eligible sessions can separately propose one guide edit. Attachments and external prices are chat resources.
3. Use a single `prepare_change_set` call with the original revision and all native insertions, replacements or deletions. The host checks the deferred call against its own pending action. A partial batch never receives approval.
4. The caller owns conversation history and pending actions. Only a separate apply request after explicit approval can publish a chat proposal. Apply runs deterministic validation, formatting and Git operations without resuming the model.

See [Core performance checks](benchmark/README.md) for local measurements.
[BeanBench](https://github.com/beanpilot-dev/beanbench) maintains the synthetic
ledger suites and paired runtime comparisons in a separate repository.

---

## API Reference

Run the service behind a trusted application or on loopback. The host authenticates users and supplies request credentials.

| Method | Path | Response | Description |
|--------|------|----------|-------------|
| `GET` | `/health` | JSON | Liveness check with version info |
| `POST` | `/ledger/v1/execute` | JSON | Authenticated private reads, preparation and application of approved actions. See the [standalone contract](docs/standalone.md) for deployment binding. |
| `GET` | `/agent/v1/capabilities` | JSON | Authenticated [optional model relay](docs/standalone.md#optional-model-relay) version and deployment mode. |
| `POST` | `/agent/v1/chat` | **SSE** | Authenticated, request-scoped chat grant. Standalone requests must assert their binding. |
| `POST` | `/agent/v1/builtin/chat`, `/agent/v1/builtin/conversation-title` | SSE, JSON | Authenticated hosted choices. Require the confirmed `builtin_domain` and reject a changed recipient before dispatch. |
| `POST` | `/agent/v1/conversation-title` | JSON | Authenticated tool-free title grant. |
| `POST` | `/agent/chat` | **SSE** (text/event-stream) | Chat runs preflight, model and tools. Writes require separate approval and apply. Streams `data:` chunks ending with `[DONE]`. |
| `POST` | `/agent/actions/check-batch` | JSON | Check a group of pending actions without publishing |
| `POST` | `/agent/actions/apply` | JSON | Verify and apply a previously approved pending action |
| `POST` | `/agent/stats` | JSON | Per-account spending totals scoped by conversation tag (BQL-backed) |
| `POST` | `/agent/accounts` | JSON | Valid account prefixes discovered from the ledger |
| `POST` | `/agent/conversation-title` | JSON | Lightweight LLM title generation for a new conversation |
| `POST` | `/agent/cache/warm` | JSON | Warm the repository clone cache |
| `POST` | `/agent/onboarding/discover` | JSON | Inspect a repository to determine what setup steps are needed (deterministic, no LLM) |
| `POST` | `/ledger/v1/management` | JSON | Private owner-reviewed installation or adoption of a managed directory for an existing ledger |
| `POST` | `/agent/onboarding/setup/preview` | JSON | Preview initial files for a new ledger |
| `POST` | `/agent/onboarding/setup/confirm` | JSON | Apply approved repository setup changes |
| `POST` | `/agent/run` | **SSE** | **Deprecated**. Cloud rejects this unbound route with HTTP 422. Use `/agent/chat`. |

### SSE chunk format (`/agent/chat`)

A successful stream ends in a `history_snapshot` containing the run ID, conversation messages and usage, followed by `data: [DONE]`. The host retains the sealed pending action from each `approval_required` event. A proposal can have an empty final assistant message. Use the snapshot for the final reply and treat earlier text as provisional. A `fatal` event terminates a failed turn. Never infer success from EOF or an older answer.

### Continuing private chat after publication

The assistant can answer and propose a change in the same turn. On
`approval_required`, the optional chat field `after_publication` defaults to
`finished_on_publication`. Only `remaining_work` signals a requested outcome
that depends on publication or a genuinely separate batch. This hint sits
alongside `pending_action` and grants no authority. The shared ledger tools
and sealed action contain neither this hint nor the assistant's answer.

After verifying publication and binding it to the original request, the
trusted host may start a fresh run on `/agent/v1/builtin/chat` or
`/agent/v1/chat`. Supply `query: null`, `resume_after_publication.commit_sha`
(40 lowercase hex digits), a new `agent_run_id`, the same `conversation.id`,
and retained `messages` including the original user request and publication
receipt. Omit uploads. Core checks that the current branch head still matches
the receipt and resumes without adding a user message. Any further ledger
change needs its own preview and approval.

### Chat request

Send JSON to `POST /agent/chat`. Supply the model key at request time.
The following example uses local mode, where the configured Git source
takes precedence over the required placeholder `repo` object.

In cloud mode the host supplies `repo.url` over HTTPS, a short-lived
single-repository `repo.token`, the selected short `repo.branch`, and
the numeric GitHub repository ID as a string in `repo.github_repository_id`.
Use read access for chat, stats, account queries, warmup and preparation.
Supply a separate write token only for a claimed publication or initial
commit. With a native ledger, send the entry, empty sidecar paths and
`ledger.management_id: null`. A confirmed directory has explicit sidecar
paths and a host-owned management ID. Check it again before applying.
See [optional management](docs/standalone.md#optional-management) for the
separate standalone request shape.
For `/ledger/v1/execute` pass the branch at the top level and keep the ID
in `repo`. Discovery and onboarding can still run before selection.
Cloud requests with an incomplete selection receive a fixed HTTP 422 error.
An optional `as_of` on chat uses a calendar date such as `2026-03-01`.
If omitted, the current UTC day applies.

```json
{
  "repo": {"url": "", "token": ""},
  "user_id": "local-user",
  "api_key": "<model-api-key>",
  "query": "How much did I spend on groceries last month?",
  "messages": [],
  "ledger": {
    "entry_path": "data/main.beancount",
    "sidecar_main_path": "data/agent_inc/main.beancount",
    "sidecar_write_dir": "data/agent_inc"
  }
}
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `AGENT_MODE` | **Yes** | — | `local`, `cloud`, `demo` or [`standalone`](docs/standalone.md) |
| `LOCAL_REPO_URL` | Local only | — | Path to local Git repository (required when `AGENT_MODE=local`) |
| `AGENT_HOST` | No | `0.0.0.0` | Server bind address |
| `AGENT_PORT` | No | `8000` | Server bind port |
| `OPENAI_API_KEY` | Legacy route only | — | The deprecated `/agent/run` reads this key. Chat and title requests supply `api_key` directly. |
| `AGENT_MODEL_RELAY_URL` | Optional | — | Enable the private model routes with a host-managed grant relay. Requires a separate service secret. |
| `OPENAI_MODEL` | No | `gpt-4o` | Default LLM model name (overridable per-request) |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | OpenAI-compatible API base URL |
| `WORKSPACE_TTL_SECONDS` | No | `900` | Clone cache TTL in seconds. Zero forces fresh clones. Legacy modes support `-1` for unlimited retention. Standalone requires a finite TTL and sweeps idle entries every five minutes. |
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
  -p 127.0.0.1:8000:8000 \
  -e AGENT_MODE=cloud \
  -e WORKSPACE_TTL_SECONDS=900 \
  agent-core
```

### Run (developer-local mode)

```bash
docker run -d \
  --name agent-core \
  -p 127.0.0.1:8000:8000 \
  -e AGENT_MODE=local \
  -e LOCAL_REPO_URL=/data/ledger \
  -e WORKSPACE_TTL_SECONDS=86400 \
  -v "$HOME/beanpilot-test.git:/data/ledger:rw" \
  agent-core
```

## Development

From the Agent Core checkout, install the development dependencies and run the checks.

```bash
uv sync --locked --extra dev
uv run ruff check src/
uv run pytest src/agent_core/tests/ -v
```

### Architecture

Agent Core separates model decisions from ledger operations.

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

### Ledger tool contract

Use `agent_core.services.ledger_tools.service.LedgerSession` with a preflighted
workspace. `workflow.tools` and `services.runtime` share its validated inputs
and execution. `ledger_simulate` returns computed impacts without publishing.
`prepare_change_set` returns a host-only proposal. Keep the authenticated
approval workflow separate from model output. Export tool definitions with
`python -m agent_core.services.ledger_tools`.

Title generation lives in `provider.py` and uses a separate tool-free request.

### Key invariants

- Chat changes stay within the configured sidecar directory, which defaults to `data/agent_inc/`.
- Repository setup has a separate preview and confirmation for adding the include directive.
- Apply verifies the approved write set and runs `bean-check` before publication.
- Formatting errors stop publication. Agent Core revalidates rewritten files before committing.
- Hosted Git receives a temporary token through a `GIT_ASKPASS` helper. A standalone SSH deployment uses its own signing agent and pinned host key.
- Request workspace cleaned after each operation. A disposable clone cache may survive within its TTL.

---

## License

Agent Core is free software licensed under the GNU General Public License v2.0. See [LICENSE](./LICENSE) for the full text.

The hosted BeanPilot backend and frontend are proprietary and maintained separately.
