# Standalone ledger binding

Run one Linux Agent Core process per bare Git origin. Keep the service private.
It exposes `GET /health` and `POST /ledger/v1/execute`. Only a trusted host
can call the latter. The host authenticates the owner, limits client scopes,
obtains explicit approval for each exact proposal and retains the receipt.
An assistant or browser must never receive the service secret or executable action.

## Bind an origin

Use a dedicated bare repository on a local filesystem with a stable device
and inode. The process needs access to its directory descriptors through
`/proc`. To start from a working tree, run
`git clone --bare /path/to/ledger /srv/ledger.git` once.
The bare copy becomes the publication target. The
original working tree will require a separate fetch and update. Check that
the branch exists and that the entry file already includes the sidecar.

Configure the following once for a **new** binding. Save the UUID with the
deployment settings. The command records it in the bare repository's local
Git configuration, outside the tracked ledger. Never regenerate it during
ordinary startup.

```bash
export AGENT_MODE=standalone
export STANDALONE_REPO_PATH=/srv/ledger.git
export STANDALONE_BRANCH=main
export STANDALONE_SOURCE_ID="$(python3 -c 'import uuid; print(uuid.uuid4())')"
git -C "$STANDALONE_REPO_PATH" config --local beanpilot.sourceId "$STANDALONE_SOURCE_ID"
```

Supply `LEDGER_RUNTIME_SECRET` from private deployment configuration to the
host and Agent Core. Set the environment directly. Explicit standalone startup
skips both dotenv files. With the settings above restored, start one process
with `uv run python -m agent_core.main --host 127.0.0.1 --port 8000`.

| Optional layout variable | Default |
| --- | --- |
| `STANDALONE_ENTRY_PATH` | `data/main.beancount` |
| `STANDALONE_SIDECAR_WRITE_DIR` | `data/agent_inc` |
| `STANDALONE_SIDECAR_MAIN_PATH` | `main.beancount` inside the configured write directory |

Use canonical repository-relative paths. Keep the entry outside the sidecar.
For the defaults, create the sidecar main file and add
`include "agent_inc/main.beancount"` to the entry yourself. Commit both to the
selected branch. The runtime never installs the include or initializes a repository.

## Private ledger.v1 contract

Send JSON with the `X-Agent-Core-Secret` header. Start with this read-only call.

```json
{
  "protocol_version": "ledger.v1",
  "execution_id": "initial-check",
  "user_id": "local-owner",
  "operation": "identify_binding"
}
```

A successful response contains `status: "ok"`, `binding` with `source_id`,
`branch` and `config_version`, `preflight: {"status": "CLEAN"}` and the supported
operation names in `capabilities`. Identification omits the revision, repository
location, layout paths, account list and ledger text. A failed preflight or
unavailable source blocks access. Correct the mount, branch or ledger manually.

If the bare repository identity is verified, `identify_binding` and a matching
`preflight` can also return HTTP 200 with `status: "error"`, the same `binding`,
`preflight: {"status": "ERROR"}`, an empty `capabilities` list and a safe
`error.code`. These responses let the owner record the initial binding and
see what needs repair. They grant no ledger operations.

| Code | Operator action |
| --- | --- |
| `BRANCH_UNAVAILABLE` | Restore the exact branch. A descendant with the same prefix does not count. |
| `LAYOUT_INVALID` | Check the entry and sidecar paths, file types and symbolic links. |
| `LEDGER_SETUP_REQUIRED` | Create the sidecar main file and include it from the entry. |
| `LEDGER_INVALID` | Fix the ledger with Beancount and publish the correction to the bound branch. |

Retry preflight after repair. Invalid configuration, an unverified origin
or an identity mismatch cannot establish a binding. Require a successful
preflight and operator confirmation before switching an existing binding.

1. Bind the exact returned `binding` to the owner's workspace. Supply it as
   a top-level object on every other operation. Never substitute a newly
   discovered binding during an existing request. The connection survives a
   normal change of branch tip. A bound `preflight` returns the current `head_sha`.
2. Read with `search_accounts`, `search_transactions`, `get_transaction` or
   `run_report`. For example, send `"arguments":{"report_kind":"trial_balance"}`
   with `run_report`. Use a new `execution_id` per dispatch. Correlation IDs
   may contain ASCII letters, digits, dot, underscore, colon and hyphen.
3. Call `prepare_change_set` with structured `arguments.operations`. The
   response includes `status: "approval_required"`, the exact `review`, the
   `action` and `base_head_sha`. Keep the action private and unchanged, including
   its process-local `runtime_seal`. Present the review, target and revision.
4. Only after explicit owner approval, send `apply_sealed_plan` with that
   `binding`, the preview's `base_head_sha` as `expected_head_sha`, and the
   following five fields in `sealed_action`.

| Field | Value |
| --- | --- |
| `owner_user_id` | The authenticated `user_id` from preparation |
| `branch` | The bound branch |
| `base_head_sha` | The original preview revision |
| `canonical_action` | The complete unmodified `action` |
| `payload_digest` | `"sha256:" + digest_payload(action)` from `agent_core.services.approvals.contracts` |

Require a published receipt and verify the commit against the selected branch.
A stale base gives `CONCURRENT_REVISION`. Expiry, a process restart or a
different binding requires a new preview and approval. If dispatch may have
occurred and the result is unknown, inspect the branch before taking any
further action. Automatic publication recovery is outside this protocol.

## Replacement and isolation

Stop dispatch, resolve in-flight publications, assign a fresh UUID to a new
origin and update its deployment setting. Restart and explicitly bind the new
identity at the host. A physical copy carrying the old Git configuration
also gets a different opaque ID when the directory device or inode changes.
Never rely on detecting an in-place restore that preserves both the directory
identity and UUID. Rotate the UUID for such restores. Layout changes produce
a new configuration version. Each requires host review before resuming.

Standalone requests reject caller-supplied repository URLs, credentials, branch
selectors and layout fields. The binding branch only asserts the selected target.
The hosted protocol keeps its required HTTPS repository and scoped token.
Developer-local and demo deployments keep their existing separate contracts.

The process keeps request copies and cached clones in separate locations under
a private temporary directory. Each request releases its copy on completion.
Idle clones expire after `WORKSPACE_TTL_SECONDS` (default 900). A sweep every
five minutes skips busy clones. Zero disables reuse. Negative values are invalid
in standalone mode. Normal shutdown removes the directory. Use an ephemeral
per-service `TMPDIR` that the service manager discards on exit to cover crashes
or forced termination. Never put the bare repository on that temporary volume.
