# Standalone ledger binding

Run one Linux Agent Core process per Git origin. Keep the service private.
By default it exposes `GET /health` and `POST /ledger/v1/execute`. Only a trusted host
can call the latter. The host authenticates the owner, limits client scopes,
obtains explicit approval for each exact proposal and retains the receipt.
An assistant or browser must never receive the service secret or executable action.

Select one origin. Complete either the local or SSH setup, then continue
with [common runtime configuration](#configure-the-runtime).

## Bind a local origin

Use a dedicated bare repository on a local filesystem with a stable device
and inode. The process needs access to its directory descriptors through
`/proc`. To start from a working tree, run
`git clone --bare /path/to/ledger /srv/ledger.git` once.
The bare copy becomes the publication target. The
original working tree will require a separate fetch and update. Check that
the branch exists and its configured Beancount entry can be loaded.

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

## Bind an SSH origin

Use the full `ssh://user@host[:port]/group/repository.git` form with a DNS
name or IPv4 address and a literal path. The deployment pins the target.
Supply one previously verified OpenSSH host public key from the Git
administrator or provider. Verify it independently before the first connection.
Neither interactive trust prompts nor personal SSH configuration are used.

On the deployment host, keep the private key in a separate account or
service outside the runtime container. Create a key for this repository
only. In this example both paths are new private directories.

```bash
umask 077
mkdir -m 700 /srv/beanpilot-signer /run/beanpilot-git
ssh-keygen -t ed25519 -f /srv/beanpilot-signer/deploy
cp /srv/beanpilot-signer/deploy.pub /run/beanpilot-git/deploy.pub
cat /run/beanpilot-git/deploy.pub
```

Authorize only this public key on the selected repository. Read access
suffices for preflight and previews. Publishing requires write permission.
Keep a dedicated signing agent running under the key owner. Run the first
command as a supervised service and the second from another terminal.

```bash
ssh-agent -D -a /run/beanpilot-git/signing.sock
SSH_AUTH_SOCK=/run/beanpilot-git/signing.sock ssh-add /srv/beanpilot-signer/deploy
```

Place the verified server key in `/run/beanpilot-git/server.pub` as one
OpenSSH public key line, without a hostname prefix. Mount only the two
public files and the private signing socket into Agent Core. Restrict
access to its UID. A process with access to the socket can use the grant.
Never mount the private key, the operator's home directory or a personal
SSH agent. Leave `SSH_AUTH_SOCK` and `STANDALONE_REPO_PATH` unset in the runtime.

```bash
export AGENT_MODE=standalone
export STANDALONE_BRANCH=main
export STANDALONE_SSH_URL=ssh://git@git.example.org/owner/ledger.git
export STANDALONE_SSH_HOST_KEY=/run/beanpilot-git/server.pub
export STANDALONE_SSH_PUBLIC_KEY=/run/beanpilot-git/deploy.pub
export STANDALONE_SSH_AGENT_SOCKET=/run/beanpilot-git/signing.sock
export STANDALONE_SOURCE_ID="$(python3 -c 'import uuid; print(uuid.uuid4())')"
```

Generate and persist that UUID once. Replacing a repository in place at
the same URL and host key is indistinguishable from an ordinary update.
Assign a fresh UUID on replacement and rebind explicitly. Changing the
address or trusted server key also requires an explicit rebind.

To revoke access, remove the deploy key at the Git server, stop the
dedicated agent and check outstanding operations. To rotate it, pause
dispatch, authorize a replacement, replace the public file and load only
the new identity into a fresh dedicated agent. Revoke the old key and
restart Agent Core. Rotation preserves the source identity. Recheck
readiness and prepare fresh previews after restart.

## Configure the runtime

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
The original ledger can be read with no sidecar or extra include. The
configured directory is a potential destination. Its existence grants no
permission. A read-only local mount disables writes. SSH push permission
can be unknown until a publication attempt. Never use a test push.

### Optional management

Only the trusted host calls `POST /ledger/v1/management` with the private
header, `user_id` and the complete deployment `binding`. The first call
returns a preview. An installation appends the displayed include to the
entry and creates a marked sidecar main file. Adopting existing, directly
included, marked files leaves Git unchanged. A conflict or failed check
requires manual review. There is no implicit initialization.

After owner confirmation, claim the exact preview once in the host and pass
its `approved_digest` with the same request. Core recomputes the plan against
the source and verifies its digest before acting. Record a fresh host-owned
`management_id` (32 lowercase hex characters) only after success. Include
it at top level in bound execution and chat requests. Missing or null means
read-only. Compare the ID in the sealed plan before every handoff. Disabling
or rebinding retires this ID and all unexecuted approvals. The host must
never reuse it. Restarting Core also invalidates outstanding seals.

## Optional model relay

Set `AGENT_MODEL_RELAY_URL=http://srv:9011/v1` only when the matching host
and its restricted relay are available. The private network alias `relay` is
also accepted. Local tests can use `http://127.0.0.1:<port>/v1`. Limit network
access to the relay and any pinned Git target. Keep the relay and Agent Core
private. Leave this setting unset for a model-free deployment.

The host authenticates the following calls with `X-Agent-Core-Secret`.

- `GET /agent/v1/capabilities` returns version 1 and the standalone flag.
  A hosted instance also reports the built-in provider hostname.
  `model_catalog: 1` indicates support for host-selected model IDs.
- `POST /agent/v1/chat` uses the ordinary chat event stream. Send `request_id`,
  `user_id`, `query`, `conversation`, `messages`, `provider`, `model` and an
  expiring `grant` for the turn. Supply only the pinned `binding` on a standalone
  process. Hosted requests supply the usual `repo` and `ledger` instead.
  Standalone chat excludes attachments and external price retrieval.
- `POST /agent/v1/conversation-title` accepts `request_id`, `user_id`,
  `query`, `provider`, `model` and a separate title `grant`. It has no tools.
  Standalone deployments must also supply the pinned `binding`. Check the
  binding with `preflight` before dispatching either chat or title generation.

The host selects an allowed model and holds the personal credential. Both
operations accept `openai`, `deepseek` and `compatible` as wire profiles in
`provider`. A profile cannot change the network destination. The host must
match the exact model ID to the original grant on every call, including tool
turns. Model IDs may contain slash-separated namespaces and at most 128
ASCII characters. Older runtimes without this capability still require the
original fixed model pairs. The host can read the request and response.
Core sends the grant only to the configured
relay and disables automatic retries, redirects and turn tracing. There is no
fallback to the built-in service. An unavailable title can be left blank.

Standalone chat prepares a single exact diff on its isolated read snapshot.
Use the `approval_required.pending_action` as the canonical action in the
same `apply_sealed_plan` contract below. The base revision is recorded in
`execution_spec.runtime_binding.base_head_sha`. Keep the sealed proposal in
memory only and require explicit confirmation of the displayed changes.
Unmergeable batches require new previews. Applying a matching proposal
does not require a model. A process restart invalidates its seal.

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
`branch` and `config_version`, a clean `preflight` and the supported
operation names in `capabilities`. The `source` summary includes the transport,
entry, managed directory when enabled and whether writes are known to be
blocked. Identification omits the revision, repository location, secrets,
account list and ledger text. Balance assertion failures permit diagnostic
reads. A failed preflight or unavailable source blocks normal access.

If the bare repository identity is verified, `identify_binding` and a matching
`preflight` can also return HTTP 200 with `status: "error"`, the same `binding`,
`preflight: {"status": "ERROR"}`, an empty `capabilities` list and a safe
`error.code`. These responses let the owner record the initial binding and
see what needs repair. They grant no ledger operations.

| Code | Operator action |
| --- | --- |
| `BRANCH_UNAVAILABLE` | Restore the exact branch. A descendant with the same prefix does not count. |
| `LAYOUT_INVALID` | Check the entry and sidecar paths, file types and symbolic links. |
| `WRITE_DISABLED` | Check the mount and request a new owner-approved scope if needed. |
| `LEDGER_INVALID` | Fix the ledger with Beancount and publish the correction to the bound branch. |

Retry preflight after repair. Invalid configuration, an unverified origin
or an identity mismatch cannot establish a binding. Require a successful
preflight and operator confirmation before switching an existing binding.

1. Bind the exact returned `binding` to the owner's workspace. Supply it as
   a top-level object on every other operation. Never substitute a newly
   discovered binding during an existing request. The connection survives a
   normal change of branch tip. A bound `preflight` returns the current `head_sha`.
2. Read with `ledger_status`, `ledger_accounts`, `ledger_directives`,
   `ledger_get_directive`, `ledger_inventory` or `ledger_query`. Use a new
   `execution_id` per dispatch. In an enabled directory `ledger_simulate`
   validates a candidate without publishing. Check the returned capabilities.
3. Call `prepare_change_set` with structured `arguments.operations`. The
   host must verify the active management ID, client scope and
   `preflight.review_diff` before enabling proposals. The
   runtime uses a fixed commit message. Custom messages are rejected. The
   response includes `status: "approval_required"`, the exact `review`, the
   `action` and `base_head_sha`. Keep the action private and unchanged, including
   its process-local `runtime_seal`. Present the review, target and revision.
   The runtime formats and validates the private preview before computing
   `review.diff` with an isolated Git index. The UTF-8 patch is limited to
   128 KiB. Replay verifies the same formatted diff before publication.
   Beancount command-line tools must be installed beside the runtime Python
   interpreter. They run with a restricted environment. The ledger cannot
   supply its own CLI programs.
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
Expiry, a process restart or a different binding requires a new preview and
approval. The runtime never retries a push automatically.

| Result | Operator action |
|---|---|
| `CONCURRENT_REVISION` or `PUBLICATION_CONFLICT` | Read the new branch state and prepare another change if still needed. |
| `PUSH_REJECTED` | Check the deployment grant and branch rules. A local commit cannot serve as a receipt. |
| `PUBLICATION_UNCONFIRMED` | Inspect remote history before proceeding. After loss of a Git response, one read of the pinned branch can confirm the exact intended commit at its tip. A missing or different tip leaves the outcome unresolved. |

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
