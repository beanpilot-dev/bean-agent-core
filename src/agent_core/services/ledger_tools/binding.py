"""Bind hosted chat and MCP approvals to one exact snapshot and caller."""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..approvals.contracts import PendingActionService
from ..git_index import LOCAL_GIT_ENV
from ..runtime_protocol import RuntimeProtocolError
from ..types import LedgerConfig
from .catalog import MAX_ACTION_BYTES, require_bound


def requires_checkout_revision(spec: dict[str, Any]) -> bool:
    """Presence of either field requires an exact checkout at application time."""
    return "base_head_sha" in spec or "runtime_binding" in spec


def checkout_revision(workspace: str) -> tuple[str, str]:
    """Resolve the current local snapshot without discovering an enclosing checkout."""
    try:
        root, head, ref = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "HEAD", "--symbolic-full-name", "HEAD"],
            cwd=workspace,
            check=True,
            timeout=10,
            text=True,
            env=LOCAL_GIT_ENV,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.splitlines()
        if (
            Path(root).resolve() != Path(workspace).resolve()
            or not re.fullmatch(r"[a-f0-9]{40}", head)
            or not ref.startswith("refs/heads/")
        ):
            raise ValueError("Invalid snapshot")
        return head, ref.removeprefix("refs/heads/")
    except (OSError, ValueError, subprocess.SubprocessError):
        raise RuntimeProtocolError(
            "REPOSITORY_HEAD_UNAVAILABLE", "Cannot identify the bound ledger snapshot"
        ) from None


def runtime_binding(
    owner: str,
    branch: str,
    head: str,
    config: LedgerConfig,
    repo_url: str,
    deployment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Standalone deployments identify their local source without a remote URL."""
    target: dict[str, Any] = (
        {"deployment": deployment}
        if deployment is not None
        else {
            "ledger": config.layout(),
            "source_digest": hashlib.sha256(repo_url.encode()).hexdigest(),
        }
    )
    if config.management_id != "legacy":
        target["management_id"] = config.management_id
    return {"owner": owner, "branch": branch, "base_head_sha": head, **target}


def hosted_chat_binding(
    workspace: str,
    owner: str | None,
    repo_url: str,
    config: LedgerConfig | None,
) -> dict[str, Any] | None:
    if not owner or not repo_url:
        return None
    try:
        head, branch = checkout_revision(workspace)
    except RuntimeProtocolError:
        return None
    return runtime_binding(owner, branch, head, config or LedgerConfig(), repo_url)


def bind_hosted_preview(
    action: dict[str, Any],
    binding: dict[str, Any],
) -> dict[str, Any]:
    """Issue a final approval contract before the original tool output leaves Core."""
    if PendingActionService.verify_pending_action(action):
        raise ValueError("Invalid chat preview")
    bound = asdict(
        PendingActionService.create_pending_action(
            action_type=action["action_type"],
            execution_spec={**action["execution_spec"], "runtime_binding": binding},
            display=action["display"],
            validation=action["validation"],
            continue_after_approval=action["continue_after_approval"],
            continuation_reason=action["continuation_reason"],
            next_intent_summary=action["next_intent_summary"],
        )
    )
    require_bound(bound, MAX_ACTION_BYTES)
    return bound
