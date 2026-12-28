"""Real revisions for ephemeral, local SDK tests."""

import subprocess
from pathlib import Path
from typing import Any, Literal


def revision(workspace: Path) -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=workspace, capture_output=True, check=True, text=True
        ).stdout.strip()

    if not (workspace / ".git").exists():
        git("init", "--quiet", "-b", "main")
        git("add", ".")
        git(
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "--quiet",
            "--allow-empty",
            "-m",
            "Synthetic input",
        )
    return git("rev-parse", "HEAD")


def prepare_call(
    workspace: Path, *texts: str
) -> tuple[Literal["prepare_change_set"], dict[str, Any]]:
    return (
        "prepare_change_set",
        {
            "expected_head_sha": revision(workspace),
            "operations": [{"op": "insert", "directive": text} for text in texts],
        },
    )


def owner_proof(action: dict[str, Any], owner: str) -> dict[str, Any]:
    from agent_core.services.approvals.contracts import digest_payload

    return {
        "approved_by": owner,
        "host": "beanpilot-srv",
        "approved_at": "2026-12-27T00:00:00Z",
        "approval_id": "approval-one",
        "pending_action_id": action["pending_action_id"],
        "payload_digest": digest_payload(action),
        "integrity_digest": action["digest"],
    }
