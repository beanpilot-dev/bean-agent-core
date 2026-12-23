"""Ephemeral correlation of host preparation, coordination and SSE approvals."""

import hashlib
import json
from typing import Any


class EvidenceError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def digest(value: dict) -> str:
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def _approved_text(action: dict, allowed_paths: list[str]) -> str:
    signed = {
        k: v for k, v in action.items() if k not in ("signature", "digest", "status", "message")
    }
    if (
        action["status"] != "PENDING_ACTION"
        or not action["pending_action_id"]
        or action["schema_version"] != 1
        or action["validation"]["status"] != "validated"
        or action["policy"]["requires_approval"] is not True
        or action["digest"] != digest(signed)
        or action["signature"] != "sha256:" + action["digest"]
    ):
        raise EvidenceError("invalid_contract")
    plan = action["execution_spec"]["mutation_plan"]
    # The aggregator is sealed even when unchanged. Only monthly files may be appended.
    paths = [item["path"] for item in plan["preconditions"]]
    if (
        len(paths) != 2
        or paths[0] != "data/agent_inc/main.beancount"
        or paths[1] not in allowed_paths
    ):
        raise EvidenceError("unexpected_target")
    operations = plan["operations"]
    if not operations or any(op["kind"] not in ("append", "price") for op in operations):
        raise EvidenceError("unexpected_operation")
    text = "\n\n".join(op["text"] for op in operations).strip()
    display = action["display"]
    diff = display["diff"].strip()
    if action["action_type"] == "record_price":
        diff = "\n".join(line[1:] for line in diff.splitlines()[3:] if line.startswith("+"))
        if display["directive"].strip() != text:
            raise EvidenceError("wrong_directive")
    if not text or diff != text or display.get("canonical_preview", text).strip() != text:
        raise EvidenceError("display_mismatch")
    return text


def verify_approvals(
    run_id: str, observed: dict[str, Any], actions: list[dict], rule: str, allowed_paths: list[str]
) -> str:
    """Compare the exact ordered batch to a separate host observation, never persisted."""
    if observed.get("run_id") != run_id or observed.get("outcome") != "completed":
        raise EvidenceError("bad_observation")
    if observed.get("valid") is not True or observed.get("approvals") != [
        digest(a) for a in actions
    ]:
        raise EvidenceError("unbound_approval")
    if (rule == "required" and not actions) or (rule == "forbidden" and actions):
        raise EvidenceError("approval_policy")
    try:
        if len({a["pending_action_id"] for a in actions}) != len(actions):
            raise EvidenceError("duplicate_approval")
        previews = [_approved_text(a, allowed_paths) for a in actions]
        if len(set(previews)) != len(previews):
            raise EvidenceError("duplicate_preview")
    except (KeyError, TypeError, AttributeError):
        raise EvidenceError("malformed_action") from None
    return "\n\n".join(previews)
