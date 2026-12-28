"""Ephemeral correlation of host preparation, coordination and SSE approvals."""

import difflib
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


def _verify_native(action: dict, observed: dict, paths: list[str]) -> str:
    """Independently replay an append-only fixture and compare every reviewed byte."""
    from beancount.scripts.format import align_beancount

    spec = action["execution_spec"]
    plan = spec["mutation_plan"]
    display = action["display"]
    ops = plan["operations"]
    if any(item["kind"] not in ("transaction", "price") for item in display["items"]):
        raise EvidenceError("unexpected_operation")
    if (
        action["action_type"] != "change_set"
        or display["kind"] != "change_set_preview"
        or display["base_head_sha"] != observed["head"]
        or spec["base_head_sha"] != observed["head"]
        or spec["runtime_binding"]["base_head_sha"] != observed["head"]
        or display["target_files"] != [paths[1]]
        or len(ops) != action["validation"]["operation_count"]
        or len(ops) != len(display["items"])
        or any(
            op["kind"] != "append"
            or item["type"] != "insert"
            or item["diff"] != op["text"]
            or not op["text"].strip()
            for item, op in zip(display["items"], ops)
        )
    ):
        raise EvidenceError("invalid_native_action")
    final = {path: observed["originals"][path] for path in paths}
    for path, condition in zip(paths, plan["preconditions"]):
        if hashlib.sha256(final[path].encode()).hexdigest() != condition["digest"]:
            raise EvidenceError("stale_target")
    path = paths[1]
    old = final[path]
    final[path] = align_beancount(old + "".join("\n" + op["text"].strip() + "\n" for op in ops))
    expected = "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            final[path].splitlines(keepends=True),
            fromfile="a/" + path,
            tofile="b/" + path,
        )
    )
    sealed = hashlib.sha256(
        json.dumps(final, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if not expected or display["diff"] != expected or plan["output_digest"] != sealed:
        raise EvidenceError("display_mismatch")
    return "\n\n".join(op["text"] for op in ops).strip()


def _approved_text(action: dict, allowed_paths: list[str], observed: dict) -> str:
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
    if "output_digest" in plan or action["display"].get("impact") is not None:
        return _verify_native(action, observed, paths)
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
        previews = [_approved_text(a, allowed_paths, observed) for a in actions]
        if len(set(previews)) != len(previews):
            raise EvidenceError("duplicate_preview")
    except (KeyError, TypeError, AttributeError):
        raise EvidenceError("malformed_action") from None
    return "\n\n".join(previews)
