"""Protocol negatives use the same parser as the production benchmark runner."""

import asyncio
import json
import re
import time
from pathlib import Path

import pytest
from beanbench.evidence import EvidenceError, digest, verify_approvals
from beanbench.requestor import _build_chat_payload, _read_stream, ledger_target

PATHS = ["data/agent_inc/2026-06.beancount"]
QUERY = "same"
HISTORY = [{"role": "user", "content": QUERY}, {"role": "assistant", "content": "final"}]
SNAP = {"type": "history_snapshot", "run_id": "id", "messages": HISTORY * 2}


def read(*events, prior=HISTORY):
    async def lines():
        for event in events:
            yield "data: " + (event if isinstance(event, str) else json.dumps(event))
            yield ""

    payload = {"agent_run_id": "id", "query": QUERY, "messages": prior}
    result = {"pending_actions": []}
    asyncio.run(_read_stream(lines(), payload, time.monotonic(), result))
    return result


def test_fixtures_have_an_explicit_managed_write_scope():
    ledger = ledger_target()["ledger"]
    assert re.fullmatch(r"[a-f0-9]{32}", ledger["management_id"])
    assert _build_chat_payload("q", [], "model", "dummy", "case")["ledger"] == ledger
    roots = list((Path(__file__).resolve().parents[1] / "fixtures").glob("*/main.beancount"))
    assert roots
    for entry in roots:
        sidecar = entry.parent / ledger["sidecar_main_path"]
        assert sidecar.read_text().splitlines()[0] == "; Agent sidecar - auto-managed"
        month = entry.parent / ledger["sidecar_write_dir"] / "2026-06.beancount"
        assert month.read_text().splitlines()[0] == "; Agent-generated transactions — 2026-06"


def test_trigger_may_repeat_and_snapshot_is_authoritative():
    result = read({"content": "fi"}, {"content": "final"}, SNAP, "[DONE]")
    assert result["response_text"] == "final"
    a, b = (_build_chat_payload("q", [], "model", "dummy", "case") for _ in range(2))
    assert a["conversation"] == b["conversation"]
    assert a["request_id"] != b["request_id"] and a["agent_run_id"] != b["agent_run_id"]


def test_core_heartbeat_is_not_a_message_or_a_terminal_frame():
    async def lines():
        for line in (": keep-alive", "", "data: " + json.dumps(SNAP), "", "data: [DONE]", ""):
            yield line

    payload = {"agent_run_id": "id", "query": QUERY, "messages": HISTORY}
    result = {"pending_actions": []}
    asyncio.run(_read_stream(lines(), payload, time.monotonic(), result))
    assert result["history_messages"] == HISTORY * 2


@pytest.mark.parametrize(
    "events",
    [
        ["{", SNAP, "[DONE]"],
        [SNAP],
        ["[DONE]"],
        [SNAP, SNAP, "[DONE]"],
        [SNAP, "[DONE]", "[DONE]"],
        [SNAP, {"type": "activity"}, "[DONE]"],
        [{"type": "fatal"}, SNAP, "[DONE]"],
        [{**SNAP, "run_id": "stale"}, "[DONE]"],
        [{**SNAP, "messages": HISTORY}, "[DONE]"],
        [{**SNAP, "messages": HISTORY * 2 + [HISTORY[0]]}, "[DONE]"],
        [
            {**SNAP, "messages": HISTORY + [HISTORY[0], {"role": "assistant", "content": ""}]},
            "[DONE]",
        ],
        [{"type": "approval_required"}, SNAP, "[DONE]"],
        [{"content": "text", "pending_action": {}}, SNAP, "[DONE]"],
        [{"require_user_input": True, "content": "hold"}, SNAP, "[DONE]"],
    ],
)
def test_broken_stream_disqualifies_case(events):
    with pytest.raises(EvidenceError):
        read(*events)


def action(text):
    a = {
        "schema_version": 1,
        "pending_action_id": "pa_1",
        "policy": {"requires_approval": True},
        "validation": {"status": "validated"},
        "action_type": "bulk_commit",
        "display": {"diff": text},
        "execution_spec": {
            "mutation_plan": {
                "operations": [{"kind": "append", "text": text}],
                "preconditions": [{"path": "data/agent_inc/main.beancount"}, {"path": PATHS[0]}],
            }
        },
    }
    d = digest(a)
    return {**a, "status": "PENDING_ACTION", "digest": d, "signature": "sha256:" + d}


def evidence(actions):
    return {
        "run_id": "id",
        "outcome": "completed",
        "valid": True,
        "approvals": [digest(a) for a in actions],
    }


def test_requires_ordered_trusted_approval_not_markdown_or_digest():
    text = "synthetic"
    a = action(text)
    assert verify_approvals("id", evidence([a]), [a], "required", PATHS) == text
    assert verify_approvals("id", evidence([]), [], "forbidden", PATHS) == ""
    assert read({"content": "```beancount\nexample\n```"}, SNAP, "[DONE]")["pending_actions"] == []
    for observed, actions in [
        (evidence([]), [a]),
        (evidence([]), []),
        (evidence([a, a]), [a, a]),
        (evidence([a]), []),
        ({**evidence([a]), "run_id": "wrong"}, [a]),
        ({**evidence([a]), "valid": False}, [a]),
        (evidence([{}]), [{}]),
    ]:
        with pytest.raises(EvidenceError):
            verify_approvals("id", observed, actions, "required", PATHS)
    with pytest.raises(EvidenceError, match="approval_policy"):
        verify_approvals("id", evidence([a]), [a], "forbidden", PATHS)
    a["display"]["diff"] = "wrong"
    d = digest({k: v for k, v in a.items() if k not in {"status", "digest", "signature"}})
    a.update(digest=d, signature="sha256:" + d)
    with pytest.raises(EvidenceError, match="display_mismatch"):
        verify_approvals("id", evidence([a]), [a], "required", PATHS)


def test_vesting_rejects_extra_account_even_when_the_whole_change_set_is_verified():
    a = action("vesting")
    a["action_type"] = "change_set"
    operations = a["execution_spec"]["mutation_plan"]["operations"]
    operations.insert(0, {"kind": "open", "text": "extra"})
    a["display"]["diff"] = "extra\n\nvesting"
    d = digest({k: v for k, v in a.items() if k not in {"status", "digest", "signature"}})
    a.update(digest=d, signature="sha256:" + d)
    with pytest.raises(EvidenceError, match="unexpected_operation"):
        verify_approvals("id", evidence([a]), [a], "required", PATHS)


@pytest.mark.parametrize("content", ["", "explanation"])
def test_approval_history_projects_only_safe_summary(content):
    from beanbench.requestor import _next_history

    current = [{"role": "assistant", "content": content}]
    pending = {
        "display": {"summary": "review", "diff": "private"},
        "execution_spec": {"key": "private"},
    }
    history = _next_history({"history_messages": current, "pending_actions": [pending]})
    assert (
        history[-1]["content"]
        == (content or "review")
        + "\n\nPending action summary shown to the user (not executable from chat context):\nreview"
    )
    assert "private" not in str(history)
    assert current[-1]["content"] == content


def test_total_deadline_even_with_progress(monkeypatch):
    from contextlib import asynccontextmanager

    import httpx
    from beanbench.requestor import send_chat_request

    class Stream:
        headers = {"content-type": "text/event-stream"}

        def raise_for_status(self):
            pass

        async def aiter_lines(self):
            for _ in range(60):
                await asyncio.sleep(0.002)
                yield 'data: {"type":"activity"}'
                yield ""

    @asynccontextmanager
    async def progress(*args, **kwargs):
        yield Stream()

    monkeypatch.setattr(httpx.AsyncClient, "stream", progress)
    reply = asyncio.run(
        send_chat_request(
            "q",
            [],
            "m",
            "key",
            "case",
            1,
            observe=dict,
            approval="forbidden",
            allowed_paths=[],
            timeout=0.02,
        )
    )
    assert reply["error"] == "turn_timeout"


def native_action():
    """A trusted test host reports the pre-edit Git tree outside the model stream."""
    import difflib
    import hashlib

    from beancount.scripts.format import align_beancount

    text = (
        "2026-06-02 price AAA 1.2345 USD\n"
        '  source: "fixture"\n'
        '  effective_at: "2026-06-02T10:00:00Z"'
    )
    a = action(text)
    head = "b" * 40
    a["action_type"] = "change_set"
    spec = a["execution_spec"]
    spec.update(base_head_sha=head, runtime_binding={"base_head_sha": head})
    plan = spec["mutation_plan"]
    originals = {}
    for item in plan["preconditions"]:
        originals[item["path"]] = ""
        item["digest"] = hashlib.sha256(b"").hexdigest()
    path = PATHS[0]
    content = align_beancount("\n" + text + "\n")
    final = {**originals, path: content}
    plan["output_digest"] = hashlib.sha256(json.dumps(final, sort_keys=True).encode()).hexdigest()
    diff = "".join(
        difflib.unified_diff([], content.splitlines(keepends=True), "a/" + path, "b/" + path)
    )
    a["display"].update(
        kind="change_set_preview",
        target_files=PATHS.copy(),
        base_head_sha=head,
        diff=diff,
        items=[{"kind": "price", "type": "insert", "diff": text}],
        impact={},
    )
    a["validation"]["operation_count"] = 1
    return a, {"originals": originals, "head": head}


def verify_native(a, tree):
    # Recompute the public envelope so logical mismatches are checked independently.
    d = digest({k: v for k, v in a.items() if k not in {"status", "digest", "signature"}})
    a.update(digest=d, signature="sha256:" + d)
    return verify_approvals("id", {**evidence([a]), **tree}, [a], "required", PATHS)


def test_native_preview_replays_against_original_files_and_preserves_quote():
    from beanbench.runner import _matches_quote

    a, tree = native_action()
    assert verify_native(a, tree) == a["display"]["items"][0]["diff"]
    quote = {"source": "fixture", "effective_at": "2026-06-02T10:00:00Z"}
    assert _matches_quote(a, quote)
    assert not _matches_quote(a, {**quote, "source": "other"})
    assert not _matches_quote(a, {**quote, "effective_at": "other"})
    assert not _matches_quote(a, {"source": "fixture"})
    a["display"]["items"][0]["diff"] += " ; wrong"
    assert not _matches_quote(a, quote)


@pytest.mark.parametrize(
    "change",
    [
        "digest",
        "diff",
        "operation",
        "target",
        "precondition",
        "snapshot",
        "original",
        "binding",
        "kind",
        "count",
        "item",
    ],
)
def test_native_approvals_reject_mismatch_even_with_valid_envelope(change):
    a, tree = native_action()
    spec = a["execution_spec"]
    plan = spec["mutation_plan"]
    display = a["display"]
    if change == "digest":
        plan["output_digest"] = "0" * 64
    elif change == "diff":
        display["diff"] += "+extra\n"
    elif change == "operation":
        plan["operations"][0]["kind"] = "delete"
    elif change == "target":
        plan["preconditions"][1]["path"] = "other.beancount"
    elif change == "precondition":
        plan["preconditions"][0]["digest"] = "0" * 64
    elif change == "snapshot":
        tree["head"] = "c" * 40
    elif change == "original":
        tree["originals"][PATHS[0]] = "other"
    elif change == "binding":
        spec["runtime_binding"]["base_head_sha"] = "c" * 40
    elif change == "kind":
        display["items"][0]["kind"] = "open"
    elif change == "count":
        a["validation"]["operation_count"] = 2
    elif change == "item":
        display["items"][0]["diff"] += " ; wrong"
    with pytest.raises(EvidenceError):
        verify_native(a, tree)
