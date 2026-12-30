"""Private, request-local chat details and the ordinary metadata-only stream."""

import json
import logging
import subprocess
from pathlib import Path

import pytest
from pydantic import TypeAdapter
from pydantic_ai.messages import ToolCallPart, ToolReturnPart

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import ModelFactory
from agent_core.services.activity import ActivityEmitter
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.runtime import PrivateLedgerRuntime
from agent_core.services.types import LedgerConfig
from agent_core.workflow.tool_details import ToolDetails

from . import test_standalone_runtime as local
from .conftest import MANAGED_LEDGER
from .runtime_fixtures import revision
from .test_model_relay import AUTH, TURN, collect, deployment, events
from .test_runtime_contract import Provider, calls
from .test_standalone_runtime import BASE, BRANCH, OPERATIONS, PRIVATE

origin = local.origin
Event = dict[str, object]
_record = TypeAdapter(Event).validate_python
_records = TypeAdapter(list[Event]).validate_python
OPT_IN = {**AUTH, "X-Beanpilot-Tool-Detail": "1"}
RUN = "test-run"
SUMMARIES = [
    {"op": "insert", "date": "2026-05-01", "kind": "open", "accounts": ["Expenses:Review"]},
    {
        "op": "insert", "date": "2026-05-12", "kind": "transaction",
        "accounts": ["Assets:Cash", "Expenses:Review"],
    },
]


def _rows(page: object) -> list[Event]:
    return _records(_record(page)["rows"], strict=True)


def _details(chunks: list[Event]) -> list[Event]:
    activities = {e["sequence"]: e for e in chunks if e.get("type") == "activity"}
    details = [e for e in chunks if e.get("type") == "tool_detail"]
    for event in details:
        assert event["version"] == 1 and event["run_id"] == RUN
        start, end = activities[event["start_sequence"]], activities[event["end_sequence"]]
        assert isinstance(start["sequence"], int) and isinstance(end["sequence"], int)
        assert start["sequence"] < end["sequence"]
        assert start["state"] == "started"
        assert end["state"] == ("failed" if event["outcome"] == "failed" else "completed")
        for activity in (start, end):
            assert activity["run_id"] == RUN and activity["category"] == "tool"
            assert activity["task_id"] == f"tool_{event['tool_name']}"
            assert activity["display_key"] == f"agent.tool.{event['tool_name']}.{activity['state']}"
            assert "arguments" not in activity and "result" not in activity
        assert chunks.index(end) < chunks.index(event)
    return details


async def _run(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, replies: list[Event],
    *, demo: bool = False, **meta: object,
) -> tuple[list[Event], list[Event]]:
    sent: list[Event] = []

    def reply(index: int, payload: Event) -> Event:
        sent.append(payload)
        return replies[index - 1]

    _ = Provider(monkeypatch, reply)
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None, demo=demo))
    result = [e async for e in agent.stream(
        "question", [], api_key="fixture", workspace=str(workspace),
        conversation_meta={"tool_details": True, **meta}, activity_emitter=ActivityEmitter(RUN),
    )]
    return result, sent


def test_same_name_reverse_completion_and_mismatched_results() -> None:
    details = ToolDetails(ActivityEmitter(RUN))
    name = "ledger_query"
    chunks: list[Event] = []
    for key, query in (("private-1", "SELECT balance"), ("private-2", "SELECT date")):
        part = ToolCallPart(name, json.dumps({"bql": query}), tool_call_id=key)
        chunks.extend(details.started(part))
    for tool, key in (("ledger_accounts", "private-1"), (name, "unrelated")):
        assert not list(details.returned(ToolReturnPart(tool, {}, tool_call_id=key)))
    for index, row in ((2, {"date": "2026-04-04"}), (1, {"balance": "99 USD"})):
        result = ToolReturnPart(
            name, {"status": "ok", "rows": [row]}, tool_call_id=f"private-{index}",
        )
        chunks.extend(details.returned(result))
        assert not list(details.returned(result))
    second, first = _details(chunks)
    assert first["start_sequence"] == 1 and first["end_sequence"] == 4
    assert second["start_sequence"] == 2 and second["end_sequence"] == 3
    assert first["arguments"] == {"bql": "SELECT balance"}
    assert _rows(first["result"]) == [{"balance": "99 USD"}]
    assert second["arguments"] == {"bql": "SELECT date"}
    assert _rows(second["result"]) == [{"date": "2026-04-04"}]
    assert "private-" not in str(chunks)


def _project(name: str, args: Event | str, result: object) -> Event:
    details = ToolDetails(ActivityEmitter(RUN))
    start = ToolCallPart(name, args, tool_call_id="canary-id")
    end = ToolReturnPart(name, result, tool_call_id=start.tool_call_id)
    detail, = _details([*details.started(start), *details.returned(end)])
    assert json.dumps(detail, allow_nan=False).encode()
    return detail


def test_directive_list_and_detail_never_expose_source_summaries(ledger_workspace: Path) -> None:
    with (ledger_workspace / "data/agent_inc/main.beancount").open("a") as source:
        _ = source.write(
            "\n2026-03-01 open Assets:Sample CNY ; canary comment\n"
            + '2026-03-02 note Assets:Sample "canary note"\n'
        )
    head = revision(ledger_workspace)
    session = LedgerSession(str(ledger_workspace), LedgerConfig(), head, "main")
    args: Event = {"account": "Assets:Sample"}
    page = session.invoke("ledger_directives", args)
    rows = _rows(page)
    assert {row["kind"] for row in rows} == {"open", "note"}
    listing = _project("ledger_directives", args, page)
    for row, projected in zip(rows, _rows(listing["result"]), strict=True):
        assert isinstance(row["summary"], str) and "canary" in row["summary"]
        search: Event = {**args, "text": row["summary"]}
        match = session.invoke("ledger_directives", search)
        assert len(_rows(match)) == 1
        filtered = _project("ledger_directives", search, match)
        assert filtered["arguments"] == args
        assert filtered["truncated"] and "canary" not in str(filtered)
        copied = _project("ledger_accounts", {"query": row["summary"]}, {"status": "ok"})
        assert copied["truncated"] and copied["arguments"] == {}
        safe = {key: row[key] for key in ("kind", "date", "editable")}
        assert projected == safe
        ref = {"ref": row["ref"]}
        result = session.invoke("ledger_get_directive", ref)
        summary = _record(result["entry"])["summary"]
        assert isinstance(summary, str) and "canary" in summary
        detail = _project("ledger_get_directive", ref, result)
        assert _record(detail["result"])["entry"] == {**safe, "accounts": ["Assets:Sample"]}
        assert "canary" not in str([listing, detail])


@pytest.mark.parametrize("sql", [
    "SELECT meta('label') AS total",
    "SELECT entry_meta('label') AS total",
    "SELECT any_meta('label') AS total",
    "SELECT open_meta(account, 'label') AS total",
    "SELECT CURRENCY_META(currency, 'label') AS total",
    "SELECT commodity_meta(currency, 'label') AS total",
    "SELECT new_type_meta('label') AS total",
    "SELECT comment AS total FROM #notes",
    'SELECT comment AS total FROM "notes"',
])
def test_private_queries_keep_counts_and_independent_simulation_results(sql: str) -> None:
    page = {"count": 1, "rows": [{"total": "canary value"}]}
    impact = {"positions": {"total": 2}}
    read = _project("ledger_query", {"bql": sql}, {"status": "ok", **page})
    simulate = _project("ledger_simulate", {"bql": sql, "operations": []}, {
        "status": "ok", "query": page, "impact": impact,
    })
    failed = _project("ledger_query", {"bql": sql}, {
        "status": "repairable_error", "error": "BQL_FAILED",
    })
    assert read["arguments"] == failed["arguments"] == {}
    assert read["result"] == {"status": "ok", "count": 1}
    assert simulate["arguments"] == {"operations": []}
    assert simulate["result"] == {"status": "ok", "query": {"count": 1}, "impact": impact}
    assert failed["outcome"] == "failed"
    for detail in (read, simulate, failed):
        assert detail["truncated"] and "canary" not in str(detail) and "SELECT" not in str(detail)


def test_unknown_nested_data_secrets_and_unsafe_columns_never_escape() -> None:
    extra = {
        "signature": "canary", "reasoning_content": "canary", "metadata": {"secret": "canary"},
        "pending_action": {"execution_spec": "canary"}, "source_path": "canary",
        "api_key": "canary", "authorization": "canary", "grant": "canary",
    }
    data = {"status": "ok", **extra, "rows": [{
        **extra, "account": "Assets:Cash", "balance": "99 USD", "asset_total": "99 USD",
        "date": {"secret": "canary"}, "constructor": "canary", "__proto__": "canary",
        "row_id": "canary", "amount": "\ud800canary", "payee": "/tmp/canary",
        "narration": "sk-canary", "position": "Bearer canary", "value": "canary\nline",
        "currency": '{"raw":"canary"}', "weight": ["canary"], "cost": "canary.beancount",
    }]}
    detail = _project("ledger_query", {"bql": "SELECT account", **extra}, data)
    assert detail["arguments"] == {"bql": "SELECT account"}
    assert _rows(detail["result"]) == [{
        "account": "Assets:Cash", "balance": "99 USD",
        "cells": [{"column": "asset_total", "value": "99 USD"}],
    }]
    assert detail["truncated"] and "canary" not in str(detail)
    for sql in ("SELECT meta('note') AS total", "SELECT 'sk-canary' AS total"):
        hidden = _project("ledger_query", {"bql": sql}, data)
        assert hidden["arguments"] == {} and hidden["result"] == {"status": "ok"}
        assert hidden["truncated"]
    for fault in (
        "canary", {"status": "repairable_error", "error": "canary", "remediation": "canary"},
    ):
        failed = _project("ledger_accounts", "{canary broken json", fault)
        assert failed["arguments"] == failed["result"] == {}
        assert failed["outcome"] == "failed" and "canary" not in str(failed)


@pytest.mark.parametrize("line", [
    '2026-3-1 note Assets:Sample "canary"', '2026-03-26 ? "canary"',
    '2026-03-26 P "canary"', '2026-03-26 # "canary"', '2026-03-26* "canary"',
])
def test_source_pasted_into_account_search_is_omitted(line: str) -> None:
    detail = _project("ledger_accounts", {"query": line}, {"status": "ok"})
    assert detail["truncated"] and detail["arguments"] == {}


def test_private_tool_fields_stay_out_of_each_projection() -> None:
    for name in ("attachment_search", "attachment_read"):
        detail = _project(name, {"attachment_id": "att_1", "query": "canary"}, {
            "status": "SUCCESS", "content": "canary", "matches": [{"text": "canary"}],
            "filename": "canary", "query": "canary", "end_line": 4, "match_count": 2,
        })
        assert detail["arguments"] == {"attachment_id": "att_1"}
        assert detail["truncated"]
        assert detail["result"] == (
            {"status": "SUCCESS", "match_count": 2} if name == "attachment_search"
            else {"status": "SUCCESS", "end_line": 4}
        )
    status = _project("ledger_status", {"include_guide": True}, {
        "status": "ok", "head_sha": "canary", "branch": "canary", "guide": {"text": "canary"},
        "preflight": {"status": "CLEAN"}, "ledger": {"entry_path": "canary", "as_of": "2026-01-01"},
    })
    assert "canary" not in str(status)
    assert _record(status["result"])["preflight"] == {"status": "CLEAN"}
    price = _project("market_fetch_price", {"instrument": "EUR/USD"}, {
        "status": "SUCCESS", "instrument": "EUR/USD", "price": float("nan"),
        "error_message": "canary",
    })
    assert price["result"] == {"status": "SUCCESS", "instrument": "EUR/USD"}
    assert price["truncated"]


@pytest.mark.parametrize("large", [True, False])
def test_byte_count_and_row_caps_leave_public_activities_intact(large: bool) -> None:
    details = ToolDetails(ActivityEmitter(RUN))
    row = {"account": "Assets:Cash", "narration": "中 " * 400 if large else "note"}
    content = {"status": "ok", "count": 100, "rows": [row] * 100}
    chunks: list[Event] = []
    for i in range(40):
        start = ToolCallPart("ledger_query", {"bql": "SELECT narration"}, tool_call_id=f"i{i}")
        end = ToolReturnPart("ledger_query", content, tool_call_id=start.tool_call_id)
        chunks.extend(details.started(start))
        chunks.extend(details.returned(end))
    projected = _details(chunks)
    assert len(chunks) - len(projected) == 80
    assert 0 < len(projected) < 32 if large else len(projected) == 32
    sizes = [len(json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode())
             for d in projected]
    assert max(sizes) <= 16 * 1024 and sum(sizes) <= 128 * 1024
    for event in projected:
        rows = _rows(event["result"])
        assert event["truncated"] and _record(event["result"])["count"] == 100
        assert 0 < len(rows) <= 32 and rows == [row] * len(rows)


@pytest.mark.parametrize("fallback", [False, True])
async def test_failure_retry_then_exact_deferred_preview(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch, fallback: bool,
) -> None:
    head = revision(ledger_workspace)
    args = {
        "expected_head_sha": head, "operations": OPERATIONS, "assistant_answer": "Private prose",
        "after_publication": "remaining_work",
    }
    replies = [
        *([{}] if fallback else []),
        calls(("prepare_change_set", {**args, "expected_head_sha": "0" * 40})),
        calls(("prepare_change_set", args)),
    ]
    chunks, requests = await _run(ledger_workspace, monkeypatch, replies)
    assert chunks[-1]["type"] == "history_snapshot" and len(requests) == len(replies)
    failed, proposed = _details(chunks)
    assert failed["outcome"] == "failed"
    assert failed["result"] == {"status": "repairable_error", "error": "CONCURRENT_REVISION"}
    assert proposed["outcome"] == "approval_required"
    assert proposed["arguments"] == {"operations": SUMMARIES}
    result = _record(proposed["result"])
    assert result["items"] == [
        {"kind": "open", "type": "insert"}, {"kind": "transaction", "type": "insert"},
    ]
    validation = _record(result["validation"])
    assert validation["status"] == "validated"
    assert validation["operation_count"] == 2
    approval, = [e for e in chunks if e.get("type") == "approval_required"]
    assert chunks.index(approval) < chunks.index(proposed)
    assert approval["after_publication"] == "remaining_work"
    assert revision(ledger_workspace) == head
    for marker in (
        head, "Private prose", "after_publication", "remaining_work", "execution_spec", "digest",
        "Synthetic expense", "pending_action", "directive", "base_head_sha",
    ):
        assert marker not in str([proposed, failed])
    assert "tool_detail" not in str(requests) and "tool_detail" not in str(chunks[-1])


async def test_simulation_exposes_typed_impacts_and_aliases_without_source(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    head = revision(ledger_workspace)
    sql = "SELECT account, sum(position) AS new_total GROUP BY account"
    args = {"expected_head_sha": head, "operations": OPERATIONS, "bql": sql}
    chunks, _ = await _run(ledger_workspace, monkeypatch, [
        calls(("ledger_simulate", args)), {"content": "Done"},
    ])
    detail, = _details(chunks)
    assert detail["arguments"] == {"operations": SUMMARIES, "bql": sql}
    assert detail["outcome"] == "returned"
    result = _record(detail["result"])
    assert _record(result["validation"])["status"] == "validated"
    positions = _record(_record(result["impact"])["positions"])
    assert positions["total"] == 2
    change = next(row for row in _rows(positions) if row["account"] == "Expenses:Review")
    assert change["before"] == "0" and change["after"] == change["delta"] == "10"
    assert {"account": "Expenses:Review", "cells": [
        {"column": "new_total", "value": "10 CNY"},
    ]} in _rows(result["query"])
    assert all(marker not in str(detail) for marker in ("Synthetic expense", "directive", head))
    assert not any(e.get("type") == "approval_required" for e in chunks)
    assert revision(ledger_workspace) == head


@pytest.mark.parametrize("draft", [True, False])
async def test_only_visible_guide_draft_is_a_suggestion(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch, draft: bool,
) -> None:
    head = revision(ledger_workspace)
    args = {"expected_head_sha": head, "action": "add", "after": "Private guide body."}
    replies = [calls(("prepare_guide_change", args))]
    if not draft:
        replies.insert(0, calls(("ledger_status", {})))
    chunks, _ = await _run(
        ledger_workspace, monkeypatch, replies, guide_context={"head_sha": head, "branch": "main"},
        guide_editable=True,
    )
    assert chunks[-1]["type"] == "history_snapshot"
    detail = _details(chunks)[-1]
    assert detail["arguments"] == {"action": "add"} and detail["result"] == {}
    assert detail["outcome"] == ("guide_suggestion" if draft else "failed")
    assert any(e.get("type") == "guide_suggestion" for e in chunks) == draft
    assert "Private guide" not in str(detail)


async def test_sdk_retry_omits_raw_feedback_and_no_detail_for_demo(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = revision(ledger_workspace)
    replies: list[Event] = [
        calls(("attachment_search", {"query": "Private attachment query"})),
        calls(("attachment_search", {
            "attachment_id": "att_0", "query": "Private attachment query", "max_matches": 3,
        })),
        {"content": "Done"},
    ]
    chunks, _ = await _run(ledger_workspace, monkeypatch, replies)
    rejected, missing = _details(chunks)
    assert rejected["outcome"] == "failed" and rejected["result"] == {}
    assert rejected["truncated"] and rejected["arguments"] == {}
    assert missing["arguments"] == {"attachment_id": "att_0", "max_matches": 3}
    assert missing["outcome"] == "failed"
    assert "Private attachment" not in str(chunks)
    for mode in ({"demo": True}, {"tool_details": False}):
        chunks, _ = await _run(
            ledger_workspace, monkeypatch, [calls(("ledger_status", {})), {"content": "Done"}],
            **mode,
        )
        assert not _details(chunks)
        assert any(c.get("category") == "tool" for c in chunks)


async def test_fatal_does_not_invent_preview_or_echo_error(
    ledger_workspace: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def rejected(*_args: object) -> None:
        raise ValueError("private raw failure")

    monkeypatch.setattr(LedgerSession, "invoke", rejected)
    args = {"expected_head_sha": revision(ledger_workspace), "operations": OPERATIONS}
    chunks, _ = await _run(ledger_workspace, monkeypatch, [calls(("prepare_change_set", args))])
    assert chunks[-1]["type"] == "fatal"
    failed, = _details(chunks)
    assert failed["outcome"] == "failed" and failed["result"] == {}
    assert "private raw failure" not in str(chunks) + caplog.text
    assert "approval_required" not in str(chunks)


async def test_private_relay_opt_in_and_sealing_failure(
    origin: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def branch_revision() -> str:
        return subprocess.check_output(["git", "rev-parse", BRANCH], cwd=origin, text=True).strip()

    head = branch_revision()
    caplog.set_level(logging.INFO)

    def reply(_index: int, _payload: Event) -> Event:
        return calls(("prepare_change_set", {"expected_head_sha": head, "operations": OPERATIONS}))

    sent: list[Event] = collect(monkeypatch, reply)[1]
    async with deployment(monkeypatch) as client:
        identity = await client.post(
            PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"},
        )
        binding = _record(identity.json())["binding"]
        chat = {
            **TURN, "conversation": {"id": "test"}, "agent_run_id": RUN,
            "binding": binding, "management_id": "a" * 32,
        }
        path = "/agent/v1/chat"
        denied = await client.post(path, headers={"X-Beanpilot-Tool-Detail": "1"}, json=chat)
        assert denied.status_code == 401
        for headers in (AUTH, {**AUTH, "X-Beanpilot-Tool-Detail": "2"}):
            assert not _details(events(await client.post(path, headers=headers, json=chat)))
        response = await client.post(path, headers=OPT_IN, json=chat)
        assert response.headers["cache-control"] == "no-store"
        chunks = _records(events(response), strict=True)
        detail, = _details(chunks)
        assert detail["outcome"] == "approval_required" and "runtime_seal" not in str(detail)
        assert len(sent) == 3 and all(s["messages"] == sent[0]["messages"] for s in sent)
        assert "Synthetic expense" not in caplog.text and "tool_detail" not in caplog.text

        def fail(*_args: object, **_kwargs: object) -> None:
            raise ValueError("private seal failure")

        monkeypatch.setattr(PrivateLedgerRuntime, "seal_chat_preview", fail)
        lost = events(await client.post(path, headers=OPT_IN, json=chat))
        assert lost[-1]["type"] == "fatal" and not _details(lost)
        assert "private seal failure" not in str(lost) + caplog.text
        assert branch_revision() == head


async def test_hosted_opt_in_never_reaches_unversioned_chat(
    tmp_path: Path, bare_ledger_repo: Path, monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def skip_dotenv(*_args: object, **_kwargs: object) -> None:
        pass

    monkeypatch.setattr("dotenv.load_dotenv", skip_dotenv)
    monkeypatch.setattr(
        "agent_core.services.workspace.CachedWorkspaceManager.CACHE_ROOT", str(tmp_path / "cache")
    )
    monkeypatch.setenv("AGENT_MODE", "local")
    monkeypatch.setenv("LOCAL_REPO_URL", str(bare_ledger_repo))
    caplog.set_level(logging.INFO)
    async with deployment(monkeypatch) as client:
        sql = "SELECT account, sum(position) AS balance GROUP BY account"
        sent: list[Event] = []

        def reply(index: int, payload: Event) -> Event:
            sent.append(payload)
            return calls(("ledger_query", {"bql": sql})) if index % 2 else {"content": "Done"}

        _ = Provider(monkeypatch, reply)
        info = await client.get("/agent/v1/capabilities", headers=AUTH)
        chat = {
            "repo": {"url": "local", "token": "ignored"}, "ledger": MANAGED_LEDGER,
            "user_id": "owner", "api_key": "test", "builtin_domain": info.json()["builtin_domain"],
            "query": "Check totals", "agent_run_id": RUN, "conversation": {"id": "chat"},
        }
        legacy = events(await client.post("/agent/chat", headers=OPT_IN, json=chat))
        path = "/agent/v1/builtin/chat"
        ordinary = events(await client.post(path, headers=AUTH, json=chat))
        assert not _details(legacy) and not _details(ordinary)
        private = _records(events(await client.post(path, headers=OPT_IN, json=chat)), strict=True)
        detail, = _details(private)
        assert detail["arguments"] == {"bql": sql} and detail["outcome"] == "returned"
        rows = _rows(detail["result"])
        assert _record(detail["result"])["count"] == len(rows) > 0
        assert all(set(r) == {"account", "balance"} for r in rows)
        assert sql not in caplog.text and "Assets:Cash" not in caplog.text
        assert sql not in str(private[-1]) and "tool_detail" not in str(sent)
