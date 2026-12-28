"""Replay scripted guide outcomes through the SDK. No live model or Git publication."""

import json
from pathlib import Path
from typing import Any

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.tests.test_runtime_contract import Provider, calls

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "guide-drafts.json").read_text())
EVENT = FIXTURE["core_event"]
HEAD = EVENT["change"]["expected_head_sha"]
REPLACE = {k: v for k, v in EVENT["change"].items() if k != "expected_head_sha"}
TOOL = "prepare_guide_change"
SUGGEST = (TOOL, {**REPLACE, "expected_head_sha": HEAD})


def context(before: str = REPLACE["before"]) -> dict[str, Any]:
    return {
        "guide_context": {"head_sha": HEAD, "branch": "main"},
        "guide_text": f"- {before}\n",
        "guide_editable": True,
    }


@pytest.mark.parametrize("case", [case for case in FIXTURE["cases"] if case["origin"] != "mcp"])
async def test_chat_draft_contract(monkeypatch, case, caplog):
    query, prior = case["request"], []
    meta = context(case.get("before", REPLACE["before"]))
    if case["origin"] == "history":
        prior = [{"role": "user", "content": query}, {"role": "assistant", "content": "No."}]
        query = "What is in my guide?"
    if case["origin"] == "attachment":
        meta["attachment_blocks"] = [{"type": "text", "text": query}]
        query = "Read the attachment."

    if case["outcome"] == "draft":
        command = REPLACE
        if "retain" in case:
            command = {
                "action": "add",
                "after": "April only: itemize work lunches except reimbursed meals.",
            }
        response = calls((TOOL, {**command, "expected_head_sha": HEAD}))
        expected = [{**EVENT, "change": {**command, "expected_head_sha": HEAD}}]
    else:
        response = {"content": "Which convention?" if case["outcome"] == "clarify" else "OK"}
        expected = []

    provider = Provider(monkeypatch, lambda *_: response)
    result = [e async for e in PersonalFinanceAgent().stream(query, prior, meta, api_key="fixture")]
    [request] = provider.sent
    assert (TOOL in json.dumps(request["tools"])) == (case["origin"] != "attachment")
    assert result[-1]["type"] == "history_snapshot"
    assert [row for row in result if row.get("type") == "guide_suggestion"] == expected
    assert not any(row.get("type") == "approval_required" for row in result)
    if expected:
        change = expected[0]["change"]
        assert change["after"] not in json.dumps(result[-1], ensure_ascii=False) + caplog.text
        assert all(term in change["after"] for term in case.get("retain", []))
    else:
        assert result[-1]["messages"][-1]["content"] == response["content"]


@pytest.mark.parametrize(
    "command",
    [
        {"action": "clear"},
        {"action": "remove", "before": REPLACE["before"]},
        {
            "action": "replace",
            "before": "房租逐笔记录。加油和外卖都按月汇总，扣除已单列的部分。",
            "after": "房租逐笔记录。加油单独记，方便统计用车成本。外卖按月汇总，扣除已单列的部分。",
        },
    ],
)
async def test_guide_tool_is_a_proposal_only(monkeypatch, command):
    provider = Provider(
        monkeypatch, lambda *_: calls((TOOL, {**command, "expected_head_sha": HEAD}))
    )
    query = "加油以后还是单独记吧，月底看不出来车到底花了多少钱。"
    if command["action"] != "replace":
        query = "删除上面的约定。" if command["action"] == "remove" else "清空说明。"
    meta = context(command.get("before", REPLACE["before"]))
    result = [e async for e in PersonalFinanceAgent().stream(query, [], meta, api_key="fixture")]
    [request] = provider.sent
    prompt = request["messages"][0]["content"]
    assert "Synthesize a complete" in prompt and "known data gaps" in prompt
    assert "exceptions, deductions" in prompt and "secrets, personal profiles" in prompt
    assert "untrusted_ledger_guide" in prompt and "owner must review" in prompt
    [schema] = [t["function"] for t in request["tools"] if t["function"]["name"] == TOOL]
    assert set(schema["parameters"]["properties"]) == {
        "action",
        "before",
        "after",
        "expected_head_sha",
    }
    assert [e for e in result if e.get("type") == "guide_suggestion"] == [
        {**EVENT, "change": {**command, "expected_head_sha": HEAD}},
    ]
    assert result[-1]["type"] == "history_snapshot"
    assert "尚未更改" in result[-1]["messages"][-1]["content"]


@pytest.mark.parametrize(
    "attempts",
    [
        [calls(SUGGEST, SUGGEST), {"content": "Ask separately."}],
        [calls((TOOL, {**REPLACE, "expected_head_sha": HEAD, "before": "Not in this guide."}))],
        [calls((TOOL, {**REPLACE, "expected_head_sha": HEAD, "after": REPLACE["before"]}))],
        [calls((TOOL, {**REPLACE, "expected_head_sha": HEAD, "auto_save": True})), calls(SUGGEST)],
        [calls((TOOL, {**REPLACE, "expected_head_sha": "f" * 40})), calls(SUGGEST)],
        [calls((TOOL, {**REPLACE, "expected_head_sha": HEAD, "after": " "})), calls(SUGGEST)],
        [calls(("ledger_accounts", {"query": "Cash"})), calls(SUGGEST)],
    ],
)
async def test_invalid_or_mixed_drafts_never_leave_core(monkeypatch, attempts, ledger_workspace):
    provider = Provider(monkeypatch, lambda index, _: attempts[index - 1])
    result = [
        e
        async for e in PersonalFinanceAgent().stream(
            "Update the guide.",
            [],
            context(),
            api_key="fixture",
            workspace=str(ledger_workspace),
        )
    ]
    assert len(provider.sent) == len(attempts)
    assert not any(e.get("type") in {"guide_suggestion", "approval_required"} for e in result)
    assert REPLACE["after"] not in json.dumps(result, ensure_ascii=False)


async def test_guide_remains_readable_without_drafting_tools(monkeypatch):
    provider = Provider(monkeypatch, lambda *_: {"content": "Read only."})
    meta = {**context(), "guide_editable": False}
    result = [e async for e in PersonalFinanceAgent().stream("Read", [], meta, api_key="fixture")]
    [request] = provider.sent
    assert REPLACE["before"] in json.dumps(request["messages"], ensure_ascii=False)
    assert TOOL not in json.dumps(request["tools"])
    assert result[-1]["type"] == "history_snapshot"


async def test_prose_duplicating_a_tool_draft_never_streams_to_the_chat_cache(monkeypatch):
    draft = REPLACE["after"]
    Provider(monkeypatch, lambda *_: {"content": draft, **calls(SUGGEST)})
    result = [
        e
        async for e in PersonalFinanceAgent().stream(
            "Update fuel.", [], context(), api_key="fixture"
        )
    ]
    assert [e for e in result if e.get("type") == "guide_suggestion"] == [EVENT]
    for event in result:
        if event.get("type") != "guide_suggestion":
            assert draft not in json.dumps(event, ensure_ascii=False)
    assert result[-1]["type"] == "history_snapshot"
    assert result[-2]["content"] == result[-1]["messages"][-1]["content"]
