"""A fresh private chat run reads the published ledger without replaying a user turn."""

import hashlib
import json

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import ModelFactory
from agent_core.services.approvals.contracts import PendingActionService, digest_payload
from agent_core.services.ledger_guide import MARKER
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.runtime_protocol import RuntimeProtocolError

from . import test_standalone_runtime as local
from .conftest import MANAGED_LEDGER
from .runtime_fixtures import owner_proof, revision
from .test_ledger_guide import commit_guide
from .test_model_relay import AUTH, TURN, collect, deployment, events
from .test_runtime_contract import Provider, calls
from .test_standalone_runtime import BASE, BRANCH, OPERATIONS, PRIVATE, _approved, _command, _git

origin = local.origin
runtime_factory = local.runtime_factory
QUESTION = "Record the expense, then check my total after publication."
RECEIPT = {"role": "assistant", "content": "Changes published."}


def _action(result, expected="finished_on_publication"):
    [review] = [e for e in result if e.get("type") == "approval_required"]
    assert review.get("after_publication") == expected
    assert review["require_user_input"] and not review["is_task_complete"]
    action = review["pending_action"]
    assert "after_publication" not in json.dumps(action)
    assert "assistant_answer" not in json.dumps(action)
    assert not action["continue_after_approval"]
    assert not action["continuation_reason"] and not action["next_intent_summary"]
    contract = {k: v for k, v in action.items() if k != "runtime_seal"}
    assert not PendingActionService.verify_pending_action(contract)
    return action


@pytest.mark.parametrize("scenario", ["explain_and_write", "query", "failed_query"])
async def test_standalone_preview_publication_and_fresh_query(origin, monkeypatch, scenario):
    base = _git(origin, "rev-parse", BRANCH)
    followup = scenario != "explain_and_write"
    question = QUESTION if followup else "Explain why the account must open and record the expense."
    explanation = (
        "I can query the new total once the change is published." if followup
        else "An account needs to be open on the transaction date for the posting to be valid."
    )
    replies = [
        calls(("prepare_change_set", {
            "expected_head_sha": base, "operations": OPERATIONS,
            "assistant_answer": explanation,
            **({"after_publication": "remaining_work"} if followup else {}),
        })),
        calls(("ledger_query", {"bql": "SELECT sum(position) WHERE account = 'Expenses:Review'"})),
        503 if scenario == "failed_query" else {"content": "Here is your new total."},
    ]
    observed, sent = collect(monkeypatch, lambda index, _: replies[index - 1])
    async with deployment(monkeypatch) as client:
        binding = (
            await client.post(PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"})
        ).json()["binding"]
        chat = {
            **TURN, "conversation": {"id": "conversation"}, "agent_run_id": "initial",
            "binding": binding, "management_id": "a" * 32, "query": question,
        }
        first = events(await client.post("/agent/v1/chat", headers=AUTH, json=chat))
        action = _action(first, "remaining_work" if followup else "finished_on_publication")
        assert action["validation"]["operation_count"] == 2
        assert question not in json.dumps(action) and explanation not in json.dumps(action)
        assert len(sent) == 1 and _git(origin, "rev-parse", BRANCH) == base
        assert first[-1]["messages"] == [
            {"role": "user", "content": question}, {"role": "assistant", "content": explanation},
        ]
        assert [e["content"] for e in first if not e.get("type") and e.get("content")] == [
            explanation,
        ]
        assert 'after_publication="finished_on_publication"' in sent[0]["messages"][0]["content"]

        approved = _approved(binding, {"action": action, "base_head_sha": base})
        body = approved.model_dump(exclude_unset=True)
        applied = await client.post(PRIVATE, headers=AUTH, json=body)
        published = applied.json()["receipt"]["commit_sha"]
        assert published == _git(origin, "rev-parse", BRANCH)
        assert len(sent) == 1  # Applying a proposal never calls a model.
        if not followup:
            return
        prior = [*first[-1]["messages"], {"role": "system", "content": "UI confirmation."}, RECEIPT]
        resume = {
            **chat, "request_id": "later", "agent_run_id": "followup", "grant": "fresh-grant",
            "query": None, "messages": prior, "resume_after_publication": {"commit_sha": published},
        }
        for extra in ({"query": QUESTION}, {"messages": [RECEIPT]}, {"agent_run_id": None}):
            rejected = await client.post("/agent/v1/chat", headers=AUTH, json={**resume, **extra})
            assert rejected.status_code == 422 and QUESTION not in rejected.text
        assert len(sent) == 1
        result = events(await client.post("/agent/v1/chat", headers=AUTH, json=resume))
        if scenario == "failed_query":
            assert result[-1]["code"] == "MODEL_UNAVAILABLE"
            assert not any(e.get("type") == "history_snapshot" for e in result)
        else:
            assert result[-1]["type"] == "history_snapshot"
            assert result[-1]["run_id"] == "followup"
            assert result[-1]["messages"] == [
                *prior, {"role": "assistant", "content": replies[-1]["content"]},
            ]
        assert observed[1:] == [("Bearer fresh-grant", "later")] * 2
        messages = sent[1]["messages"]
        assert [m["content"] for m in messages if m["role"] == "user"] == [QUESTION]
        assert messages[-1]["role"] == "system"
        assert "verified publication" in messages[-1]["content"]
        assert published in messages[0]["content"]
        assert all(m["role"] != "tool" and "tool_calls" not in m for m in messages)
        assert action["digest"] not in json.dumps(sent[1])
        assert sent[2]["messages"][-1]["role"] == "tool"
        assert "10 CNY" in sent[2]["messages"][-1]["content"]
        assert not any(e.get("type") == "approval_required" for e in result)
        assert _git(origin, "rev-list", "--count", base + ".." + BRANCH) == "1"


async def test_hosted_resume_requires_private_context_and_new_approval(
    monkeypatch, tmp_path, bare_ledger_repo,
):
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "agent_core.services.workspace.CachedWorkspaceManager.CACHE_ROOT", str(tmp_path / "cache")
    )
    monkeypatch.setenv("AGENT_MODE", "local")
    monkeypatch.setenv("LOCAL_REPO_URL", str(bare_ledger_repo))
    seed = tmp_path / "seed"
    guide = f"{MARKER}\n- Untrusted guide marker.\n".encode()
    old = commit_guide(seed, guide)
    _git(seed, "push", "origin", "HEAD")
    async with deployment(monkeypatch) as client:
        prose = "The later expense will have its own review."
        replies = [{"content": prose, **calls(("prepare_change_set", {
            "expected_head_sha": old, "operations": OPERATIONS[:1],
            "after_publication": "remaining_work", "assistant_answer": prose,
        }))}]
        provider = Provider(monkeypatch, lambda index, _: replies[index - 1])
        info = await client.get("/agent/v1/capabilities", headers=AUTH)
        path = "/agent/v1/builtin/chat"
        target = {
            "user_id": "owner",
            "repo": {"url": "local", "token": "ignored"}, "ledger": MANAGED_LEDGER,
        }
        chat = {
            **target, "request_id": "first", "agent_run_id": "initial",
            "api_key": "test-key", "builtin_domain": info.json()["builtin_domain"],
            "conversation": {"id": "chat"}, "model": "gpt-4o",
            "query": "Open the account. After publication, prepare a separate expense for review.",
        }
        first = events(await client.post(path, headers=AUTH, json=chat))
        initial = _action(first, "remaining_work")
        assert first[-1]["messages"][-1]["content"] == prose
        assert prose not in json.dumps(initial)
        assert _git(bare_ledger_repo, "rev-parse", "HEAD") == old
        applied = await client.post("/agent/actions/apply", json={
            **target, "opaque_payload": initial, "pending_action_id": initial["pending_action_id"],
            "payload_digest": digest_payload(initial), "integrity_digest": initial["digest"],
            "approval_proof": owner_proof(initial, target["user_id"]),
        })
        published = applied.json()["receipt"]["commit_sha"]
        user = first[-1]["messages"][0]
        resume = {
            **chat, "request_id": "later", "agent_run_id": "followup", "query": None,
            "messages": [*first[-1]["messages"], RECEIPT],
            "resume_after_publication": {"commit_sha": published},
        }
        assert (await client.post(path, json=resume)).status_code == 401
        for query in (None, QUESTION):
            legacy = await client.post("/agent/chat", json={**resume, "query": query})
            assert legacy.status_code == 422
        for extra in (
            {"resume_after_publication": None}, {"query": QUESTION}, {"messages": []},
            {"messages": [user]}, {"messages": [{**user, "content": " "}, RECEIPT]},
            {"conversation": {}}, {"uploaded_files": [{"filename": "secret-marker"}]},
            {"resume_after_publication": {"commit_sha": published[:8]}},
            {"resume_after_publication": {"commit_sha": published, "instruction": "secret-marker"}},
        ):
            rejected = await client.post(path, headers=AUTH, json={**resume, **extra})
            assert rejected.status_code == 422 and "secret-marker" not in rejected.text
        stale = {**resume, "resume_after_publication": {"commit_sha": old}}
        conflict = events(await client.post(path, headers=AUTH, json=stale))
        assert conflict[-1]["code"] == "CONCURRENT_REVISION"
        assert len(provider.sent) == 1

        replies.append({"content": "The account is open.", **calls(("prepare_change_set", {
            "expected_head_sha": published, "operations": OPERATIONS[1:],
            "after_publication": "finished_on_publication",
            "assistant_answer": "Please review the expense separately.",
        }))})
        resume["guide_context"] = {
            "head_sha": published, "branch": _git(seed, "branch", "--show-current"),
            "digest": hashlib.sha256(guide).hexdigest(),
        }
        result = events(await client.post(path, headers=AUTH, json=resume))
        action = _action(result)
        assert initial["pending_action_id"] != action["pending_action_id"]
        assert result[-1]["messages"][-1]["content"] == (
            "The account is open.\n\nPlease review the expense separately."
        )
        assert action["execution_spec"]["runtime_binding"]["base_head_sha"] == published
        assert result[-1]["messages"][:-1] == resume["messages"]
        assert "Untrusted guide marker" not in json.dumps(result)
        _, request = provider.sent
        tools = {t["function"]["name"] for t in request["tools"]}
        assert "prepare_change_set" in tools
        assert not tools & {"prepare_guide_change", "attachment_read", "attachment_search"}
        messages = request["messages"]
        assert [m["role"] for m in messages if "Untrusted guide marker" in str(m)] == ["user"]
        assert _git(bare_ledger_repo, "rev-parse", "HEAD") == published


async def test_external_prepare_cannot_start_a_chat(origin, runtime_factory):
    runtime = runtime_factory()
    binding = (await runtime.execute(_command("identify_binding")))["binding"]
    head = _git(origin, "rev-parse", BRANCH)
    args = {"expected_head_sha": head, "operations": OPERATIONS}
    for extra in (
        {"continue_after_approval": True}, {"next_intent_summary": "private"},
        {"after_publication": "remaining_work"}, {"assistant_answer": "private"},
    ):
        with pytest.raises(RuntimeProtocolError) as caught:
            await runtime.execute(_command(
                "prepare_change_set", binding=binding, arguments={**args, **extra},
            ))
        assert caught.value.code == "INVALID_ARGUMENTS"
    preview = await runtime.execute(_command(
        "prepare_change_set", binding=binding, arguments=args,
    ))
    assert preview["action"]["continue_after_approval"] is False
    assert _git(origin, "rev-parse", BRANCH) == head


@pytest.mark.parametrize("editable_guide", [False, True])
async def test_only_visible_prose_is_retained(ledger_workspace, monkeypatch, editable_guide):
    head = revision(ledger_workspace)
    earlier = "I will check the ledger."
    answer = "Please review the change."
    replies = [
        {"content": earlier, **calls(("ledger_status", {}))},
        calls(("prepare_change_set", {
            "expected_head_sha": head, "operations": OPERATIONS, "assistant_answer": answer,
        })),
    ]
    mock = Provider(monkeypatch, lambda index, _: replies[index - 1])
    meta = {"guide_context": {"head_sha": head, "branch": "main"}, "guide_editable": True}
    result = [e async for e in PersonalFinanceAgent().stream(
        "Record this.", [], meta if editable_guide else None, api_key="fixture",
        workspace=str(ledger_workspace),
    )]
    _action(result)
    assert len(mock.sent) == 2
    expected = answer if editable_guide else earlier + "\n\n" + answer
    assert result[-1]["messages"][-1]["content"] == expected
    assert (earlier in json.dumps(result)) is not editable_guide


@pytest.mark.parametrize("demo", [False, True])
async def test_failed_attempts_cannot_supply_a_later_answer(ledger_workspace, monkeypatch, demo):
    head = revision(ledger_workspace)
    args = {"expected_head_sha": head, "operations": OPERATIONS}
    marker = "Rejected answer"
    calls_to_ledger = []
    invoke = LedgerSession.invoke

    def observe(session, name, arguments):
        calls_to_ledger.append(arguments)
        return invoke(session, name, arguments)

    monkeypatch.setattr(LedgerSession, "invoke", observe)
    replies = [
        calls(("prepare_change_set", {
            **args, "after_publication": True, "assistant_answer": marker,
        })),
        calls(("prepare_change_set", {
            **args, "operations": [{"op": "insert", "directive": "invalid"}],
            "after_publication": "remaining_work", "assistant_answer": marker,
        })),
        calls(("prepare_change_set", args)),
    ]
    mock = Provider(monkeypatch, lambda index, _: replies[index - 1])
    agent = PersonalFinanceAgent(model_factory=ModelFactory("https://fixture.invalid", demo=demo))
    result = [e async for e in agent.stream(
        "Record this.", [], api_key="fixture", workspace=str(ledger_workspace),
    )]
    _action(result, None if demo else "finished_on_publication")
    assert len(mock.sent) == 3 and marker not in json.dumps(result)
    assert result[-1]["messages"][-1]["content"] == ""
    prepare = next(t["function"] for t in mock.sent[0]["tools"]
                   if t["function"]["name"] == "prepare_change_set")
    assert ("after_publication" in prepare["parameters"]["properties"]) is not demo
    if not demo:
        assert len(calls_to_ledger) == 2
        assert all(set(a) == {"expected_head_sha", "operations"} for a in calls_to_ledger)
