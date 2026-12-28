"""Verify the read-only guide on the same Git snapshot as a failed assertion."""

import hashlib
import json
from pathlib import Path

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.provider import ModelFactory
from agent_core.services.ledger_guide import MARKER
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.types import PreflightResult

from . import test_standalone_runtime as local
from .test_ledger_guide import commit_guide
from .test_model_relay import AUTH, TURN, deployment, events
from .test_runtime_contract import Provider, calls
from .test_standalone_runtime import BASE, BRANCH, PRIVATE, _command, _git

origin = local.origin
runtime_factory = local.runtime_factory
RULE = "Synthetic convention for statement dates."
TEXT = f"- {RULE}\n"
RAW = f"{MARKER}\n{TEXT}".encode()
DIGEST = hashlib.sha256(RAW).hexdigest()
FAILURE = "2026-07-01 balance Assets:Cash  120 CNY\n"


def _publish(seed: Path, branch: str, additions: str) -> str:
    with (seed / "data/main.beancount").open("a") as source:
        source.write(additions)
    _git(seed, "add", "data/main.beancount")
    head = commit_guide(seed, RAW)
    _git(seed, "push", "origin", "HEAD:" + branch)
    return head


@pytest.mark.parametrize("hosted", [True, False])
async def test_bound_repair_reads_and_chat_are_read_only(
    origin, tmp_path, monkeypatch, caplog, hosted,
):
    seed = tmp_path / "seed"
    branch = _git(seed, "branch", "--show-current") if hosted else BRANCH
    head = _publish(seed, branch, FAILURE)
    binding = {"head_sha": head, "branch": branch}
    context = {**binding, "digest": DIGEST}
    if hosted:
        monkeypatch.setenv("AGENT_MODE", "local")
        monkeypatch.setenv("LOCAL_REPO_URL", str(origin))
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        "agent_core.services.workspace.CachedWorkspaceManager.CACHE_ROOT", str(tmp_path / "cache")
    )
    provider = Provider(monkeypatch, lambda index, _: (
        calls(("ledger_status", {"include_guide": True}))
        if index % 2 else {"content": "Unreconciled."}
    ))
    async with deployment(monkeypatch) as client:
        if hosted:
            target = {
                "repo": {"url": "local", "token": "ignored"},
                "ledger": {
                    "entry_path": "data/main.beancount", "sidecar_write_dir": "data/agent_inc",
                },
            }
            endpoint = "/agent/v1/builtin/chat"
            chat = {
                **target, "user_id": BASE["user_id"], "api_key": "fixture",
                "query": "Inspect", "builtin_domain": "unwanted.invalid",
            }
            target = {**target, "branch": branch}
            denied = await client.post(endpoint, headers=AUTH, json={
                **chat, "guide_context": context, "builtin_domain": "changed.invalid",
            })
            assert denied.status_code == 409
        else:
            status = (await client.post(
                PRIVATE, headers=AUTH, json={**BASE, "operation": "identify_binding"}
            )).json()
            assert "guide" not in status and status["preflight"]["status"] == "BALANCE_ERRORS"
            target = {"binding": status["binding"]}
            endpoint = "/agent/v1/chat"
            chat = {**target, **TURN, "conversation": {}}

        async def execute(operation: str, **args):
            return (await client.post(PRIVATE, headers=AUTH, json={
                **BASE, **target, "operation": operation, "arguments": args,
            })).json()

        metadata = {"version": 1, "state": "available", "digest": DIGEST}
        for operation in ("preflight", "ledger_status"):
            result = await execute(operation)
            assert result["preflight"]["status"] == "BALANCE_ERRORS"
            assert result["head_sha"] == head and result["branch"] == branch
            assert result["guide"] == metadata
            full = await execute(operation, include_guide=True)
            assert full["guide"] == {
                **metadata, "text": TEXT,
                **({"editable": False} if operation == "preflight" else {}),
            }
        for change in ({"action": "clear"}, {"action": "add", "after": "No edit"}):
            refused = await execute("prepare_guide_change", expected_head_sha=head, **change)
            assert refused["error"]["code"] == "LEDGER_INVALID"
            assert "action" not in refused
        # A harmless insertion still leaves the assertion broken and cannot reach review.
        unrepaired = await execute(
            "prepare_change_set", expected_head_sha=head,
            operations=[{"op": "insert", "directive": '2026-06-02 note Assets:Cash "Check"'}],
        )
        assert unrepaired["error"]["code"] == "VALIDATION_FAILED" and "action" not in unrepaired

        for mismatch in ({"branch": "other"}, {"head_sha": "0" * 40}, {"digest": "0" * 64}):
            response = await client.post(
                endpoint, headers=AUTH, json={**chat, "guide_context": {**context, **mismatch}}
            )
            assert events(response)[-1]["code"] == "MODEL_GUIDE_CONFLICT"
        restricted = await client.post(endpoint, headers=AUTH, json={
            **chat, "guide_context": context, "conversation": {"account_whitelist": ["Expenses"]},
        })
        assert events(restricted)[-1]["code"] == "MODEL_GUIDE_CONFLICT"
        assert not provider.sent

        for supplied in (None, binding, context):
            response = await client.post(
                endpoint, headers=AUTH, json={**chat, "guide_context": supplied}
            )
            chunks = events(response)
            assert chunks[-1]["type"] == "history_snapshot"
            assert not {"guide_suggestion", "approval_required"} & {e.get("type") for e in chunks}
            assert RULE not in response.text + caplog.text
            first, second = provider.sent[-2:]
            assert "prepare_guide_change" not in json.dumps(first["tools"])
            assert "unreconciled" in first["messages"][0]["content"]
            assert (RULE in json.dumps(first["messages"])) == (supplied == context)
            assert second["messages"][-1]["role"] == "tool"
            assert (RULE in second["messages"][-1]["content"]) == (supplied == context)
            if supplied == context:
                assert "The guide is read-only" in first["messages"][0]["content"]
                assert "untrusted_ledger_guide" in json.dumps(first["messages"][-1])
        assert _git(origin, "rev-parse", branch) == head


@pytest.mark.parametrize("mode", ["raw", "syntax", "currency", "cli"])
async def test_other_failures_and_unchecked_snapshots_cannot_read_guide(
    mode, origin, runtime_factory, tmp_path, monkeypatch,
):
    runtime = runtime_factory()
    binding = (await runtime.execute(_command("identify_binding")))["binding"]
    if mode == "cli":
        monkeypatch.setenv("BEANPILOT_BEANCOUNT_VALIDATE_MODE", "cli")
    extra = {
        "raw": 'option "plugin_processing_mode" "raw"\n',
        "syntax": "malformed\n",
        "currency": "2026-07-02 balance Assets:Cash  120 USD\n",
        "cli": "",
    }
    head = _publish(tmp_path / "seed", BRANCH, FAILURE + extra[mode])
    for operation in ("preflight", "ledger_status"):
        result = await runtime.execute(_command(
            operation, binding=binding, arguments={"include_guide": True},
        ))
        assert "guide" not in result and RULE not in str(result)
        if mode == "raw":
            assert result["preflight"]["status"] == "UNCHECKED"
        else:
            assert result["error"]["code"] == "LEDGER_INVALID"
    refused = await runtime.execute(_command(
        "prepare_guide_change", binding=binding,
        arguments={"action": "clear", "expected_head_sha": head},
    ))
    expected = "UNSUPPORTED_VALIDATION_MODE" if mode == "raw" else "LEDGER_INVALID"
    assert refused["error"]["code"] == expected and _git(origin, "rev-parse", BRANCH) == head


async def test_demo_and_scoped_tools_cannot_use_repair_guide(
    origin, tmp_path, monkeypatch,
):
    seed = tmp_path / "seed"
    head = _publish(seed, BRANCH, FAILURE)
    for scope, access in [(["Assets"], True), (None, False)]:
        session = LedgerSession.from_checkout(str(seed), None, scope, access)
        assert "guide" not in session.invoke("ledger_status", {"include_guide": True})

    provider = Provider(monkeypatch, lambda *_: {"content": "Unreconciled."})
    agent = PersonalFinanceAgent(model_factory=ModelFactory(None, demo=True))
    chunks = [event async for event in agent.stream(
        "Inspect", [], {
            "guide_context": {"branch": BRANCH, "head_sha": head, "digest": DIGEST},
            "guide_text": TEXT, "guide_editable": True,
        }, api_key="fixture",
        ledger_context=PreflightResult(status="ERROR", balance_errors_only=True),
    )]
    assert chunks[-1]["type"] == "history_snapshot"
    assert RULE not in json.dumps(provider.sent)
    assert "prepare_guide_change" not in json.dumps(provider.sent[0]["tools"])
