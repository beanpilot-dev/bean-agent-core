"""The workflow consumes a bound runtime and exposes no host credentials."""

import ast
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai import ApprovalRequired

from agent_core.services.ledger_tools import catalog
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.types import LedgerConfig
from agent_core.tests.runtime_fixtures import revision
from agent_core.tests.test_approval_artifacts import context
from agent_core.workflow.attachments import attachment_read, attachment_search
from agent_core.workflow.tools import MODEL_TOOLS, invoke


async def test_port_context_and_limits(ledger_workspace):
    ctx = context(ledger_workspace)
    head = revision(ledger_workspace)
    config = LedgerConfig()
    factory = Mock(wraps=LedgerSession.from_checkout)
    ctx.deps.ports = replace(ctx.deps.ports, open_ledger=factory)
    ctx.deps.ledger_config = config
    ctx.deps.whitelist = ["Assets"]
    assert (await invoke(ctx, "ledger_accounts", {"query": "Cash"}))["head_sha"] == head
    assert (await invoke(ctx, "ledger_query", {"bql": "SELECT account"}))["count"] > 0
    assert (await invoke(ctx, "ledger_accounts", {"query": "Cash", "limit": 999}))[
        "error"
    ] == "INVALID_ARGUMENTS"
    assert (await invoke(ctx, "ledger_accounts", {"query": "Dining"}))["rows"][0][
        "within_conversation_scope"
    ] is False
    factory.assert_called_once_with(str(ledger_workspace), config, ["Assets"], False)
    ctx.deps.allowed_tools = frozenset({"ledger_accounts"})
    with pytest.raises(ValueError):
        await invoke(ctx, "ledger_inventory", {"account": "Assets:Cash"})


@pytest.mark.parametrize("delete", [False, True])
async def test_search_exact_lookup_and_proposed_edit(ledger_workspace, delete):
    head = revision(ledger_workspace)
    ctx = context(ledger_workspace)
    args = {"kind": "transaction", "text": "Lunch"}
    (row,) = (await invoke(ctx, "ledger_directives", args))["rows"]
    detail = (await invoke(ctx, "ledger_get_directive", {"ref": row["ref"]}))["entry"]
    assert detail["editable"] and "revision" not in row
    replacement = detail["directive"].replace("Lunch", "Dinner")
    op = {
        "op": "delete" if delete else "replace",
        "ref": row["ref"],
        "revision": detail["revision"],
        "reason": "reviewed",
        **({} if delete else {"directive": replacement}),
    }
    with pytest.raises(ApprovalRequired):
        await invoke(ctx, "prepare_change_set", {"operations": [op], "expected_head_sha": head})
    action = ctx.deps.actions["host"]
    assert action["policy"]["requires_elevated_review"]
    item = action["display"]["items"][0]
    assert item["old_directive"] == detail["directive"]
    assert item["review_reason"] == "reviewed"
    if not delete:
        assert item["new_directive"] == replacement.strip()


async def test_bql_and_validation_errors_do_not_echo_sensitive_inputs(ledger_workspace):
    revision(ledger_workspace)
    ctx = context(ledger_workspace)
    result = await invoke(ctx, "ledger_query", {"bql": "SELECT private_marker"})
    assert result["error"] == "BQL_FAILED" and "private_marker" not in str(result)
    trial = await invoke(
        ctx,
        "ledger_simulate",
        {
            "operations": [
                {
                    "op": "insert",
                    "directive": "2026-01-01 open Assets:Cash",
                }
            ]
        },
    )
    assert trial["validation"]["status"] == "failed"
    assert trial["impact"] is None
    assert ledger_workspace.as_posix() not in str(trial)


def test_injected_dependencies_are_hidden_from_model_schemas() -> None:
    assert set(catalog.LEDGER_TOOLS) <= {t.name for t in MODEL_TOOLS}
    for tool in MODEL_TOOLS:
        fields = set(tool.function_schema.json_schema["properties"])
        assert fields.isdisjoint({"config", "ctx", "workspace", "ports", "actions"})
        assert not tool.requires_approval


async def test_attachment_tools_use_default_null_adapter_and_current_store(tmp_path):
    from agent_core.services.uploaded_files import AttachmentStore, UploadedFile

    ctx = context(tmp_path)
    missing = await attachment_read(ctx, "att_0")
    assert missing["status"] == "ERROR"
    assert missing["error_code"] == "ATTACHMENT_NOT_FOUND"
    uploaded = UploadedFile("statement.csv", b"date,payee\n2026-03-01,Cafe\n")
    with AttachmentStore([uploaded]) as store:
        ctx.deps.ports = replace(ctx.deps.ports, attachments=store)
        read_res = await attachment_read(ctx, "att_0", 1, 10)
        search_res = await attachment_search(ctx, "att_0", "cafe", 5)
    assert read_res["status"] == "SUCCESS"
    assert "2026-03-01,Cafe" in read_res["content"]
    assert search_res["status"] == "SUCCESS"
    assert search_res["matches"] == [{"line": 2, "text": "2026-03-01,Cafe"}]


def test_market_price_manifest_has_no_legacy_ledger_name() -> None:
    names = {tool.name for tool in MODEL_TOOLS}

    assert "ledger_accounts" in names
    assert "ledger_get_directive" in names
    assert "market_fetch_price" in names
    assert "attachment_read" in names
    assert "attachment_search" in names
    assert "ledger_fetch_price" not in names


def test_model_tool_descriptions_stay_compact() -> None:
    assert sum(len(tool.description or "") for tool in MODEL_TOOLS) <= 5_000


def test_removed_query_surfaces_are_not_model_visible() -> None:
    names = {tool.name for tool in MODEL_TOOLS}
    assert names.isdisjoint({"ledger_query_report", "ledger_query_template"})


def test_workflow_layer_does_not_import_legacy_ledger_or_create_service_globals() -> None:
    workflow_dir = Path(__file__).parents[1] / "workflow"
    forbidden_import = "agent_core.ledger"
    forbidden_globals = {"_ledger", "_queries", "_gateway", "_prices", "_ingestion"}

    for source_path in workflow_dir.glob("*.py"):
        tree = ast.parse(source_path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert node.module != forbidden_import, source_path
            if isinstance(node, ast.Import):
                assert all(alias.name != forbidden_import for alias in node.names), source_path
        assigned_globals = {
            target.id
            for node in tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Name)
        }
        assert assigned_globals.isdisjoint(forbidden_globals), source_path


async def test_empty_history_preserves_open_account_evidence(ledger_workspace):
    with (ledger_workspace / "data/main.beancount").open("a") as f:
        f.write("2020-01-01 open Assets:Unused CNY\n")
    revision(ledger_workspace)
    ctx = context(ledger_workspace)
    (candidate,) = (await invoke(ctx, "ledger_accounts", {"query": "Unused"}))["rows"]
    assert candidate["account_name"] == "Assets:Unused" and not candidate["has_postings"]
    balance = await invoke(ctx, "ledger_inventory", {"account": "Assets:Unused", "currency": "CNY"})
    assert balance["units"] == {"CNY": "0"}
