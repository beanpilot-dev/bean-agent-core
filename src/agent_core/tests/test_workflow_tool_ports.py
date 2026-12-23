"""Exercise the exact public schemas against injected ports and disposable ledgers."""

import ast
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai import ApprovalRequired, ModelRetry

from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.types import AccountSearchResult, LedgerConfig, PriceResult, QueryResult
from agent_core.tests.test_approval_artifacts import context
from agent_core.workflow.analysis import (
    ledger_account_balance,
    ledger_calculate_balance_adjustment,
    ledger_find_accounts,
    ledger_find_transactions,
    ledger_get_transaction,
    ledger_query,
    market_fetch_price,
)
from agent_core.workflow.attachments import attachment_read, attachment_search
from agent_core.workflow.proposals import (
    ledger_prepare_account_close,
    ledger_prepare_balance_update,
    ledger_prepare_price,
    ledger_prepare_transaction_delete,
    ledger_prepare_transaction_update,
)
from agent_core.workflow.tools import MODEL_TOOLS, TRANSACTION_TOOLS
from benchmark.compact_lookup import count_rows, references, resolve


async def test_port_context_and_limits(tmp_path):
    ctx = context(tmp_path)
    queries = Mock()
    queries.find_accounts.return_value = AccountSearchResult()
    queries.get_balance.return_value = QueryResult(balance="42 CNY")
    queries.query_bql.return_value = QueryResult(rows=[{"answer": "42"}])
    prices = Mock()
    prices.fetch_market_price.return_value = PriceResult(price=123)
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries, prices=prices)
    config = LedgerConfig(entry_path="custom/root.beancount")
    ctx.deps.ledger_config = config
    ctx.deps.whitelist = ["Assets"]
    await ledger_find_accounts(ctx, "cash", limit=500)
    queries.find_accounts.assert_called_once_with(
        str(tmp_path), "cash", "", "open", 100, ["Assets"], config
    )
    assert (await ledger_account_balance(ctx, "Assets:Cash"))["balance"] == "42 CNY"
    queries.get_balance.assert_called_once_with(str(tmp_path), "Assets:Cash", None, config)
    assert (await ledger_query(ctx, "SELECT account"))["rows"] == [{"answer": "42"}]
    queries.query_bql.assert_called_once_with(str(tmp_path), "SELECT account", config)
    assert (await market_fetch_price(ctx, "AAPL"))["price"] == 123
    prices.fetch_market_price.assert_called_once_with("AAPL")
    ctx.deps.allowed_tools = frozenset({"ledger_find_accounts"})
    with pytest.raises(ValueError, match="unavailable"):
        await market_fetch_price(ctx, "AAPL")
    assert prices.fetch_market_price.call_count == 1


@pytest.mark.parametrize("delete", [True, False])
async def test_search_exact_lookup_and_proposed_edit(ledger_workspace, delete):
    ctx = context(ledger_workspace)
    search = await ledger_find_transactions(ctx, narration_contains="Lunch")
    ref = search["rows"][0]["transaction_ref"]
    detail = await ledger_get_transaction(ctx, ref)
    fingerprint = detail["revision_fingerprint"]
    assert detail["transaction_ref"] == ref
    target = ledger_workspace / sidecar_target_file()
    before = target.read_bytes()
    stale = await ledger_prepare_transaction_delete(ctx, ref, fingerprint + "0", "invalid")
    assert stale["status"] == "repairable_error" and not ctx.deps.actions
    with pytest.raises(ApprovalRequired):
        if delete:
            await ledger_prepare_transaction_delete(ctx, ref, fingerprint, "test")
        else:
            await ledger_prepare_transaction_update(
                ctx, ref, fingerprint, detail["directive"].replace("Lunch", "Supper"), "test"
            )
    action = ctx.deps.actions["host"]
    assert action["policy"]["requires_elevated_review"] is delete
    assert action["action_type"] == ("delete_transaction" if delete else "update_transaction")
    assert target.read_bytes() == before


async def test_analytics_errors_and_decimal_precision(ledger_workspace):
    ctx = context(ledger_workspace)
    regex = await ledger_find_transactions(ctx, account="[")
    assert regex["error_code"] == "INVALID_ACCOUNT_FILTER"
    date = await ledger_find_transactions(ctx, date_from="2026-02-31")
    assert date["error_code"] == "INVALID_DATE_FILTER"
    bad = await ledger_calculate_balance_adjustment(ctx, "2026-06-01", "Assets:Cash", "300", "EUR")
    assert bad["status"] == "repairable_error"
    assert bad["error"] == "RECONCILIATION_CURRENCY_MISMATCH"
    calculation = await ledger_calculate_balance_adjustment(
        ctx, "2026-06-01", "Assets:Cash", "9915.001", "CNY"
    )
    assert calculation["status"] == "completed"
    assert "0.001" in str(calculation["result"]["rows"])
    assert not ctx.deps.actions


async def test_account_close_price_and_repair(ledger_workspace):
    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired):
        await ledger_prepare_account_close(ctx, "Expenses:Transport:Gas", "2026-06-01")
    assert ctx.deps.actions["host"]["action_type"] == "close_account"
    ctx = context(ledger_workspace)
    with pytest.raises(ApprovalRequired):
        await ledger_prepare_price(
            ctx,
            "2026-07-17",
            "AAPL",
            "213.45",
            "USD",
            "statement",
            "2026-07-17T09:30:00+08:00",
            "record price",
        )
    assert ctx.deps.actions["host"]["execution_spec"]["source"] == "statement"
    ctx = context(ledger_workspace)
    with (ledger_workspace / sidecar_target_file()).open("a") as out:
        out.write("\n2026-06-01 balance Assets:Bank:Checking  5120 CNY\n")
    with pytest.raises(ApprovalRequired):
        await ledger_prepare_balance_update(
            ctx, "2026-06-01", "Assets:Bank:Checking", "CNY", "Equity:Opening-Balances"
        )
    assert ctx.deps.actions["host"]["action_type"] == "balance_reconciliation"


async def test_compact_reads_are_scoped(ledger_workspace):
    ctx = context(ledger_workspace)
    ref = await resolve(ctx, "Dining")
    assert await count_rows(ctx, ref) == 2
    assert await resolve(ctx, "Assets") == "ambiguous"
    assert await resolve(ctx, "Unknown") == "missing"
    with pytest.raises(ModelRetry):
        await count_rows(ctx, ".*")
    with pytest.raises(ModelRetry):
        await count_rows(context(ledger_workspace), ref)
    ctx.deps.whitelist = ["Assets"]
    with pytest.raises(ValueError):
        await resolve(ctx, "Cash")
    with pytest.raises(ModelRetry):
        await count_rows(ctx, ref)


async def test_truncated_candidate_and_escaped_count(tmp_path):
    ctx = context(tmp_path)
    queries = Mock()
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries)
    matches = AccountSearchResult(
        truncated=True, total=2, candidates=[{"account_name": "Expenses:Test.1"}]
    )
    queries.find_accounts.return_value = matches
    assert await resolve(ctx, "Test") == "truncated" and not references(ctx.deps)
    matches.truncated, matches.total = False, 1
    ref = await resolve(ctx, "Test")
    queries.find_transactions.return_value = QueryResult(total=77, count=1, truncated=True)
    assert await count_rows(ctx, ref) == 77
    queries.find_transactions.assert_called_once_with(
        str(tmp_path), r"^Expenses:Test\.1$", limit=1, ledger_config=None
    )


def test_injected_dependencies_are_hidden_from_model_schemas() -> None:
    assert len(TRANSACTION_TOOLS) == 9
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

    assert "ledger_find_accounts" in names
    assert "ledger_get_transaction" in names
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
    ctx = context(ledger_workspace)
    (used,) = (await ledger_find_accounts(ctx, "Dining"))["candidates"]
    assert used["has_postings"] is True
    file = ledger_workspace / "data" / "agent_inc" / "main.beancount"
    with file.open("a") as out:
        out.write("\n2020-01-01 open Assets:Unused EUR\n")
    (unused,) = (await ledger_find_accounts(ctx, "Unused"))["candidates"]
    assert unused["has_postings"] is False
    assert unused["status"] == "open" and unused["declared_currencies"] == ["EUR"]


async def test_compact_query_results_keep_evidence_without_echoing_errors(tmp_path):
    ctx = context(tmp_path)
    queries = Mock()
    ctx.deps.ports = replace(ctx.deps.ports, queries=queries)
    queries.query_bql.return_value = QueryResult(count=1, rows=[{"n": "0"}])
    assert await ledger_query(ctx, "query") == {
        "status": "SUCCESS",
        "count": 1,
        "rows": [{"n": "0"}],
    }
    queries.query_bql.return_value = QueryResult(status="ERROR", error="private", bql="private")
    assert await ledger_query(ctx, "private") == {"status": "ERROR", "error_code": "QUERY_FAILED"}
    queries.get_balance.return_value = QueryResult(account="test", as_of="latest", balance="0")
    balance = await ledger_account_balance(ctx, "test")
    assert set(balance) == {"account", "balance", "as_of", "status"} and balance["balance"] == "0"
    detail = {
        "transaction_ref": "opaque",
        "revision_fingerprint": "updated",
        "postings": [{"cost_basis": {"currency": "EUR"}}],
        "directive": "example",
    }
    queries.get_transaction.return_value = QueryResult(transaction=detail, rows=[detail])
    assert await ledger_get_transaction(ctx, "opaque") == {"status": "SUCCESS", **detail}
