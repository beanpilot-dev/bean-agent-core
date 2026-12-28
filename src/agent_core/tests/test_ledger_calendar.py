"""One checked ledger day for the bounded prompt and the shared tool contract."""

import json
from datetime import date
from textwrap import dedent

import pytest

from agent_core.services import ledger_calendar
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.preflight import PreflightService
from agent_core.services.preflight_context import MAX_CONTEXT_ACCOUNTS
from agent_core.services.runtime_protocol import RuntimeProtocolError
from agent_core.services.types import LedgerConfig
from agent_core.workflow.prompt import _format_ledger_context

DAY = date(2026, 12, 31)
ROOTS = {
    "assets": "Money", "liabilities": "Debt", "equity": "Capital",
    "income": "Revenue", "expenses": "Costs",
}


def workspace(path, text, included=""):
    data = path / "data"
    (data / "agent_inc").mkdir(parents=True)
    (data / "main.beancount").write_text(
        dedent(text) + '\ninclude "agent_inc/main.beancount"\n'
    )
    (data / "agent_inc/main.beancount").write_text(dedent(included))
    return str(path)


@pytest.fixture
def custom(tmp_path):
    return workspace(tmp_path, """
        option "name_assets" "Money"
        option "name_liabilities" "Debt"
        option "name_equity" "Capital"
        option "name_income" "Revenue"
        option "name_expenses" "Costs"
        2026-01-01 open Money:Cash USD
        2026-01-01 open Debt:Card USD
        2026-01-01 open Capital:Opening USD
        2026-01-01 open Revenue:Job USD
        2026-01-01 open Costs:Food USD
        2026-01-01 open Costs:Old USD
        2026-12-01 * "Opening"
          Money:Cash 5 USD
          Capital:Opening -5 USD
        2026-12-28 * "Earned"
          Money:Cash 10 USD
          Revenue:Job -10 USD
        2026-12-31 * "Spent"
          Costs:Food 2 USD
          Debt:Card -2 USD
        2026-12-31 close Costs:Old
        2027-01-01 close Costs:Food
        2027-01-01 open Costs:New USD
        2027-01-02 * "Later"
          Costs:New 1 USD
          Money:Cash -1 USD
    """)


def test_native_roots_in_prompt_and_tools(custom):
    report = PreflightService.validate(custom, as_of=DAY)
    assert report.status == "CLEAN"
    assert report.target == sidecar_target_file()
    assert report.ledger_meta and report.balance_snapshot and report.flow_summary
    assert report.ledger_meta["account_types"] == ROOTS
    assert report.ledger_meta["account_counts"] == dict.fromkeys(ROOTS.values(), 1)
    assert report.ledger_meta["as_of"] == DAY.isoformat()
    assert report.accounts_complete and len(report.accounts) == 7
    assert report.prompt_accounts == {"Costs": ["Costs:Food"], "Revenue": ["Revenue:Job"]}
    prompt = json.loads(_format_ledger_context(report).split("LEDGER CONTEXT:")[1])
    assert prompt["accounts"] == report.prompt_accounts
    assert prompt["ledger_meta"]["account_types"] == ROOTS
    assert report.balance_snapshot["complete"]
    assert {
        item["account"]: item["positions"][0]["number"]
        for item in report.balance_snapshot["accounts"]
    } == {"Money:Cash": "15", "Debt:Card": "-2", "Capital:Opening": "-5"}
    current = report.flow_summary["current_partial_month"]
    assert current["income"] == [{"commodity": "USD", "amount": "10"}]
    assert current["expenses"] == [{"commodity": "USD", "amount": "2"}]
    assert current["through"] == DAY.isoformat()
    ledger = LedgerSession(custom, LedgerConfig(), "a" * 40, "main", guide_access=False, as_of=DAY)
    status = ledger.invoke("ledger_status", {})["ledger"]
    assert status["account_types"] == ROOTS and status["as_of"] == DAY.isoformat()
    args = {"account": "Money:Cash"}
    assert ledger.invoke("ledger_inventory", args)["units"] == {"USD": "14"}
    assert ledger.invoke("ledger_inventory", {**args, "before": "2027-01-01"})["units"] == {
        "USD": "15"
    }


def test_default_and_explicit_account_dates(custom, monkeypatch):
    monkeypatch.setattr(ledger_calendar, "utc_today", lambda: DAY)
    ledger = LedgerSession(custom, LedgerConfig(), "a" * 40, "main", guide_access=False)
    metadata = PreflightService.validate(custom).ledger_meta
    assert metadata and metadata["as_of"] == DAY.isoformat()
    monkeypatch.setattr(ledger_calendar, "utc_today", lambda: date(2027, 1, 2))

    def search(**kwargs):
        return ledger.invoke("ledger_accounts", {"account_type": "Costs", **kwargs})

    today = search()
    assert today["as_of"] == DAY.isoformat()
    assert today["total"] == 1 and today["rows"][0]["account_name"] == "Costs:Food"
    assert today["rows"][0]["has_postings"]
    assert search(status="closed")["rows"][0]["account_name"] == "Costs:Old"
    assert search(query="Food", as_of="2026-12-30")["rows"][0]["has_postings"] is False
    result = search(status="all", limit=1, offset=1)
    assert result["total"] == 3 and result["truncated"]
    assert result["rows"][0]["status"] == "not_yet_open"
    assert result["rows"][0]["has_postings"] is False
    tomorrow = search(as_of="2027-01-01")
    assert tomorrow["total"] == 1 and tomorrow["rows"][0]["account_name"] == "Costs:New"
    assert tomorrow["rows"][0]["has_postings"] is False
    assert search(as_of="2027-01-02")["rows"][0]["has_postings"]
    for bad in ["2026-02-29", "20261231", "2026-12-31T00:00:00Z", 0]:
        with pytest.raises(RuntimeProtocolError) as error:
            search(as_of=bad)
        assert error.value.code == "INVALID_ARGUMENTS"
    assert search() == today  # An explicit date only affects one lookup.


def test_custom_roots_keep_full_counts_after_truncation(tmp_path):
    count = MAX_CONTEXT_ACCOUNTS + 8
    work = workspace(
        tmp_path, 'option "name_expenses" "Costs"\n'
        + "".join(f"2026-01-01 open Costs:Food{i} USD\n" for i in range(count)),
    )
    report = PreflightService.validate(work, as_of=DAY)
    assert report.status == "CLEAN"
    assert report.ledger_meta
    assert report.ledger_meta["account_counts"]["Costs"] == count
    assert report.accounts_truncated and not report.accounts_complete
    assert len(report.prompt_accounts["Costs"]) + report.prompt_accounts_omitted == count


def test_local_include_root_remains_searchable_without_assigning_a_role(tmp_path):
    work = workspace(tmp_path, "2026-01-01 open Assets:Cash USD", """
        option "name_assets" "Money"
        2026-01-01 open Money:Other USD
    """)
    report = PreflightService.validate(work, as_of=DAY)
    assert report.status == "CLEAN" and not report.accounts_complete
    assert report.ledger_meta and report.balance_snapshot and report.flow_summary
    assert report.ledger_meta["unclassified_accounts"] == 1
    assert not report.balance_snapshot["complete"] and not report.flow_summary["complete"]
    ledger = LedgerSession(work, LedgerConfig(), "a" * 40, "main", guide_access=False, as_of=DAY)
    assert ledger.invoke("ledger_accounts", {"account_type": "Money"})["total"] == 1


@pytest.mark.parametrize("root", ["Income", "Assets"])
def test_ambiguous_role_is_searchable_but_never_classified(tmp_path, root):
    work = workspace(tmp_path, f"""
        option "name_expenses" "{root}"
        2026-01-01 open {root}:Unclear USD
        2026-01-01 open Equity:Other USD
        2026-12-20 * "Ambiguous"
          {root}:Unclear 1 USD
          Equity:Other -1 USD
    """)
    report = PreflightService.validate(work, as_of=DAY)
    assert report.status == "CLEAN" and not report.accounts_complete
    assert report.ledger_meta and report.balance_snapshot and report.flow_summary
    assert report.ledger_meta["ambiguous_account_roots"] == [root]
    assert report.ledger_meta["unclassified_accounts"] == 1
    assert root not in report.prompt_accounts and root not in report.accounts_by_type
    assert not report.flow_summary["complete"] and not report.balance_snapshot["complete"]
    month = report.flow_summary["current_partial_month"]
    assert month["income"] == month["expenses"] == []
    assert [a["account"] for a in report.balance_snapshot["accounts"]] == ["Equity:Other"]
    ledger = LedgerSession(work, LedgerConfig(), "a" * 40, "main", guide_access=False, as_of=DAY)
    assert ledger.invoke("ledger_accounts", {"account_type": root})["total"] == 1
