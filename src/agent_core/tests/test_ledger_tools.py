"""Synthetic ledgers exercise the host-neutral contract and publication boundary."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_core.services.beancount import Beancount
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.ledger_tools import catalog
from agent_core.services.ledger_tools.candidate import Proposal
from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.mutations.executor import MutationExecutor
from agent_core.services.mutations.plans import MutationPlan
from agent_core.services.runtime_protocol import RuntimeProtocolError
from agent_core.services.types import LedgerConfig

HEAD = "a" * 40


@pytest.fixture
def ledger(ledger_workspace):
    return LedgerSession(str(ledger_workspace), LedgerConfig(), HEAD, "main", guide_access=False)


def month(ledger):
    return Path(ledger.workspace, sidecar_target_file())


def seed(ledger, text):
    with month(ledger).open("a") as f:
        f.write(text)
    Beancount.invalidate_workspace(ledger.workspace)


def insert(text):
    return {"op": "insert", "directive": text}


def prepare(ledger, edits):
    result = ledger.invoke("prepare_change_set", {"expected_head_sha": HEAD, "operations": edits})
    assert isinstance(result, Proposal)
    return result


def entries(ledger, **options):
    rows = ledger.invoke("ledger_directives", options)["rows"]
    return [ledger.invoke("ledger_get_directive", {"ref": row["ref"]})["entry"] for row in rows]


def change(before, text=None):
    return {
        "op": "replace" if text else "delete",
        "ref": before["ref"],
        "revision": before["revision"],
        "reason": "Rechecked the source record",
        **({"directive": text} if text else {}),
    }


def apply(ledger, proposal, *, formatter=None):
    plan = MutationPlan.from_spec(proposal.plan.to_spec())
    assert plan == proposal.plan and plan.output_digest
    publish = Mock()
    publish.commit_and_push.return_value = {"ok": True}
    _, _, error = MutationExecutor(formatter=formatter).apply_and_publish(
        ledger.workspace, plan, "", publish, config=ledger.config
    )
    return error, publish


def test_manifest_matches_checked_in_gateway_when_present():
    path = Path(__file__).resolve().parents[4] / "srv/src/services/ledger-tools.json"
    if path.parent.exists():
        assert json.loads(path.read_text()) == catalog.manifest()
    assert set(catalog.manifest()) == {
        *catalog.READ_TOOLS,
        "prepare_change_set",
        "prepare_guide_change",
    }


def test_read_native_and_generated_entries(ledger):
    month(ledger).with_name("doc.pdf").write_bytes(b"fixture")
    seed(
        ledger,
        """
2025-01-01 open Assets:Pad CNY
2025-01-02 pad Assets:Pad Equity:Opening-Balances
2025-01-03 balance Assets:Pad 10 CNY
2025-01-04 commodity COIN
2025-01-04 note Assets:Pad "quoted
text"
  source-date: 2025-01-01
  ; preserve this
2025-01-04 event "kind" "external fact"
2025-01-04 query "list" "SELECT date"
2025-01-04 price COIN 2 CNY
2025-01-04 document Assets:Pad "doc.pdf"
2025-01-04 custom "threshold" "data" 15 CNY
2025-01-05 close Assets:Pad
""",
    )
    status = ledger.invoke("ledger_status", {})
    assert status["preflight"]["status"] == "CLEAN"
    assert status["ledger"]["included_file_count"] == 3
    assert "guide" not in status
    result = ledger.invoke("ledger_directives", {"limit": 1})
    assert result["count"] == 1 and result["total"] == 19 and result["truncated"]
    data = entries(ledger)
    assert {d["kind"] for d in data} == set(catalog.KINDS)
    assert len({d["ref"] for d in data}) == len(data)
    (note,) = entries(ledger, kind="note")
    assert note["directive"].endswith("source-date: 2025-01-01\n")
    assert note["source"]["end"] == note["source"]["start"] + 2
    assert not entries(ledger, kind="transaction", account="Assets:Pad")
    assert ledger.invoke("ledger_inventory", {"account": "Assets:Pad"})["units"] == {"CNY": "10"}
    assert ledger.invoke("ledger_accounts", {"query": "Pad", "status": "closed"})["count"] == 1
    assert ledger.invoke("ledger_accounts", {"query": "Pad"})["count"] == 0
    assert len(entries(ledger, account="Assets:Bank", descendants=True)) == 2
    assert not entries(ledger, account="Assets:Bank")
    assert len(entries(ledger, kind="note", text="TEXT", date_to="2025-01-04")) == 1
    assert not entries(ledger, kind="note", date_from="2025-01-05")
    assert ledger.invoke("ledger_directives", {"offset": 1})["count"] == 18


def test_all_kinds_can_be_inserted_in_one_complete_candidate(ledger):
    month(ledger).with_name("doc.pdf").write_bytes(b"fixture")
    native = [
        "2025-01-01 open Assets:Stock COIN",
        "2025-01-01 open Assets:New CNY",
        "2025-01-01 commodity COIN",
        "2025-01-02 pad Assets:New Equity:Opening-Balances",
        "2025-01-03 balance Assets:New 10 CNY",
        '2025-01-04 * "lot" #tag ^ref\n'
        '  Assets:Stock  2 COIN {3.40 CNY, 2025-01-04, "A"}\n  Assets:Cash',
        '2025-01-04 note Assets:New "comment"\n  memo: "metadata"',
        '2025-01-04 event "kind" "value"',
        '2025-01-04 query "list" "SELECT date"',
        "2025-01-04 price COIN 2 CNY",
        '2025-01-04 document Assets:New "doc.pdf"',
        '2025-01-04 custom "limit" 15 CNY',
        "2025-01-06 close Assets:New",
    ]
    proposal = prepare(ledger, [insert(t) for t in native])
    assert {i["kind"] for i in proposal.items} == set(catalog.KINDS)
    assert proposal.changes["padding"]["total"] == 2
    assert proposal.validation["account_closure_count"] == 1
    assert "Assets:Stock" not in month(ledger).read_text()
    error, publisher = apply(ledger, proposal)
    assert not error and publisher.commit_and_push.called
    args = {"account": "Assets:Stock", "currency": "COIN"}
    assert ledger.invoke("ledger_inventory", {**args, "before": "2025-01-04"})["units"] == {
        "COIN": "0"
    }
    lots = ledger.invoke("ledger_inventory", {**args, "before": "2025-01-05"})
    assert lots["positions"][0]["cost"] == {
        "number": "3.40",
        "currency": "CNY",
        "date": "2025-01-04",
        "label": "A",
    }
    (txn,) = entries(ledger, kind="transaction", account="Assets:Stock")
    assert "#tag ^ref" in txn["directive"]
    assert len(txn["postings"]) == 2
    assert ledger.invoke("ledger_inventory", {"account": "Assets:Cash"})["units"] == {
        "CNY": "9908.20"
    }


def test_backfill_requires_explicit_historical_edits_on_original_snapshot(ledger):
    seed(
        ledger,
        """
2026-05-01 * "Earlier adjustment"
  Assets:Cash  5 CNY
  Equity:Opening-Balances
2026-05-02 balance Assets:Cash 10005 CNY
2026-05-03 balance Assets:Cash 10005 CNY
2026-05-04 note Assets:Cash "Unrelated"
""",
    )
    initial = month(ledger).read_bytes()
    edits = [
        insert(f'2026-05-01 * "receipt {i}"\n  Assets:Cash  -1 CNY\n  Expenses:Food:Dining')
        for i in range(62)
    ]
    q = "SELECT date, account, amount, tolerance, discrepancy FROM #balances"
    trial = ledger.invoke("ledger_simulate", {"operations": edits, "bql": q})
    assert trial["validation"]["status"] == "failed"
    assert trial["query"]["count"] == 2
    checks = trial["impact"]["assertions"]["rows"]
    assert [row["after"]["difference"] for row in checks] == ["-62", "-62"]
    assert all(not row["after"]["passed"] for row in checks)
    assert month(ledger).read_bytes() == initial
    with pytest.raises(RuntimeProtocolError) as err:
        prepare(ledger, edits)
    assert err.value.code == "VALIDATION_FAILED"
    latest, earlier = entries(ledger, kind="balance")
    explicit = [
        change(earlier, "2026-05-02 balance Assets:Cash 9943 CNY"),
        change(latest),
    ]
    first = prepare(ledger, edits + explicit)
    second = prepare(ledger, list(reversed(explicit)) + edits)
    assert first.plan == second.plan
    assert first.validation["historical_edit_count"] == 2
    assert first.validation["operation_count"] == 64
    assert first.items[-1]["old_directive"] == latest["directive"]
    assert first.items[-1]["review_reason"] and first.items[-1]["risk"] == "high"
    assert first.changes["assertions"]["rows"][1]["after"] is None
    assert month(ledger).read_bytes() == initial
    error, publisher = apply(ledger, first)
    assert not error
    publisher.commit_and_push.assert_called_once()
    content = month(ledger).read_text()
    assert "Earlier adjustment" in content and "Unrelated" in content
    assert content.count("receipt") == 62
    assert len(entries(ledger, kind="balance")) == 1
    assert ledger.invoke("ledger_status", {})["preflight"]["status"] == "CLEAN"


def test_repeated_directives_are_addressed_by_source_not_value(ledger):
    same = '2026-01-01 note Assets:Cash "same"\n'
    seed(ledger, same + "; leave me here\n" + same + '2026-01-02 note Assets:Cash "last"')
    later, first = entries(ledger, kind="note", text="same")
    assert later["revision"] == first["revision"] and later["ref"] != first["ref"]
    proposal = prepare(ledger, [change(later, '2026-01-01 note Assets:Cash "second"')])
    assert not apply(ledger, proposal)[0]
    assert month(ledger).read_text().index("second") > month(ledger).read_text().index("leave me")
    with pytest.raises(RuntimeProtocolError) as err:
        prepare(ledger, [change(later)])
    assert err.value.code == "STALE_DIRECTIVE"
    assert len(entries(ledger, kind="note")) == 3


def test_invalid_or_inactive_targets_never_get_a_write_capability(ledger):
    Path(ledger.workspace, "data/main.beancount").open("a").write(
        '2026-01-01 note Assets:Cash "owner"\n'
    )
    month(ledger).with_name("2025-01.beancount").write_text(
        '2025-01-01 note Assets:Cash "inactive"\n'
    )
    (owner,) = entries(ledger, kind="note")
    assert not owner["editable"]
    (lunch,) = entries(ledger, text="Lunch")
    for code, ops in [
        ("READ_ONLY_DIRECTIVE", [change(owner)]),
        ("DUPLICATE_TARGET", [change(lunch), change(lunch)]),
        ("STALE_REVISION", [{**change(lunch), "revision": "sha256:" + "0" * 64}]),
        ("KIND_MISMATCH", [change(lunch, '2025-01-01 note Assets:Cash "x"')]),
        ("INVALID_ARGUMENTS", [{**change(lunch), "reason": "     "}]),
    ]:
        with pytest.raises(RuntimeProtocolError) as err:
            prepare(ledger, ops)
        assert err.value.code == code
        assert err.value.details["operation_index"] == len(ops) - 1


@pytest.mark.parametrize(
    "text",
    [
        'include "other.beancount"',
        'option "title" "Injected"',
        'plugin "arbitrary"',
        '2026-01-01 note Assets:Cash "ok"\n  plugin "injected"',
        '2026-01-01 note Assets:Cash "ok"\n  include "unsafe"',
        '2026-01-01 note Assets:Cash "ok"\npushtag #global',
        '2026-01-01 note Assets:Cash "ok"\n2026-01-01 close Assets:Cash',
        '2026-01-01 note Assets:Cash "ok"\n  filename: "forged"',
        '2026-01-01 note Assets:Cash "ok"\n  lineno: 1',
        '2026-01-01 note Assets:Cash "ok"\rinclude "unsafe"',
        '2026-01-01 document Assets:Cash "/etc/passwd"',
        '2026-01-01 document Assets:Cash "../../.git/config"',
        "2026-01-01 bad syntax",
        '2026-01-01 note Assets:Cash "ok"\x00',
    ],
)
def test_directives_cannot_add_controls_or_forge_sources(ledger, text):
    with pytest.raises(RuntimeProtocolError) as err:
        prepare(ledger, [insert(text)])
    assert err.value.code in {"INVALID_DIRECTIVE", "UNSUPPORTED_CONTROL", "DOCUMENT_UNAVAILABLE"}
    assert err.value.details == {"operation_index": 0, "path": "operations[0]"}
    assert text not in str(err.value)


def test_scoped_conversation_controls_both_sides_of_an_edit(ledger):
    scoped = LedgerSession(ledger.workspace, ledger.config, HEAD, "main", ["Assets:Cash"])
    (lunch,) = entries(scoped, text="Lunch")
    assert not lunch["editable"]
    assert "guide" not in scoped.invoke("ledger_status", {})
    assert prepare(scoped, [insert('2026-01-01 note Assets:Cash "mine"')])
    for text in ['2026-01-01 note Assets:Cashbook "not mine"', '2025-01-01 event "global" "data"']:
        with pytest.raises(RuntimeProtocolError) as err:
            prepare(scoped, [insert(text)])
        assert err.value.code == "CONVERSATION_SCOPE"


@pytest.mark.parametrize(
    "name,args,code",
    [
        ("ledger_directives", {"limit": True}, "INVALID_ARGUMENTS"),
        ("ledger_directives", {"date_from": "2026-02-29"}, "INVALID_ARGUMENTS"),
        ("ledger_directives", {"limit": 101}, "INVALID_ARGUMENTS"),
        ("ledger_status", {"repo": "private text"}, "INVALID_ARGUMENTS"),
        ("ledger_inventory", {"account": "Assets:Unknown"}, "UNKNOWN_ACCOUNT"),
        (
            "ledger_query",
            {"bql": "SELECT date", "expected_head_sha": "b" * 40},
            "CONCURRENT_REVISION",
        ),
        ("prepare_change_set", {"operations": [insert("x")]}, "INVALID_ARGUMENTS"),
        (
            "prepare_change_set",
            {"expected_head_sha": HEAD, "operations": [insert("x")] * 129},
            "INVALID_ARGUMENTS",
        ),
        (
            "prepare_change_set",
            {"expected_head_sha": HEAD, "operations": [insert("界" * 16384)] * 3},
            "INPUT_TOO_LARGE",
        ),
        ("run_report", {"kind": "trial_balance"}, "UNSUPPORTED_OPERATION"),
        ("ledger_query", {"bql": "SELECT date; SELECT date"}, "BQL_FAILED"),
        ("ledger_query", {"bql": "CREATE TABLE foo USING 'csv:/tmp/private'"}, "BQL_FAILED"),
    ],
)
def test_strict_arguments_and_resource_bounds(ledger, name, args, code):
    with pytest.raises(RuntimeProtocolError) as err:
        ledger.invoke(name, args)
    assert err.value.code == code
    assert "private" not in str(err.value) + json.dumps(err.value.details)


def test_bql_projects_only_relative_paths(ledger):
    result = ledger.invoke(
        "ledger_query", {"bql": "SELECT filename, lineno, account FROM #postings"}
    )
    assert result["count"] > 0
    assert ledger.workspace not in json.dumps(result)
    assert "data/agent_inc" in json.dumps(result)


def test_approval_rechecks_formatted_output_and_all_source_inputs(ledger):
    proposal = prepare(ledger, [insert('2026-01-01 note Assets:Cash "test"')])
    before = month(ledger).read_bytes()
    formatter = Mock()
    formatter.format.side_effect = lambda ws, path: seed(ledger, "; unreviewed\n")
    error, publish = apply(ledger, proposal, formatter=formatter)
    assert error == "MUTATION_PRECONDITION_FAILED"
    publish.commit_and_push.assert_not_called()
    assert month(ledger).read_bytes() == before
    owner = Path(ledger.workspace, "data/main.beancount")
    owner.write_text(owner.read_text() + "; unrelated edits to an included file\n")
    error, publish = apply(ledger, proposal)
    assert error == "MUTATION_PRECONDITION_FAILED"
    publish.commit_and_push.assert_not_called()
    assert month(ledger).read_bytes() == before


def test_validation_diagnostics_follow_original_request_order(ledger):
    seed(ledger, '2026-03-05 note Assets:Cash "preserve"\n2026-03-06 note Assets:Cash "replace"\n')
    newer, older = entries(ledger, kind="note")
    invalid = '2026-01-03 * "private"\n  Assets:Cash  -1 CNY\n  Expenses:Food:Dining  2 CNY'
    edits = [
        insert('2026-01-01 note Assets:Cash "ok"'),
        change(newer, '2026-03-06 note Assets:Unknown "private"'),
        change(older, '2026-03-05 note Assets:Cash "preserve"\n  marker: "another line"'),
        insert(invalid),
    ]
    failed = ledger.invoke("ledger_simulate", {"operations": edits, "bql": "SELECT date"})
    assert failed["impact"] is None and "query" not in failed
    issues = failed["validation"]["issues"]
    assert {i["operation_index"]: i["code"] for i in issues} == {
        1: "unknown_account",
        3: "transaction_not_balanced",
    }
    assert not failed["validation"]["issues_truncated"]
    with pytest.raises(RuntimeProtocolError) as caught:
        prepare(ledger, edits)
    assert caught.value.details["validation"] == failed["validation"]
    for raw in ("private", "Unknown", "Assets:", "Food", "another line", ledger.workspace):
        assert raw not in repr(caught.value.details)
        assert raw not in repr(failed)


def test_diagnostics_limit_and_unattributed_prior_assertion(ledger):
    seed(ledger, "2025-01-03 balance Assets:Cash 10000 CNY\n")
    bad = [insert(f'2026-01-01 note Assets:Missing "row {i}"') for i in range(24)]
    failed = ledger.invoke("ledger_simulate", {"operations": bad})["validation"]
    assert failed["error_count"] >= 24 and failed["issues_truncated"]
    assert len(failed["issues"]) == 20
    assert {item["code"] for item in failed["issues"]} == {"unknown_account"}
    trial = ledger.invoke(
        "ledger_simulate",
        {
            "operations": [
                insert('2025-01-01 * "backfill"\n  Assets:Cash  1 CNY\n  Equity:Opening-Balances')
            ]
        },
    )
    assert trial["validation"]["issues"] == [{"code": "balance_assertion_failed"}]


def test_account_browsing_pinned_pages_and_implicit_subtrees(ledger):
    args = {"account_type": "Assets", "limit": 1, "expected_head_sha": HEAD}
    first = ledger.invoke("ledger_accounts", args)
    assert first["rows"][0]["account_name"] == "Assets:Bank:Checking"
    assert first["offset"] == 0 and first["total"] == 2 and first["truncated"]
    second = ledger.invoke("ledger_accounts", {**args, "offset": 1})
    assert second["rows"][0]["account_name"] == "Assets:Cash"
    assert not second["truncated"] and second["offset"] == 1
    assert not ledger.invoke("ledger_accounts", {**args, "offset": 200})["rows"]
    assert ledger.invoke("ledger_inventory", {"account": "Assets:Bank", "descendants": True})[
        "units"
    ] == {"CNY": "5000"}
    with pytest.raises(RuntimeProtocolError, match="Resolve"):
        ledger.invoke("ledger_inventory", {"account": "Assets:Bank"})


def test_native_root_names_in_account_inventory(ledger):
    seed(ledger, '\noption "name_assets" "Money"\n2026-01-02 open Money:Cash USD\n')
    accounts = ledger.invoke("ledger_accounts", {"account_type": "Money"})
    assert [row["account_name"] for row in accounts["rows"]] == ["Money:Cash"]
    assert ledger.invoke("ledger_inventory", {"account": "Money:Cash"})["units"] == {}
    proposal = prepare(ledger, [insert('2026-03-01 note Money:Cash "Uses configured root"')])
    assert proposal.validation["status"] == "validated"
    # The outer file determines valid roots. A standalone parse is insufficient.
    with pytest.raises(RuntimeProtocolError) as rejected:
        prepare(ledger, [insert("2026-03-01 open Undefined:Account USD")])
    assert rejected.value.code == "VALIDATION_FAILED"


def test_bql_preserves_strings_and_rejects_lossy_column_names(ledger):
    text = ledger.invoke("ledger_query", {"bql": 'SELECT "  word  " AS value FROM #'})
    assert text["rows"] == [{"value": "  word  "}]
    for query in ("SELECT 1 AS x, 2 AS x FROM #", "SELECT 1 AS __proto__ FROM #"):
        with pytest.raises(RuntimeProtocolError) as caught:
            ledger.invoke("ledger_query", {"bql": query})
        assert caught.value.code == "BQL_COLUMNS"


def test_long_assertion_history_is_bounded_and_reports_full_count(ledger):
    from datetime import date, timedelta

    start = date(2026, 6, 1)
    seed(
        ledger,
        "".join(f"{start + timedelta(days=i)} balance Assets:Cash 9915 CNY\n" for i in range(150)),
    )
    trial = ledger.invoke(
        "ledger_simulate",
        {
            "operations": [
                insert('2026-05-30 * "Earlier"\n  Assets:Cash  -1 CNY\n  Expenses:Transport:Gas')
            ]
        },
    )
    page = trial["impact"]["assertions"]
    assert page["total"] == 150 and page["truncated"]
    assert 0 < len(page["rows"]) < 100
    assert all(not row["after"]["passed"] for row in page["rows"])
    assert trial["validation"]["error_count"] == 150
    assert len(json.dumps(trial).encode()) < catalog.MAX_RESULT_BYTES


@pytest.mark.parametrize(
    "relative",
    ["archive/2025-01.beancount", "2025-19.beancount", "owner.bean", "history.beancount"],
)
def test_month_like_archives_and_custom_includes_are_never_managed(ledger, relative):
    from agent_core.services.mutations.sidecar import FilesystemSidecarMutationStore

    path = month(ledger).parent / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    text = '2026-03-01 note Assets:Cash "Archive"\n'
    path.write_text(text)
    seed(ledger, f'include "{relative}"\n')
    (owner,) = entries(ledger, text="Archive")
    assert not owner["editable"]
    with pytest.raises(RuntimeProtocolError) as caught:
        prepare(ledger, [change(owner)])
    assert caught.value.code == "READ_ONLY_DIRECTIVE"
    with pytest.raises(ValueError, match="managed"):
        FilesystemSidecarMutationStore().delete(
            ledger.workspace, owner["source"]["path"], text, 1, ledger.config
        )
    assert path.read_text() == text


def test_owner_entry_is_read_only_even_when_it_is_the_month_target(ledger):
    from agent_core.services.mutations.sidecar import FilesystemSidecarMutationStore

    path = month(ledger)
    text = "2025-01-03 open Assets:Owner USD\n"
    path.write_text(text)
    entry = path.relative_to(ledger.workspace).as_posix()
    config = LedgerConfig(entry_path=entry)
    custom = LedgerSession(ledger.workspace, config, HEAD, "main", guide_access=False)
    (owner,) = entries(custom)
    assert not owner["editable"]
    with pytest.raises(RuntimeProtocolError) as caught:
        prepare(custom, [change(owner)])
    assert caught.value.code == "READ_ONLY_DIRECTIVE"
    store = FilesystemSidecarMutationStore()
    with pytest.raises(ValueError, match="managed"):
        store.append(ledger.workspace, "2025-02-01 close Assets:Owner", config)
    with pytest.raises(ValueError, match="managed"):
        store.replace(ledger.workspace, entry, text, "", config, 1)
    assert path.read_text() == text


def test_padding_changes_do_not_cancel_across_dates(ledger):
    seed(
        ledger,
        """
2025-01-01 open Assets:Pad CNY
2025-01-02 pad Assets:Pad Equity:Opening-Balances
2025-01-03 balance Assets:Pad 10 CNY
2025-01-04 pad Assets:Pad Equity:Opening-Balances
2025-01-05 balance Assets:Pad 20 CNY
""",
    )
    (first,) = entries(ledger, kind="balance", date_to="2025-01-03")
    proposal = prepare(ledger, [change(first, "2025-01-03 balance Assets:Pad 15 CNY")])
    assert proposal.changes["positions"]["total"] == 0
    assert proposal.changes["padding"]["total"] == 4
    rows = [r for r in proposal.changes["padding"]["rows"] if r["account"] == "Assets:Pad"]
    assert [(r["date"], r["before"], r["after"], r["delta"]) for r in rows] == [
        ("2025-01-02", "10", "15", "5"),
        ("2025-01-04", "10", "5", "-5"),
    ]


def test_raw_mode_never_claims_an_unchecked_assertion_passed(ledger):
    entry = Path(ledger.workspace, ledger.config.entry_path)
    entry.write_text('option "plugin_processing_mode" "raw"\n' + entry.read_text())
    seed(ledger, "2025-02-01 balance Assets:Cash 5 CNY\n")
    status = ledger.invoke("ledger_status", {})
    assert status["preflight"]["status"] == "UNCHECKED"
    assert status["ledger"]["processing_mode"] == "raw"
    from agent_core.services.preflight import PreflightService
    from agent_core.services.runtime import PrivateLedgerRuntime
    from agent_core.workflow.prompt import _format_ledger_context

    report = PreflightService.validate(ledger.workspace, ledger.config)
    assert report.validation_unchecked
    assert "UNCHECKED" in _format_ledger_context(report)
    private = PrivateLedgerRuntime._status(report, HEAD, ledger.branch, ledger.config)
    assert private["preflight"]["status"] == "UNCHECKED"
    assert len(entries(ledger, kind="balance")) == 1
    args = {"expected_head_sha": HEAD, "operations": [insert('2025-01-01 note Assets:Cash "A"')]}
    for operation in ("ledger_simulate", "prepare_change_set"):
        with pytest.raises(RuntimeProtocolError) as caught:
            ledger.invoke(operation, args)
        assert caught.value.code == "UNSUPPORTED_VALIDATION_MODE"


def test_native_compact_dates_support_search_and_review(ledger):
    seed(
        ledger,
        '\n2025-01-03* "Compact date"\n  Assets:Cash 5 CNY\n  Equity:Opening-Balances\n'
        '2025-01-03note Assets:Cash "Adjacent note"\n',
    )
    (txn,) = entries(ledger, text="Compact date")
    (note,) = entries(ledger, text="Adjacent note")
    assert txn["kind"] == "transaction" and note["kind"] == "note"
    proposal = prepare(ledger, [change(note, '2025-01-03note Assets:Cash "Rechecked"')])
    assert not apply(ledger, proposal)[0]
    assert len(entries(ledger, text="Rechecked")) == 1
    assert entries(ledger, text="Compact date")[0]["kind"] == "transaction"


def test_scoped_balance_cannot_indirectly_rebook_unrelated_padding(ledger):
    seed(
        ledger,
        """
2025-01-01 open Assets:Pad CNY
2025-01-02 pad Assets:Pad Equity:Opening-Balances
2025-01-03 balance Assets:Pad 10 CNY
2025-01-04 pad Assets:Pad Equity:Opening-Balances
2025-01-05 balance Assets:Pad 20 CNY
""",
    )
    scoped = LedgerSession(ledger.workspace, ledger.config, HEAD, "main", ["Assets:Pad"])
    (first,) = entries(scoped, kind="balance", date_to="2025-01-03")
    edits = [change(first, "2025-01-03 balance Assets:Pad 15 CNY")]
    assert first["editable"]
    for name in ["ledger_simulate", "prepare_change_set"]:
        with pytest.raises(RuntimeProtocolError) as caught:
            scoped.invoke(name, {"operations": edits, "expected_head_sha": HEAD})
        assert caught.value.code == "CONVERSATION_SCOPE"
    allowed = LedgerSession(ledger.workspace, ledger.config, HEAD, "main", ["Assets:Pad", "Equity"])
    assert prepare(allowed, edits).changes["padding"]["total"] == 4


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085", "\x0c"])
def test_month_mentioned_only_in_a_comment_is_disconnected(ledger, separator):
    from agent_core.services.preflight import PreflightService

    target = month(ledger)
    main = target.parent / "main.beancount"
    main.write_text(main.read_text().replace("include ", f"; example{separator}include "))
    original = target.read_bytes()
    report = PreflightService.validate(ledger.workspace, ledger.config)
    assert report.status == "ERROR" and not report.recent
    with pytest.raises(RuntimeProtocolError) as caught:
        prepare(ledger, [insert('2025-01-01 * "Disconnected"\n  Assets:Unknown 5 CNY')])
    assert caught.value.code == "LAYOUT_INVALID"
    assert target.read_bytes() == original


def test_candidate_and_replay_check_loader_membership(ledger, monkeypatch):
    from agent_core.services.ledger_tools import candidate
    from agent_core.services.mutations import executor

    proposal = prepare(ledger, [insert('2025-01-01 note Assets:Cash "Visible"')])
    before = month(ledger).read_bytes()
    original = candidate.loaded_sources_cover
    monkeypatch.setattr(
        candidate,
        "loaded_sources_cover",
        lambda path, parsed, paths: path == ledger.workspace and original(path, parsed, paths),
    )
    with pytest.raises(RuntimeProtocolError) as caught:
        prepare(ledger, [insert('2025-01-01 note Assets:Cash "Hidden"')])
    assert caught.value.code == "LAYOUT_INVALID"
    monkeypatch.setattr(executor, "loaded_sources_cover", lambda *_args: False)
    error, publisher = apply(ledger, proposal)
    assert error == "MUTATION_PRECONDITION_FAILED"
    publisher.commit_and_push.assert_not_called()
    assert month(ledger).read_bytes() == before


def test_size_limit_covers_the_final_host_binding(ledger, monkeypatch):
    from agent_core.services.ledger_tools import binding
    from agent_core.services.ledger_tools.review import chat_preview

    candidate = prepare(ledger, [insert('2025-01-03 note Assets:Cash "Visible"')])
    preview = chat_preview(candidate, HEAD, ledger.config)
    target = binding.runtime_binding("owner", "main", HEAD, ledger.config, "fixture")
    size = len(json.dumps(preview, ensure_ascii=False, separators=(",", ":")).encode())
    monkeypatch.setattr(binding, "MAX_ACTION_BYTES", size + 8)
    with pytest.raises(RuntimeProtocolError) as caught:
        binding.bind_hosted_preview(preview, target)
    assert caught.value.code == "RESULT_TOO_LARGE"


def test_scoped_rebooking_cannot_swap_two_pads_with_a_shared_counterparty(ledger):
    seed(
        ledger,
        """
2025-01-01 open Assets:One CNY
2025-01-01 open Assets:Two CNY
2025-01-02 pad Assets:One Equity:Opening-Balances
2025-01-02 pad Assets:Two Equity:Opening-Balances
2025-01-03 balance Assets:One 10 CNY
2025-01-03 balance Assets:Two 20 CNY
""",
    )
    scoped = LedgerSession(ledger.workspace, ledger.config, HEAD, "main", ["Assets"])
    edits = []
    for name, amount in [("Assets:One", 20), ("Assets:Two", 10)]:
        (entry,) = entries(scoped, kind="balance", account=name)
        edits.append(change(entry, f"2025-01-03 balance {name} {amount} CNY"))
    assert prepare(ledger, edits).validation["status"] == "validated"
    with pytest.raises(RuntimeProtocolError) as caught:
        prepare(scoped, edits)
    assert caught.value.code == "CONVERSATION_SCOPE"
    # Moving the unchanged transaction to a new physical line is harmless.
    assert prepare(scoped, [insert('2025-01-01 note Assets:One "Visible"')])
