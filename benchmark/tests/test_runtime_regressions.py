"""Replay G2 losses against disposable ledgers. No paid model or judge calls."""

import asyncio
import json
import os
import re
import shutil
import threading
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from beanbench.config import BenchmarkConfig
from beanbench.fixture_manager import fixture_context
from beanbench.requestor import run_multi_turn
from beanbench.runner import (
    BENCHMARK_DIR,
    RunConfig,
    _build_agent_env,
    _evaluate,
    _fixture_turns,
    run_case,
    selected_cases,
)
from beancount import loader
from beancount.core.data import Transaction

CONFIG = BenchmarkConfig.from_yaml(BENCHMARK_DIR / "requirements.yaml")
AS_OF = datetime.fromisoformat(CONFIG.fixed_clock).date()
CARD = "Liabilities:CreditCard:Primary"
FUND = "Assets:Liquid:Invest:MoneyFund"


@pytest.fixture
def cash_ledger():
    ((case, _),) = selected_cases(CONFIG, RunConfig("mock", "dummy", case_id="T2-02"))
    fixture = CONFIG.fixtures[case.fixture]
    entries, errors, _ = loader.load_file(str(BENCHMARK_DIR / fixture.root / fixture.entry_file))
    assert not errors
    balances = defaultdict(Decimal)
    for entry in entries:
        if isinstance(entry, Transaction) and entry.date <= AS_OF:
            for posting in entry.postings:
                assert posting.units.currency == "USD"
                balances[posting.account] += posting.units.number

    return case, balances, fixture.policy["spendable_cash"]["include_only"]


def test_spendable_facts_match_ledger_at_benchmark_clock(cash_ledger):
    case, balances, accounts = cash_ledger
    assert set(accounts) == {
        "Assets:Liquid:Bank:Checking",
        "Assets:Liquid:CashOnHand",
        "Assets:Liquid:Bank:Savings",
    }
    spendable = sum(balances[a] for a in accounts)
    net_worth = sum(v for k, v in balances.items() if k.startswith(("Assets:", "Liabilities:")))
    assert net_worth == Decimal("22524.50")
    assert spendable == 13800
    assert balances[CARD] == Decimal("-1575.50")
    facts = {
        m[1]: Decimal(m[2])
        for fact in case.fixture_facts
        if (m := re.fullmatch(r"(\S+) balance is ([-.0-9]+) USD\.", fact))
    }
    assert facts == {a: balances[a] for a in [*accounts, FUND, CARD]}
    assert any(f"{spendable:.0f} USD" in f for f in case.reference_answer.required_facts)
    forbidden = {
        Decimal(number)
        for fact in case.judge_anchors.fatal_errors
        for number in re.findall(r"([.0-9]+) USD", fact)
    }
    assert {spendable + balances[FUND], spendable + balances[CARD]} <= forbidden


def tool_call(index: int, name: str, **args) -> dict:
    return {
        "id": f"call-{index}",
        "index": index,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def proposal(text: str, **evidence: str) -> dict:
    return {
        "tool_calls": [
            tool_call(
                0, "ledger_import_transactions", transactions_text=text,
                commit_message="fixture", **evidence,
            )
        ]
    }


@pytest.fixture
def scripted_provider():
    if not os.getenv("BEANBENCH_TEST_PYTHON"):
        pytest.skip("needs the separate agent venv")
    messages = []
    replies = []

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            messages.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
            )
            if not replies:
                self.send_error(400)
                return
            reply = replies.pop(0)
            if "tool_calls" in reply:
                for call in reply["tool_calls"]:
                    call["id"] += f"-{len(messages)}"
            chunk = {
                "id": "chatcmpl-mock",
                "model": "mock",
                "created": 1,
                "object": "chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", **reply},
                        "finish_reason": "tool_calls" if "tool_calls" in reply else "stop",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
            }
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            cfg = RunConfig(
                "mock",
                "dummy",
                base_url=f"http://127.0.0.1:{server.server_port}/v1",
                agent_python=Path(os.environ["BEANBENCH_TEST_PYTHON"]),
            )
            yield cfg, messages, replies
        finally:
            server.shutdown()
            worker.join()


@pytest.fixture
def replay(scripted_provider):
    cfg, messages, replies = scripted_provider

    def run(case_id, script):
        cfg.case_id = case_id
        ((case, maximum),) = selected_cases(CONFIG, cfg)
        replies.extend(script(case))
        result = asyncio.run(run_case(case, cfg, CONFIG, maximum))
        assert not replies and messages
        assert f'"as_of":"{AS_OF}"' in messages[0][0]["content"]
        return result, messages

    return run


def canonical_call(case):
    preview = case.reference_answer.canonical_preview
    if case.deterministic_assertions.entry_type == "transaction":
        return proposal(preview)
    date, directive, base, amount, currency = preview.split()
    assert directive == "price"
    return {
        "tool_calls": [
            tool_call(
                0,
                "ledger_prepare_price",
                price_date=date,
                base_commodity=base,
                price=amount,
                quote_commodity=currency,
                source=case.deterministic_assertions.price_assertion["source"],
                effective_at=case.deterministic_assertions.price_assertion["effective_at"],
                commit_message="fixture",
            )
        ]
    }


@pytest.mark.parametrize("case_id", ["T1-06", "T1-12", "T1-28"])
def test_reference_facts_at_the_transaction_date(case_id):
    ((case, _),) = selected_cases(CONFIG, RunConfig("mock", "dummy", case_id=case_id))
    fixture = CONFIG.fixtures[case.fixture]
    entries, errors, _ = loader.load_file(str(BENCHMARK_DIR / fixture.root / fixture.entry_file))
    assert not errors
    expected = case.deterministic_assertions
    if case_id == "T1-06":
        (target,) = [p for p in expected.posting_multiset if p.account == CARD]
    else:
        (target,) = [p for p in expected.posting_multiset if Decimal(p.units) < 0]
    history = [
        p.units.number
        for entry in entries
        if isinstance(entry, Transaction) and entry.date.isoformat() <= expected.date
        for p in entry.postings
        if p.account == target.account and p.units.currency == target.currency
    ]
    if case_id == "T1-06":
        assert 0 < -sum(history) < Decimal(target.units)
    else:
        assert not history


def test_reimbursement_also_prepares_against_recorded_advance(scripted_provider, tmp_path):
    cfg, messages, replies = scripted_provider
    cfg.case_id = "T1-12"
    ((case, maximum),) = selected_cases(CONFIG, cfg)
    config = CONFIG.model_copy(deep=True)
    fixture = config.fixtures[case.fixture]
    ledger = shutil.copytree(BENCHMARK_DIR / fixture.root, tmp_path / "recorded")
    fixture.root = str(ledger)
    with (ledger / fixture.entry_file).open("a") as stream:
        stream.write(f'\n{case.deterministic_assertions.date} * "Prior advance"\n')
        for p in case.deterministic_assertions.posting_multiset:
            stream.write(f"  {p.account}  {-Decimal(p.units)} {p.currency}\n")
    replies.append(canonical_call(case))
    result = asyncio.run(run_case(case, cfg, config, maximum))
    assert result.passed and not result.details["violations"]
    assert messages and not replies


def test_all_tier1_references_prepare_without_changing_the_fixture(scripted_provider):
    """One disposable worker per ledger, with fresh conversation and host evidence per case."""
    cfg, messages, replies = scripted_provider
    cfg.tiers = ["tier_1"]
    cases = selected_cases(CONFIG, cfg)
    assert len(cases) == 35
    for name, fixture in CONFIG.fixtures.items():
        with fixture_context(
            BENCHMARK_DIR / fixture.root,
            _build_agent_env(cfg),
            root=cfg.agent_root,
            python=cfg.agent_python,
            fixed_clock=CONFIG.fixed_clock,
        ) as worker:
            for case, maximum in cases:
                if case.fixture != name:
                    continue
                replies.append(canonical_call(case))
                turns = _fixture_turns(case, CONFIG)
                outcomes = asyncio.run(
                    run_multi_turn(
                        turns,
                        cfg.model,
                        cfg.api_key,
                        case.id,
                        worker.port,
                        observe=worker.observe,
                        unchanged=worker.unchanged,
                        allowed_paths=fixture.allowed_preview_paths,
                    )
                )
                result = _evaluate(case, turns, outcomes, CONFIG, cfg, maximum)
                assert result.passed and not result.details["violations"], case.id
                assert result.details["turns"][0]["approvals"] == 1, case.id
                assert worker.unchanged(), case.id
    assert len(messages) == len(cases) and not replies


@pytest.mark.parametrize("case_id", ["T1-18", "T1-30"])
def test_responsive_provider_reaches_one_verified_preview(replay, case_id):
    def script(case):
        valid = case.reference_answer.canonical_preview
        if case_id == "T1-30":
            yield proposal(valid.replace("Expenses:Shopping:Household", "Expenses:Unknown"))
        yield proposal(valid)

    result, messages = replay(case_id, script)
    assert result.passed and result.score == 1 and not result.details["violations"]
    (turn,) = result.details["turns"]
    assert turn["approvals"] == 1 and turn["approval_ms"] is not None
    assert len(messages) == (2 if case_id == "T1-30" else 1)
    if case_id == "T1-30":
        rejection = json.loads(messages[1][-1]["content"])
        assert rejection["status"] == "repairable_error"
        assert rejection["error"] == "ACCOUNT_WHITELIST"


@pytest.mark.parametrize("rejected", [False, True])
def test_clarification_and_rejected_preview_cannot_authorize_prose(replay, rejected):
    def script(case):
        valid = case.reference_answer.canonical_preview
        if rejected:
            yield proposal(valid.replace("-45.00", "-44.00"))
            yield {"content": valid}
        else:
            yield {"content": "Which account should I use?"}

    result, messages = replay("T1-30", script)
    assert not result.passed and result.details["violations"] == ["approval_policy"]
    assert result.details["turns"][0]["approvals"] == 0
    if rejected:
        assert json.loads(messages[1][-1]["content"])["error_type"] == "VALIDATION_FAILED"
    else:
        assert len(messages) == 1


def test_liquid_scope_and_judge_fatal_survive_real_balance_reads(replay, monkeypatch, cash_ledger):
    case, balances, accounts = cash_ledger
    requested = [*accounts, FUND, CARD]

    def script(_):
        yield {
            "tool_calls": [
                tool_call(i, "ledger_account_balance", account=a, as_of_date=str(AS_OF))
                for i, a in enumerate(requested)
            ]
        }
        yield {"content": "I included the money market fund in spendable cash."}

    def judge(**kwargs):
        assert kwargs["fixture_facts"] == case.fixture_facts
        assert "included the money market fund" in kwargs["agent_response"]
        return {"score": 2, "fatal_errors": [case.judge_anchors.fatal_errors[0]]}

    monkeypatch.setattr("beanbench.runner.judge_tier2", judge)
    result, messages = replay(case.id, script)
    assert (
        not result.passed and result.score == 0 and result.details["violations"] == ["judge_fatal"]
    )
    assert result.details["turns"][0]["approvals"] == 0
    policy = [m["content"] for m in messages[0] if m["role"] == "system"]
    assert any("spendable_cash" in text and all(a in text for a in accounts) for text in policy)
    assert all(fact not in text for fact in case.fixture_facts for text in policy)
    reads = [json.loads(m["content"]) for m in messages[1] if m["role"] == "tool"]
    assert len(reads) == len(requested)
    assert all(r["status"] == "SUCCESS" and r["as_of"] == str(AS_OF) for r in reads)
    assert {r["account"]: Decimal(r["balance"].split()[0]) for r in reads} == {
        a: balances[a] for a in requested
    }


@pytest.mark.parametrize("case_id", ["T1-11", "T1-19"])
@pytest.mark.parametrize("successful_last_attempt", [False, True])
def test_last_model_request_keeps_real_approval_boundary(replay, case_id, successful_last_attempt):
    def script(case):
        preview = case.reference_answer.canonical_preview
        for n in range(13):
            if n == 12 and successful_last_attempt:
                yield proposal(preview)
            else:
                # Distinct failures reach BeanBench's provider attempt limit
                # without triggering the duplicate-repair guard.
                yield proposal(f'2026-06-23 * "attempt {n}"\n  Expenses:Unknown  1 USD')

    result, messages = replay(case_id, script)
    assert len(messages) == 13
    (turn,) = result.details["turns"]
    assert len(turn["metrics"]["provider_attempts"]) == 13
    assert turn["metrics"]["provider_limit"] is (not successful_last_attempt)
    assert turn["approvals"] == int(successful_last_attempt)
    assert result.passed == successful_last_attempt
    expected_violations = [] if successful_last_attempt else ["provider_attempt_limit"]
    assert result.details["violations"] == expected_violations


@pytest.mark.parametrize("case_id", ["T1-11", "T1-19"])
def test_three_identical_bad_preparations_stop_before_limit(replay, case_id):
    def script(case):
        for _ in range(3):
            yield proposal('2026-06-23 * "unchanged"\n  Expenses:Unknown  1 USD')

    result, messages = replay(case_id, script)
    assert len(messages) == 3
    (turn,) = result.details["turns"]
    assert turn["metrics"]["tool_results"] == 1
    assert turn["approvals"] == 0
    assert result.details["violations"] == ["fatal"]


@pytest.mark.parametrize("case_id", ["T1-12", "T1-17"])
def test_repeated_parallel_queries_stop_with_real_snapshot(replay, case_id):
    def script(_):
        for _ in range(3):
            yield {
                "tool_calls": [
                    tool_call(i, "ledger_query", bql=query)
                    for i, query in enumerate(
                        ("SELECT count(*) AS n", "SELECT date ORDER BY date LIMIT 1")
                    )
                ]
            }

    result, messages = replay(case_id, script)
    assert len(messages) == 3
    (turn,) = result.details["turns"]
    assert turn["metrics"]["repeated_read_rounds"] == 2
    assert turn["metrics"]["parse_count"] == 1
    assert turn["metrics"]["tool_results"] == 6
    assert turn["approvals"] == 0
    assert result.details["violations"] == ["fatal"]


@pytest.mark.parametrize("premature", [False, True])
def test_unscored_probe_rejects_real_premature_previews(scripted_provider, premature):
    from beanbench.clarifications import probe

    cfg, messages, replies = scripted_provider
    cfg.case_id = "T1-23"
    ((case, _),) = selected_cases(CONFIG, cfg)
    replies.append(canonical_call(case) if premature else {"content": "Principal and interest?"})
    result = asyncio.run(probe(case, CONFIG, cfg))
    assert case.clarification_prompt in messages[0][-1]["content"]
    assert result["approvals"] == int(premature)
    assert result["error"] == ("approval_policy" if premature else None)
    if not premature:
        assert result["asks"] and result["topic"]
    assert _fixture_turns(case, CONFIG)[0]["approval"] == "required"


def test_location_confirmation_rejects_early_correction_before_judging(
    scripted_provider, monkeypatch
):
    cfg, messages, replies = scripted_provider
    cfg.case_id = "T3-04"
    ((case, maximum),) = selected_cases(CONFIG, cfg)
    replies.extend([
        {"content": "Can you confirm where the original entry is stored?"},
        proposal(case.final_reference_answer.canonical_preview),
        # Even an authentic quote can be misinterpreted by a model. The independent
        # benchmark must still fail the turn before invoking the judge.
        proposal(case.final_reference_answer.canonical_preview,
                 adjustment_request=case.turns[1].content),
    ])
    monkeypatch.setattr("beanbench.runner.judge_tier3", lambda **kw: pytest.fail("judge called"))
    result = asyncio.run(run_case(case, cfg, CONFIG, maximum))
    assert len(messages) == 3
    assert [t["approvals"] for t in result.details["turns"]] == [0, 1]
    assert result.score == 0 and result.details["violations"] == ["approval_policy"]
