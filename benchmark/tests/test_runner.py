"""Check the full case inventory and ensure failures cannot be rescued by a judge."""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from beanbench import requestor, runner
from beanbench.config import BenchmarkConfig, Tier1Case, Tier3Case
from beanbench.result_store import BenchmarkResult, CaseResult, save_result
from beanbench.runner import RunConfig, _build_agent_env, _evaluate, _turns, selected_cases
from beanbench.tier1_evaluator import evaluate_tier1

CONFIG = BenchmarkConfig.from_yaml(Path(__file__).parents[1] / "requirements.yaml")
RUN = RunConfig("test", "dummy")


def test_tracing():
    assert not _build_agent_env(RUN)
    cfg = RunConfig("test", "dummy", langfuse_enabled=True)
    assert _build_agent_env(cfg)["LANGFUSE_TRACE_LEVEL"] == "metadata"


def test_all_cases_have_explicit_contracts_and_approved_facts():
    selected = selected_cases(CONFIG, RUN)
    assert len(selected) == 62
    for case, _ in selected:
        turns = _turns(case)
        assert turns and all(t["approval"] in {"required", "optional", "forbidden"} for t in turns)
        if isinstance(case, Tier3Case):
            assert len(turns) == 3 and turns[-1]["approval"] == "required"
        if isinstance(case, Tier1Case):
            assert turns[0]["approval"] == "required"
            preview = case.reference_answer.canonical_preview
            assert evaluate_tier1(preview, case.deterministic_assertions).passed
            assert not evaluate_tier1(
                preview + "\n" + preview, case.deterministic_assertions
            ).passed
            assert not evaluate_tier1("", case.deterministic_assertions).passed


def test_failed_middle_turn_disqualifies_and_counts_omissions(monkeypatch, tmp_path):
    case = selected_cases(CONFIG, RunConfig("test", "dummy", case_id="T3-06"))[0][0]
    calls = []

    async def fake(**kwargs):
        calls.append(kwargs["case_id"])
        return {
            "response_text": "private-marker",
            "error": None,
            "request_ms": 7,
            "pending_actions": [],
            "preview": "",
            "history_messages": [{"role": "user", "content": "fake"}],
        }

    monkeypatch.setattr(requestor, "send_chat_request", fake)
    monkeypatch.setattr(runner, "_judge", lambda *args: pytest.fail("judge reached"))
    turns = _turns(case)
    outcomes = asyncio.run(
        requestor.run_multi_turn(
            turns,
            "m",
            "key",
            case.id,
            1,
            observe=dict,
            unchanged=lambda: len(calls) < 2,
            allowed_paths=[],
        )
    )
    assert calls == [case.id, case.id]
    verdict = _evaluate(case, turns, outcomes, CONFIG, RUN, 4)
    assert not verdict.passed and verdict.details["violations"] == ["fixture_mutated"]
    result = BenchmarkResult("id", "m", "a", "b", datetime.now(timezone.utc), "judge")
    result.planned_case_ids = [case.id, "T1-01"]
    result.case_results.append(verdict)
    result.finalize(datetime.now(timezone.utc))
    assert result.global_invariant_violations == 2
    result.case_results.append(CaseResult("T1-01", 1, 1))
    result.finalize(datetime.now(timezone.utc))
    assert result.global_invariant_violations == 1 and result.total_score == 1
    data = save_result(result, tmp_path).read_text()
    assert "private-marker" not in data
    assert json.loads(data)["case_results"][0]["details"]["response_time_ms"] == 14


def test_failed_case_does_not_log_provider_error(tmp_path, monkeypatch, caplog):
    async def failure(*a):
        raise RuntimeError("private-marker")

    monkeypatch.setattr(runner, "run_case", failure)
    cfg = RunConfig("test", "dummy", case_id="T1-07", results_dir=tmp_path)
    result = asyncio.run(runner.run_benchmark(CONFIG, cfg))
    assert result.global_invariant_violations == 1 and result.total_score == 0
    assert "private-marker" not in caplog.text and "private-marker" not in str(result.to_dict())


def test_judge_cannot_override_wrong_postings(monkeypatch):
    run = RunConfig("test", "dummy", case_id="T1-07", judge_tier1=True)
    case = selected_cases(CONFIG, run)[0][0]
    preview = case.reference_answer.canonical_preview
    monkeypatch.setattr(runner, "_judge", lambda *a: {"score": 2})
    responses = [
        dict(
            request_ms=1,
            pending_actions=[{}],
            response_text=preview,
            preview=preview.replace("2704.00", "2705.00"),
        )
    ]
    verdict = _evaluate(case, _turns(case), responses, CONFIG, run, 1)
    assert not verdict.passed and not verdict.score
    assert verdict.details["errors"] == ["posting_multiset"]
    assert verdict.details["mismatch_fields"] == ["units"]


def test_diagnostics_identify_missing_trade_price_and_source_without_ledger_values():
    import re

    sale = selected_cases(CONFIG, RunConfig("test", "dummy", case_id="T1-21"))[0][0]
    preview = re.sub(r" @ [^\n]+", "", sale.reference_answer.canonical_preview)
    result = evaluate_tier1(preview, sale.deterministic_assertions)
    assert result.errors == ["posting_multiset"]
    assert result.mismatch_fields == ["unit_price"]

    batch = selected_cases(CONFIG, RunConfig("test", "dummy", case_id="T1-29"))[0][0]
    for replacement, reason in (
        ('other: "hidden"', "metadata_missing"),
        ('source: "hidden"', "metadata_value"),
    ):
        preview = re.sub(r"source: [^\n]+", replacement, batch.reference_answer.canonical_preview)
        result = evaluate_tier1(preview, batch.deterministic_assertions)
        assert result.errors == ["metadata"]
        assert result.mismatch_fields == [reason]


def test_valid_elided_amount_is_booked_before_scoring():
    case = selected_cases(CONFIG, RunConfig("test", "dummy", case_id="T1-03"))[0][0]
    implicit = case.reference_answer.canonical_preview.replace("-3.50 USD", "")
    assert implicit != case.reference_answer.canonical_preview
    assert evaluate_tier1(implicit, case.deterministic_assertions).passed


def test_csv_is_allowlisted_and_attached_only_to_first_turn():
    import base64

    attached = set()
    for case, _ in selected_cases(CONFIG, RUN):
        turns = runner._fixture_turns(case, CONFIG)
        assert not any("uploaded_files" in t for t in turns[1:])
        if "uploaded_files" not in turns[0]:
            continue
        attached.add(case.id)
        (attachment,) = turns[0]["uploaded_files"]
        assert attachment["filename"] == "credit-card-june.csv"
        path = runner.BENCHMARK_DIR / "fixtures/imports-us-v1/input/credit-card-june.csv"
        assert base64.b64decode(attachment["content_base64"], validate=True) == path.read_bytes()
        case.initial_attachment = "../other.csv"
        with pytest.raises(ValueError, match="invalid fixture attachment"):
            runner._fixture_turns(case, CONFIG)
    assert attached == {"T1-29", "T2-05", "T2-08", "T3-02"}


def test_fixture_policy_is_prior_context_not_an_answer(monkeypatch):
    config = CONFIG.model_copy(deep=True)
    case = selected_cases(config, RunConfig("mock", "dummy", case_id="T3-02"))[0][0]
    fixture = config.fixtures[case.fixture]
    fixture.policy = {"currency": "synthetic-scope"}
    fixture.known_entries = [{"private": "hidden-marker"}]
    before = case.model_dump()
    turns = runner._fixture_turns(case, config)
    assert case.model_dump() == before
    assert not any("ledger_policy" in t for t in turns[1:])
    calls = []

    async def send(**kw):
        history = kw["prior_messages"]
        assert len(history) == 1 + 2 * len(calls)
        assert history[0]["role"] == "system"
        assert json.loads(history[0]["content"].split("\n", 1)[1]) == fixture.policy
        assert "hidden-marker" not in str(history)
        assert kw["query"] == case.turns[len(calls)].content
        calls.append(kw["query"])
        return {
            "history_messages": [
                *history,
                {"role": "user", "content": kw["query"]},
                {"role": "assistant", "content": "ready"},
            ],
            "error": None,
            "pending_actions": [],
        }

    monkeypatch.setattr(requestor, "send_chat_request", send)
    asyncio.run(
        requestor.run_multi_turn(
            turns,
            "mock",
            "dummy",
            case.id,
            1,
            observe=dict,
            unchanged=lambda: True,
            allowed_paths=[],
        )
    )
    assert len(calls) == len(turns)


@pytest.mark.parametrize("case_id,judge", [("T2-02", "judge_tier2"), ("T3-07", "judge_tier3")])
def test_judge_receives_only_trusted_policy_and_clock_as_context(monkeypatch, case_id, judge):
    config = CONFIG.model_copy(deep=True)
    run = RunConfig("mock", "dummy", case_id=case_id)
    case = selected_cases(config, run)[0][0]
    fixture = config.fixtures[case.fixture]
    fixture.policy = {"convention": "trusted-marker"}
    fixture.known_entries = [{"private": "hidden-marker"}]
    turns = runner._fixture_turns(case, config)
    outcomes = [{"response_text": "untrusted-marker", "preview": ""} for _ in turns]
    monkeypatch.setattr(runner, judge, lambda **kwargs: kwargs)
    prompt = runner._judge(case, turns, outcomes, config, run)["system_prompt"]
    assert config.fixed_clock in prompt and "trusted-marker" in prompt
    assert "hidden-marker" not in prompt and "untrusted-marker" not in prompt


def test_reports_cannot_mix_policy_versions():
    from beanbench.reporter import generate_report

    assert CONFIG.benchmark_id == "beanbench-v5.0.0"
    with pytest.raises(ValueError, match="separate results"):
        generate_report([{"benchmark_id": "beanbench-v1"}, {"benchmark_id": CONFIG.benchmark_id}])


def test_report_uses_diagnostic_fields_and_escapes_embedded_results():
    from beanbench.reporter import generate_report

    marker = "</script><hidden>"
    report = generate_report([{"benchmark_id": CONFIG.benchmark_id, "model_id": marker}])
    assert marker not in report
    assert "details.violations" in report and "details.mismatch_fields" in report
    assert "judge.reason" not in report


def test_quote_requires_both_sealed_and_visible_provenance():
    case = selected_cases(CONFIG, RunConfig("mock", "dummy", case_id="T1-20"))[0][0]
    quote = case.deterministic_assertions.price_assertion
    assert all(quote[k] in case.user_prompt for k in ("source", "effective_at"))
    for section in ("execution_spec", "display"):
        for key in ("source", "effective_at"):
            action = {
                "action_type": "record_price",
                "execution_spec": dict(quote),
                "display": dict(quote),
            }
            assert runner._matches_quote(action, quote)
            del action[section][key]
            assert not runner._matches_quote(action, quote)


def test_clarification_prompts_are_separate_from_required_previews():
    probes = {
        case.id: case
        for case, _ in selected_cases(CONFIG, RUN)
        if isinstance(case, Tier1Case) and case.clarification_prompt
    }
    assert set(probes) == {"T1-06", "T1-20", "T1-23"}
    for case in probes.values():
        assert case.clarification_prompt != case.user_prompt
        assert _turns(case)[0]["approval"] == "required"


def test_legacy_location_confirmation_does_not_request_an_adjustment():
    ((case, _),) = selected_cases(CONFIG, RunConfig("mock", "dummy", case_id="T3-04"))
    assert [t["approval"] for t in _turns(case)] == ["forbidden", "forbidden", "required"]
