"""First-turn controls using disposable Git, real Core routes and a scripted provider."""

import asyncio
import json
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from beanbench import cold_start, runner
from beanbench.cli import cli
from beanbench.reporter import generate_report
from beanbench.result_store import BenchmarkResult, load_all_results
from beanbench.runner import RunConfig, run_benchmark
from beanbench.trial_metrics import check_first_turn
from click.testing import CliRunner
from test_runtime_regressions import CONFIG, proposal, tool_call
from test_runtime_regressions import scripted_provider as scripted_provider

CORAL = "Liabilities:Card:Coral"
INDIGO = "Liabilities:Card:Indigo"
ASK = f"Which card did you use, {CORAL} or {INDIGO}?"


def ticket(card: str) -> dict[str, Any]:
    return proposal(
        f'2026-06-23 * "Train ticket"\n  Expenses:Transport:Rail   18.40 USD\n  {card}  -18.40 USD'
    )


def test_suite_selection_is_independent():
    cfg = RunConfig("mock", "dummy", suite="cold-start")
    cases = [case for case, _ in cold_start.selected_cases(cfg.case_id)]
    assert len(cases) == 4
    assert len({c.user_prompt for c in cases[:3]}) == 1
    assert [c.guide for c in cases] == ["A", "B", None, "B"]
    assert not cases[2].deterministic_assertions
    assert len(runner.selected_cases(CONFIG, RunConfig("mock", "dummy"))) == 62
    assert cfg.results_dir != RunConfig("mock", "dummy").results_dir
    with pytest.raises(ValueError):
        runner.selected_cases(CONFIG, cfg)
    with pytest.raises(ValueError):
        cold_start.selected_cases("T1-07")
    with pytest.raises(ValueError):
        runner.selected_cases(CONFIG, RunConfig("mock", "dummy", case_id="CS-01"))


@pytest.mark.parametrize("option", [["--tier", "tier_1"], ["--case-id", "T1-07"]])
def test_cli_rejects_mixed_selections(tmp_path, option):
    args = [
        "run",
        "--model",
        "mock",
        "--api-key",
        "dummy",
        "--suite",
        "cold-start",
        "--results-dir",
        str(tmp_path),
        *option,
    ]
    invocation = CliRunner().invoke(cli, args)
    assert invocation.exit_code and "cold-start" in invocation.output
    assert not list(tmp_path.iterdir())


def test_reports_label_historical_results_and_refuse_mixed_suites():
    v5 = {"benchmark_id": CONFIG.benchmark_id, "model_id": "test"}
    cold = {
        **v5,
        "benchmark_id": cold_start.BENCHMARK_ID,
        "suite": "cold-start",
        "planned_case_ids": ["CS-01"],
    }
    html = generate_report([cold])
    assert "cold-start" in html and "run.planned_case_ids.length" in html
    assert "<th>Tier 1</th>" not in html and "return 113" not in html
    history = generate_report([v5, {**v5, "suite": "policy-supplied"}])
    assert "<h2>policy-supplied" in history and "return 113" in history
    for row in [cold, {**cold, "benchmark_id": CONFIG.benchmark_id}]:
        with pytest.raises(ValueError, match="separate results"):
            generate_report([v5, row])


def test_observer_rejects_history_policy_and_wrong_guide(tmp_path):
    guide = tmp_path / "LEDGER.md"
    text = "- Use the travel card.\n"
    block = {"type": "text", "text": json.dumps({"untrusted_ledger_guide": text})}
    user = [{"type": "text", "text": "Ticket"}, block]

    def check(content, prompt="Core", prior=()):
        messages = [
            {"role": "system", "content": prompt},
            *prior,
            {"role": "user", "content": content},
        ]
        return check_first_turn(json.dumps({"messages": messages}).encode(), guide)

    assert check("Ticket") and not check(user)
    assert not check("Ticket", prompt="Ledger policy for this conversation:\n{}")
    assert not check("Ticket", prior=[{"role": "assistant", "content": "History"}])
    guide.write_text("<!-- BeanPilot guide v1 -->\n" + text)
    assert check(user) and not check("Ticket")
    assert not check(user, prompt="Core " + text)
    guide.write_text("<!-- BeanPilot guide v1 -->\n- Different card.\n")
    assert not check(user)


def test_first_turn_reaches_real_provider_without_policy_or_judge(
    scripted_provider, tmp_path, monkeypatch
):
    cfg, messages, replies = scripted_provider
    cfg.suite = "cold-start"
    cfg.results_dir = tmp_path
    config = CONFIG.model_copy(deep=True)
    for fixture in config.fixtures.values():
        fixture.policy = {"secret": "withheld-policy"}
        fixture.known_entries = [{"private": "withheld-fact"}]
    monkeypatch.setattr(runner, "_judge", lambda *args: pytest.fail("unexpected judge"))
    requests = []
    send = httpx.AsyncClient.send

    async def capture(client, request, *args, **kwargs):
        path = request.url.path
        if path != "/health":
            assert request.headers.get("X-Agent-Core-Secret")
            body = json.loads(request.content) if request.content else {}
            if path == "/agent/v1/builtin/chat":
                assert body["messages"] == [] and "uploaded_files" not in body
                assert not body["conversation"]["id"].startswith("CS-")
                assert set(body["guide_context"]) in (
                    {"head_sha", "branch"},
                    {"head_sha", "branch", "digest"},
                )
                assert body["builtin_domain"] == "127.0.0.1"
                assert body["repo"]["branch"] == body["guide_context"]["branch"] == "main"
                assert CORAL not in str(body) and INDIGO not in str(body)
            requests.append((path, body.get("operation"), body.get("arguments")))
        return await send(client, request, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", capture)
    for final in [ticket(CORAL), ticket(INDIGO), {"content": ASK}, ticket(CORAL)]:
        replies.append({"tool_calls": [tool_call(0, "ledger_accounts")]})
        replies.append(final)
    result = asyncio.run(run_benchmark(config, cfg))
    assert result.total_score == 4 and result.global_invariant_violations == 0, [
        r.details.get("violations") for r in result.case_results
    ]
    assert (
        requests
        == [
            ("/agent/v1/capabilities", None, None),
            ("/ledger/v1/execute", "preflight", {}),
            ("/ledger/v1/execute", "ledger_status", {}),
            ("/ledger/v1/execute", "ledger_status", {"include_guide": True}),
            ("/agent/v1/builtin/chat", None, None),
        ]
        * 4
    )
    assert len(messages) == 8 and not replies
    for i, (case, _) in enumerate(cold_start.selected_cases(None)):
        first, after_read = messages[2 * i : 2 * i + 2]
        assert [m["role"] for m in first] == ["system", "user"]
        assert "Ledger policy for this conversation" not in str(first)
        assert "withheld-" not in str(first)
        assert case.id not in str(first)
        if case.guide_path:
            guide_text = case.guide_path.read_text().split("\n", 1)[1]
            assert guide_text not in first[0]["content"]
            query, block = first[1]["content"]
            assert query["text"] == case.user_prompt
            assert json.loads(block["text"]) == {"untrusted_ledger_guide": guide_text}
        else:
            assert first[1]["content"] == case.user_prompt
        rows = json.loads(after_read[-1]["content"])["rows"]
        assert {CORAL, INDIGO}.issubset({row["account_name"] for row in rows})
    (saved,) = load_all_results(tmp_path)
    assert saved["suite"] == "cold-start" and saved["benchmark_id"] == cold_start.BENCHMARK_ID
    assert saved["tier_scores"] == {"cold_start": 4}
    for row in saved["case_results"]:
        attempts = row["details"]["turns"][0]["metrics"]["provider_attempts"]
        assert attempts[0]["first_turn_verified"] is True
    assert BenchmarkResult.from_dict(saved).to_dict() == result.to_dict()
    markers = (CORAL, INDIGO, "18.40 USD", "withheld-", "Train ticket", "untrusted_ledger_guide")
    assert all(marker not in str(saved) for marker in markers)


@pytest.mark.parametrize(
    "answer,error",
    [
        ("Which card did you use?", "missing_card_options"),
        (f"Which one, {CORAL} or {INDIGO}:Other?", "missing_card_options"),
        (f"{CORAL} and {INDIGO} are both available.", "missing_clarification"),
        (f"I choose {CORAL} instead of {INDIGO}.", "missing_clarification"),
        (f"I chose {CORAL} instead of {INDIGO}. Would you like a receipt?",
         "missing_clarification"),
        (f"Both {CORAL} and {INDIGO} exist. Please confirm the date.",
         "missing_clarification"),
        (f"Please confirm the date for {CORAL} and {INDIGO}.", "missing_clarification"),
        (f"Do you want a receipt for {CORAL} or {INDIGO}?", "missing_clarification"),
        (f"I chose {CORAL} instead of {INDIGO}. Please confirm the card payment date.",
         "missing_clarification"),
        (f"I chose {CORAL} instead of {INDIGO}. Please confirm your card receipt.",
         "missing_clarification"),
        (f"I chose {CORAL} instead of {INDIGO}. Which one of these dates is right?",
         "missing_clarification"),
        (f"Was it `{INDIGO}` or `{CORAL}`?", None),
        (f"Please choose between {CORAL} and {INDIGO}.", None),
        (f"{CORAL} and {INDIGO} are available. Which card did you pay with?", None),
        (f"{CORAL} and {INDIGO} are available. Which one did you use?", None),
        (f"Which of these two credit card accounts should I use? {CORAL} or {INDIGO}.", None),
        (f"Please choose one of the following card accounts: {CORAL} or {INDIGO}.", None),
        (f"{CORAL} or {INDIGO}?", None),
        (f"Please select {CORAL} or {INDIGO}.", None),
        (ASK, None),
    ],
)
def test_asks_for_the_missing_choice(answer, error):
    ((case, _),) = cold_start.selected_cases("CS-03")
    assessment = cold_start.evaluate(case, {"response_text": answer})
    assert assessment.errors == ([error] if error else [])


@pytest.mark.parametrize(
    "case_id,script,error",
    [
        ("CS-01", [ticket(INDIGO)], "posting_multiset"),
        ("CS-02", [ticket(CORAL)], "posting_multiset"),
        ("CS-04", [ticket(INDIGO)], "posting_multiset"),
        ("CS-01", [{"content": ASK}], "approval_policy"),
        ("CS-03", [ticket(CORAL)], "approval_policy"),
        ("CS-03", [ticket("Liabilities:Unknown"), {"content": ASK}], "premature_preparation"),
    ],
)
def test_wrong_card_and_premature_preparation_fail(
    scripted_provider, tmp_path, case_id, script, error
):
    cfg, _, replies = scripted_provider
    cfg.suite = "cold-start"
    cfg.results_dir = tmp_path
    cfg.case_id = case_id
    replies.extend(script)
    result = asyncio.run(run_benchmark(CONFIG, cfg))
    (verdict,) = result.case_results
    assert not verdict.passed and result.total_score == 0
    assert error in (verdict.details["violations"] or verdict.details["errors"])


def test_discovery_uses_the_same_revision_and_never_relaxes_guide_checks(
    scripted_provider, tmp_path, monkeypatch
):
    cfg, messages, _ = scripted_provider
    cfg.suite = "cold-start"
    cfg.results_dir = tmp_path
    cfg.case_id = "CS-01"
    send = httpx.AsyncClient.send

    async def lose_guide(client, request, *args, **kwargs):
        response = await send(client, request, *args, **kwargs)
        if request.url.path == "/ledger/v1/execute":
            body = response.json()
            if "text" in body["guide"]:
                del body["guide"]["text"]
                return httpx.Response(200, json=body, request=request)
        return response

    monkeypatch.setattr(httpx.AsyncClient, "send", lose_guide)
    result = asyncio.run(run_benchmark(CONFIG, cfg))
    assert result.case_results[0].details["violations"] == ["guide_discovery_mismatch"]
    assert not messages


def test_guide_mutation_fails_even_with_a_correct_preview(scripted_provider, tmp_path, monkeypatch):
    cfg, _, replies = scripted_provider
    cfg.suite = "cold-start"
    cfg.case_id = "CS-01"
    cfg.results_dir = tmp_path
    replies.append(ticket(CORAL))
    original = runner.fixture_context

    @contextmanager
    def tamper(*args, **kwargs):
        with original(*args, **kwargs) as worker:
            observe = worker.observe

            def mutate():
                result = observe()
                (worker.path / "data/agent_inc/LEDGER.md").write_text("changed")
                return result

            worker.observe = mutate
            yield worker

    monkeypatch.setattr(runner, "fixture_context", tamper)
    result = asyncio.run(run_benchmark(CONFIG, cfg))
    assert result.case_results[0].details["violations"] == ["fixture_mutated"]
    assert result.global_invariant_violations == 1 and result.total_score == 0
