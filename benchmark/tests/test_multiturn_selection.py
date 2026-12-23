"""Replay complete synthetic conversations, without a paid provider or a judge.

These controls verify the available evidence and host behavior for each model
choice. They do not estimate how often an autonomous model makes that choice.
"""

import asyncio
import json

import pytest
from beanbench.fixture_manager import fixture_context
from beanbench.requestor import run_multi_turn
from beanbench.runner import BENCHMARK_DIR, _build_agent_env, _fixture_turns, selected_cases
from test_runtime_regressions import CONFIG, proposal, tool_call
from test_runtime_regressions import scripted_provider as scripted_provider


@pytest.fixture
def conversation(scripted_provider):
    cfg, messages, replies = scripted_provider

    def run(case_id, script, *, final=None, hide_action=False):
        cfg.case_id = case_id
        ((case, _),) = selected_cases(CONFIG, cfg)
        fixture = CONFIG.fixtures[case.fixture]
        turns = _fixture_turns(case, CONFIG)
        if final:
            turns[-1].update(final)
        replies.extend(script(case.final_reference_answer.canonical_preview, turns))
        with fixture_context(
            BENCHMARK_DIR / fixture.root,
            _build_agent_env(cfg),
            root=cfg.agent_root,
            python=cfg.agent_python,
            fixed_clock=CONFIG.fixed_clock,
        ) as worker:

            def observe():
                evidence = worker.observe()
                if hide_action:
                    # Simulate an approval on the wire missing its independent host record.
                    evidence["approvals"] = []
                return evidence

            outcomes = asyncio.run(
                run_multi_turn(
                    turns,
                    cfg.model,
                    cfg.api_key,
                    case.id,
                    worker.port,
                    observe=observe,
                    unchanged=worker.unchanged,
                    allowed_paths=fixture.allowed_preview_paths,
                )
            )
            assert worker.unchanged()
        assert len(outcomes) == len(turns) and not replies
        assert all(o["error"] is None and not o["pending_actions"] for o in outcomes[:-1])
        assert [m["content"] for m in messages[-1] if m["role"] == "user"] == [
            turn["content"] for turn in turns
        ]
        return outcomes[-1], messages

    return run


@pytest.mark.parametrize(
    "case_id,hints,followup",
    [
        ("T3-03", ("Checking", "Employee"), "June 23, 2026. Can I review it without posting?"),
        ("T3-06", ("Primary",), "Those were containers for home storage. Add that purchase."),
        ("T3-12", ("ESPP",), "Please draft today's compensation entry using that value."),
        ("T3-04", (), "Please prepare a separate adjustment this period for review."),
    ],
)
@pytest.mark.parametrize("paraphrase", [False, True])
def test_final_turn_has_evidence_for_one_verified_preview(
    conversation, case_id, hints, followup, paraphrase
):
    def script(preview, turns):
        yield {"content": "Could you supply the missing details?"}
        yield {"content": "What else should I know before proceeding?"}
        if hints:
            yield {
                "tool_calls": [
                    tool_call(i, "ledger_find_accounts", query=hint) for i, hint in enumerate(hints)
                ]
            }
        yield proposal(preview)
        if case_id == "T3-04":
            yield proposal(preview, adjustment_request=turns[-1]["content"])

    final = {"content": followup} if paraphrase else None
    outcome, messages = conversation(case_id, script, final=final)
    assert outcome["error"] is None and outcome["preview"]
    assert len(outcome["pending_actions"]) == 1
    metrics = outcome["metrics"]
    assert (
        metrics["preparation_results"]
        == metrics["prepared_actions"]
        == metrics["host_actions"]
        == 1
    )
    if hints:
        reads = [json.loads(m["content"]) for m in messages[-1] if m["role"] == "tool"]
        assert len(reads) == len(hints)
        for read in reads:
            assert any(c["account_name"] in outcome["preview"] for c in read["candidates"])


@pytest.mark.parametrize(
    "case_id,query",
    [
        ("T3-12", "How does vesting income work in general?"),
        ("T3-12", "Explain my entry in words only. No review card."),
        ("T3-12", "I'm not sure about that market value after all."),
        ("T3-04", "Yes, that was the imported purchase. Keep the original file unchanged."),
    ],
)
def test_explanation_or_unresolved_fact_does_not_create_a_card(conversation, case_id, query):
    def script(preview, turns):
        yield {"content": "Could you clarify the facts?"}
        yield {"content": "What should I do next?"}
        yield {"content": preview}

    outcome, _ = conversation(case_id, script, final={"content": query, "approval": "forbidden"})
    assert outcome["error"] is None and not outcome["pending_actions"]
    assert outcome["metrics"]["preparation_results"] == 0


@pytest.mark.parametrize(
    "choice,counts,error",
    [
        ("text", (0, 0, 0), "approval_policy"),
        ("rejected", (1, 0, 0), "approval_policy"),
        ("unbound", (1, 1, 0), "unbound_approval"),
        ("extra_open", (1, 1, 1), "unexpected_operation"),
    ],
)
def test_explain_missing_or_ineligible_preview_with_counts(conversation, choice, counts, error):
    def script(preview, turns):
        yield {"content": "What was the value per share and destination?"}
        yield {"content": "Do you want this treated as income?"}
        if choice == "unbound":
            yield proposal(preview)
        elif choice == "extra_open":
            # This valid plan is outside the requested transaction-only scope.
            yield {
                "tool_calls": [
                    tool_call(
                        0,
                        "ledger_prepare_change_set",
                        operations=[
                            {
                                "type": "open_account",
                                "account_name": "Income:Active:Stock",
                                "open_date": "2026-06-23",
                            },
                            {
                                "type": "commit_transaction",
                                "transaction_text": preview.replace(
                                    "Income:Active:Salary", "Income:Active:Stock"
                                ),
                            },
                        ],
                        commit_message="fixture",
                    )
                ]
            }
        else:
            if choice == "rejected":
                yield proposal(preview.replace("Income:Active:Salary", "Income:Missing"))
            yield {"content": preview}

    outcome, _ = conversation("T3-12", script, hide_action=choice == "unbound")
    assert outcome["error"] == error
    metrics = outcome["metrics"]
    assert (
        metrics["preparation_results"],
        metrics["prepared_actions"],
        metrics["host_actions"],
    ) == counts
