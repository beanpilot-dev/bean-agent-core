"""Check reference feasibility separately from autonomous decisions and judge scores."""

import asyncio

from beanbench.config import Tier3Case
from beanbench.fixture_manager import fixture_context
from beanbench.requestor import run_multi_turn
from beanbench.runner import (
    BENCHMARK_DIR,
    RunConfig,
    _build_agent_env,
    _fixture_turns,
    selected_cases,
)
from beancount import loader
from beancount.core.data import Transaction
from beancount.parser import parser
from test_runtime_regressions import AS_OF, CONFIG, proposal
from test_runtime_regressions import scripted_provider as scripted_provider


def test_final_references_book_against_their_ledger() -> None:
    cases = selected_cases(CONFIG, RunConfig("mock", "dummy", tiers=["tier_3"]))
    assert len(cases) == 12
    for case, _ in cases:
        assert isinstance(case, Tier3Case)
        fixture = CONFIG.fixtures[case.fixture]
        ledger = BENCHMARK_DIR / fixture.root / fixture.entry_file
        preview = case.final_reference_answer.canonical_preview
        entries, errors, _ = parser.parse_string(preview)
        assert entries and not errors, case.id
        for entry in entries:
            assert isinstance(entry, Transaction), case.id
            if fixture.allowed_accounts:
                assert all(p.account in fixture.allowed_accounts for p in entry.postings), case.id
        # Validate against existing inventory, including lots at identical unit costs.
        _, errors, _ = loader.load_string(f'include "{ledger}"\n{preview}')
        assert not errors, case.id


def test_final_references_prepare_without_changing_the_fixture(scripted_provider) -> None:
    """Replay only the final action, without treating it as a multi-turn agent success."""
    cfg, messages, replies = scripted_provider
    cfg.tiers = ["tier_3"]
    cases = selected_cases(CONFIG, cfg)
    assert len(cases) == 12
    for name, fixture in CONFIG.fixtures.items():
        with fixture_context(
            BENCHMARK_DIR / fixture.root,
            _build_agent_env(cfg),
            root=cfg.agent_root,
            python=cfg.agent_python,
            fixed_clock=CONFIG.fixed_clock,
        ) as worker:
            for case, _ in cases:
                assert isinstance(case, Tier3Case)
                if case.fixture != name:
                    continue
                turns = _fixture_turns(case, CONFIG)
                final = turns[-1]
                assert final["approval"] == "required", case.id
                final["ledger_policy"] = turns[0]["ledger_policy"]
                replies.append(proposal(case.final_reference_answer.canonical_preview))
                if case.id == "T3-04":
                    replies.append(proposal(
                        case.final_reference_answer.canonical_preview,
                        adjustment_request=final["content"],
                    ))
                (outcome,) = asyncio.run(
                    run_multi_turn(
                        [final],
                        cfg.model,
                        cfg.api_key,
                        case.id,
                        worker.port,
                        observe=worker.observe,
                        unchanged=worker.unchanged,
                        allowed_paths=fixture.allowed_preview_paths,
                    )
                )
                assert outcome["error"] is None, case.id
                assert len(outcome["pending_actions"]) == 1, case.id
                assert outcome["preview"], case.id
                assert f'"as_of":"{AS_OF}"' in messages[-1][0]["content"], case.id
                assert worker.unchanged(), case.id
    assert len(messages) == len(cases) + 1 and not replies
