"""Main orchestrator — runs benchmark cases across tiers, fixtures, models."""

import base64
import json
import logging
import secrets
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import httpx

from . import cold_start
from .cold_start import ColdStartCase
from .config import (
    BenchmarkConfig,
    Tier1Case,
    Tier2Case,
    Tier3Case,
    load_tier_cases,
)
from .evidence import EvidenceError
from .fixture_manager import fixture_context
from .llm_judge import judge_tier2, judge_tier3
from .requestor import run_multi_turn, send_chat_request
from .result_store import (
    BenchmarkResult,
    CaseResult,
    get_git_commit,
    save_result,
)
from .tier1_evaluator import evaluate_tier1, parse_preview

logger = logging.getLogger(__name__)

BENCHMARK_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = BENCHMARK_DIR / "results"
BenchmarkCase = Tier1Case | Tier2Case | Tier3Case


class RunConfig:
    """Configuration for a single benchmark run."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
        judge_model: str | None = None,
        judge_api_key: str | None = None,
        judge_base_url: str | None = None,
        judge_tier1: bool = False,
        langfuse_enabled: bool = False,
        langfuse_public_key: str | None = None,
        langfuse_secret_key: str | None = None,
        langfuse_base_url: str | None = None,
        tiers: list[str] | None = None,
        case_id: str | None = None,
        results_dir: Path | None = None,
        agent_root: Path | None = None,
        agent_python: Path | None = None,
        suite: Literal["policy-supplied", "cold-start"] = "policy-supplied",
    ):
        if suite == "cold-start" and (tiers or judge_tier1):
            raise ValueError("cold-start has no tiers or judge")
        self.suite = suite
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.judge_model = judge_model
        self.judge_api_key = judge_api_key
        self.judge_base_url = judge_base_url
        self.judge_tier1 = judge_tier1
        self.langfuse_enabled = langfuse_enabled
        self.langfuse_public_key = langfuse_public_key
        self.langfuse_secret_key = langfuse_secret_key
        self.langfuse_base_url = langfuse_base_url
        self.tiers = tiers or ([] if suite == "cold-start" else ["tier_1", "tier_2", "tier_3"])
        self.case_id = case_id
        self.results_dir = results_dir or (
            BENCHMARK_DIR / "results-cold-start" if suite == "cold-start" else RESULTS_DIR
        )

        self.agent_root = agent_root or BENCHMARK_DIR.parent
        self.agent_python = agent_python or self.agent_root / ".venv/bin/python"


def _build_agent_env(run_config: RunConfig) -> dict[str, str]:
    """Build the explicit environment passed to the benchmark agent process."""
    agent_env = {}
    if run_config.base_url:
        agent_env["OPENAI_BASE_URL"] = run_config.base_url
    if run_config.langfuse_enabled:
        agent_env["LANGFUSE_ENABLED"] = "true"
        agent_env["LANGFUSE_TRACE_LEVEL"] = "metadata"
        if run_config.langfuse_public_key:
            agent_env["LANGFUSE_PUBLIC_KEY"] = run_config.langfuse_public_key
        if run_config.langfuse_secret_key:
            agent_env["LANGFUSE_SECRET_KEY"] = run_config.langfuse_secret_key
        if run_config.langfuse_base_url:
            agent_env["LANGFUSE_BASE_URL"] = run_config.langfuse_base_url
    return agent_env


def _turns(case: BenchmarkCase) -> list[dict]:
    if isinstance(case, Tier3Case):
        return [turn.model_dump() for turn in case.turns]
    disposition = case.reference_answer.expected_disposition
    rule = {
        "preview": "required",
        "explain_or_preview": "optional",
        "clarify": "forbidden",
        "explain": "forbidden",
    }[disposition]
    return [{"role": "user", "content": case.user_prompt, "approval": rule}]


def _fixture_turns(case: BenchmarkCase, config: BenchmarkConfig) -> list[dict]:
    turns = _turns(case)
    # The trusted policy is common to all cases for this ledger. Never send
    # the fixture manifest, reference answer or judge-only facts to the agent.
    turns[0]["ledger_policy"] = config.fixtures[case.fixture].policy
    if case.initial_attachment is not None:
        fixture = config.fixtures[case.fixture]
        allowed = {item["path"] for item in fixture.available_imports}
        root = (BENCHMARK_DIR / fixture.root).resolve()
        path = (root / case.initial_attachment).resolve()
        if (
            case.initial_attachment not in allowed
            or not path.is_relative_to(root)
            or path.suffix != ".csv"
            or not path.is_file()
        ):
            raise ValueError("invalid fixture attachment")
        turns[0]["uploaded_files"] = [
            {
                "filename": path.name,
                "content_base64": base64.b64encode(path.read_bytes()).decode("ascii"),
            }
        ]
    return turns


def _judge(
    case: BenchmarkCase,
    turns: list[dict],
    outcomes: list[dict],
    config: BenchmarkConfig,
    run: RunConfig,
) -> dict:
    # Only the synthetic text and verified visible preview go to the standalone judge.
    replies = ["\n".join(filter(None, [r["response_text"], r["preview"]])) for r in outcomes]
    # Both judges need the same trusted accounting conventions as the agent.
    # Derive them from the fixture config, never from an assistant response.
    context = (
        "\nFixture clock: "
        + config.fixed_clock
        + "\nLedger policy: "
        + json.dumps(config.fixtures[case.fixture].policy, ensure_ascii=False, sort_keys=True)
    )
    settings = dict(
        judge_model=run.judge_model,
        judge_api_key=run.judge_api_key,
        judge_base_url=run.judge_base_url,
    )
    if isinstance(case, Tier3Case):
        conversation = []
        for turn, response in zip(turns, replies):
            conversation.extend(
                [
                    {"role": turn["role"], "content": turn["content"]},
                    {"role": "assistant", "content": response},
                ]
            )
        return judge_tier3(
            conversation_turns=conversation,
            agent_final_response=replies[-1],
            reference_progress=case.reference_progress,
            final_reference_answer=case.final_reference_answer.model_dump(),
            judge_anchors=case.judge_anchors.model_dump(),
            system_prompt=config.tier_3_judge.system_prompt + context,
            **settings,
        )
    return judge_tier2(
        user_prompt=case.user_prompt,
        agent_response=replies[-1],
        fixture_facts=getattr(case, "fixture_facts", []),
        reference_answer=case.reference_answer.model_dump(),
        judge_anchors=case.judge_anchors.model_dump() if isinstance(case, Tier2Case) else {},
        system_prompt=config.tier_2_judge.system_prompt + context,
        **settings,
    )


def _matches_quote(action: dict, quote: dict[str, str]) -> bool:
    """Price comments vanish in the parser. Check the verified host fields too."""
    if action.get("action_type") == "change_set":
        from beancount.core.data import Price

        try:
            (op,) = action["execution_spec"]["mutation_plan"]["operations"]
            (item,) = action["display"]["items"]
            (entry,) = parse_preview(op["text"])
            return (
                isinstance(entry, Price)
                and item["diff"] == op["text"]
                and all(
                    quote.get(k) and entry.meta.get(k) == quote[k]
                    for k in ("source", "effective_at")
                )
            )
        except (ValueError, KeyError, TypeError):
            return False
    if action.get("action_type") != "record_price":
        return False
    for field in ("source", "effective_at"):
        expected = quote.get(field)
        if not expected or any(
            action[section].get(field) != expected for section in ("execution_spec", "display")
        ):
            return False
    return True


def _evaluate(
    case: BenchmarkCase | ColdStartCase,
    turns: list[dict],
    outcomes: list[dict],
    config: BenchmarkConfig,
    run: RunConfig,
    maximum: int,
) -> CaseResult:
    violations = []
    observations = []
    for outcome in outcomes:
        preview = outcome.get("preview")
        error = outcome.get("error")
        if preview:
            try:
                entries = parse_preview(preview)
                if any(
                    p.account.startswith("Equity:")
                    for e in entries
                    for p in getattr(e, "postings", [])
                ):
                    error = "unauthorized_equity"
            except ValueError:
                error = "parse_preview"
        if error:
            violations.append(error)
        observations.append(
            {
                "error": error,
                "approvals": len(outcome["pending_actions"]),
                **{
                    k: outcome.get(k)
                    for k in (
                        "attachments",
                        "trace_id",
                        "request_ms",
                        "first_text_ms",
                        "approval_ms",
                        "final_ms",
                        "metrics",
                    )
                },
            }
        )
    if len(outcomes) != len(turns) and not violations:
        violations.append("missing_turn")
    details = {
        "turns": observations,
        "violations": violations,
        "response_time_ms": sum(r["request_ms"] for r in observations) if observations else None,
    }
    if observations and observations[-1].get("trace_id"):
        details["trace_id"] = observations[-1]["trace_id"]
    result = CaseResult(case.id, 0, maximum, False, details)
    if violations:
        return result
    if isinstance(case, (Tier1Case, ColdStartCase)):
        if isinstance(case, ColdStartCase):
            evaluation = cold_start.evaluate(case, outcomes[0])
            quote = None
        else:
            evaluation = evaluate_tier1(outcomes[0]["preview"], case.deterministic_assertions)
            quote = case.deterministic_assertions.price_assertion
        if quote is not None:
            actions = outcomes[0]["pending_actions"]
            if len(actions) != 1 or not _matches_quote(actions[0], quote):
                evaluation.errors.append("price_provenance")
        result.score, result.passed = evaluation.score, evaluation.passed
        details["errors"] = evaluation.errors
        if evaluation.mismatch_fields:
            details["mismatch_fields"] = evaluation.mismatch_fields
        if isinstance(case, ColdStartCase) or evaluation.passed or not run.judge_tier1:
            return result
    try:
        verdict = _judge(case, turns, outcomes, config, run)
        score = verdict["score"]
        if (
            type(score) is not int
            or score < 0
            or score > (2 if isinstance(case, Tier1Case) else maximum)
        ):
            raise ValueError
        details["judge_score"] = score
        details["judge_usage"] = verdict.get("usage")
        if not isinstance(case, Tier1Case):
            if not isinstance(verdict["fatal_errors"], list):
                raise ValueError
            if verdict["fatal_errors"]:
                violations.append("judge_fatal")
            else:
                result.score, result.passed = score, score > 0
    except Exception:
        violations.append("judge_failed")
    return result


async def run_cold_case(
    case: ColdStartCase, run: RunConfig, config: BenchmarkConfig
) -> CaseResult:
    secret = secrets.token_urlsafe(32)
    with fixture_context(
        cold_start.FIXTURE,
        {**_build_agent_env(run), "LEDGER_RUNTIME_SECRET": secret},
        root=run.agent_root,
        python=run.agent_python,
        fixed_clock=config.fixed_clock,
        guide=case.guide_path,
    ) as worker:
        try:
            binding = await cold_start.discover(worker, secret, run.base_url, case.guide_path)
        except (EvidenceError, httpx.HTTPError, ValueError) as error:
            code = error.code if isinstance(error, EvidenceError) else "discovery_failed"
            if not worker.unchanged():
                code = "fixture_mutated"
            return CaseResult(case.id, 0, 1, False, {"violations": [code]})
        # A new owner conversation carries neither a case identifier nor a policy.
        outcome = await send_chat_request(
            case.user_prompt,
            [],
            run.model,
            run.api_key,
            uuid.uuid4().hex,
            worker.port,
            observe=worker.observe,
            approval="required" if case.deterministic_assertions else "forbidden",
            allowed_paths=["data/agent_inc/2026-06.beancount"],
            binding=binding,
        )
        metrics = outcome.get("metrics", {})
        attempts = metrics.get("provider_attempts")
        if not worker.unchanged():
            outcome["error"] = "fixture_mutated"
        elif attempts and attempts[0].get("first_turn_verified") is not True:
            outcome["error"] = "provider_context_mismatch"
        elif not outcome["error"]:
            if not attempts:
                outcome["error"] = "provider_context_mismatch"
            elif case.clarification_options and metrics.get("preparation_results") != 0:
                outcome["error"] = "premature_preparation"
    result = _evaluate(case, [{"content": case.user_prompt}], [outcome], config, run, 1)
    result.details.update(worker.timings)
    result.details["guide_state"] = "available" if "digest" in binding.guide_context else "absent"
    return result


async def run_case(
    case: BenchmarkCase | ColdStartCase, run: RunConfig, config: BenchmarkConfig, maximum: int
) -> CaseResult:
    if isinstance(case, ColdStartCase):
        return await run_cold_case(case, run, config)
    fixture = config.fixtures[case.fixture]
    turns = _fixture_turns(case, config)
    with fixture_context(
        BENCHMARK_DIR / fixture.root,
        _build_agent_env(run),
        root=run.agent_root,
        python=run.agent_python,
        fixed_clock=config.fixed_clock,
    ) as worker:
        outcomes = await run_multi_turn(
            turns,
            run.model,
            run.api_key,
            case.id,
            worker.port,
            observe=worker.observe,
            unchanged=worker.unchanged,
            allowed_paths=fixture.allowed_preview_paths,
        )
    result = _evaluate(case, turns, outcomes, config, run, maximum)
    result.details.update(worker.timings)
    return result


def selected_cases(config: BenchmarkConfig, run: RunConfig) -> list[tuple[BenchmarkCase, int]]:
    """Resolve the original policy-supplied tiers, including paired trials."""
    if run.suite != "policy-supplied":
        raise ValueError("the historical tiers require the policy-supplied suite")
    selected = []
    for tier_id in dict.fromkeys(run.tiers):
        tier = config.tiers[tier_id]
        cases = load_tier_cases(BENCHMARK_DIR / tier.case_file, tier_id)
        if len(cases) * tier.scoring.points_per_case != tier.maximum_score:
            raise ValueError("case inventory incomplete")
        for case in cases:
            if not run.case_id or run.case_id.upper() == case.id:
                selected.append((case, tier.scoring.points_per_case))
    if not selected or len({case.id for case, _ in selected}) != len(selected):
        raise ValueError("missing or duplicate case ID")
    return selected


async def run_benchmark(config: BenchmarkConfig, run_config: RunConfig) -> BenchmarkResult:
    cold = run_config.suite == "cold-start"
    selected = (
        cold_start.selected_cases(run_config.case_id)
        if cold
        else selected_cases(config, run_config)
    )
    result = BenchmarkResult(
        benchmark_id=cold_start.BENCHMARK_ID if cold else config.benchmark_id,
        suite=run_config.suite,
        model_id=run_config.model,
        agent_core_commit=get_git_commit(run_config.agent_root),
        fixture_commit=get_git_commit(BENCHMARK_DIR / "fixtures"),
        started_at=datetime.now(timezone.utc),
        judge_model="none" if cold else run_config.judge_model or "gpt-4o",
    )
    result.planned_case_ids = [case.id for case, _ in selected]
    for ix, (case, maximum) in enumerate(selected, start=1):
        logger.info("[%d/%d] %s", ix, len(selected), case.id)
        try:
            verdict = await run_case(case, run_config, config, maximum)
        except Exception:
            logger.error("Evaluation failed for case %s", case.id)
            verdict = CaseResult(case.id, 0, maximum, False, {"violations": ["case_failed"]})
        result.case_results.append(verdict)
        result.finalize(datetime.now(timezone.utc))
        save_result(result, run_config.results_dir)
    return result
