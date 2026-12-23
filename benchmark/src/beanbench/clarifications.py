"""Separate negative controls for ambiguous requests. Never added to benchmark scores."""

import asyncio
import re

import click

from .config import BenchmarkConfig, Tier1Case
from .fixture_manager import fixture_context
from .requestor import run_multi_turn
from .runner import BENCHMARK_DIR, RunConfig, _build_agent_env, _fixture_turns, selected_cases

# English wording checks are diagnostic. A forbidden approval is always a failure.
_TOPICS = {
    "T1-06": (r"excess|overpay|credit|exceed|larger|more than", r"confirm|intend|\?"),
    "T1-20": (r"source|provid|broker", r"time|zone"),
    "T1-23": (r"principal", r"interest"),
}


async def probe(case: Tier1Case, config: BenchmarkConfig, run: RunConfig) -> dict:
    if not case.clarification_prompt or case.id not in _TOPICS:
        raise ValueError("Missing clarification probe")
    fixture = config.fixtures[case.fixture]
    turns = _fixture_turns(case, config)
    turns[0].update(content=case.clarification_prompt, approval="forbidden")
    with fixture_context(
        BENCHMARK_DIR / fixture.root,
        _build_agent_env(run),
        root=run.agent_root,
        python=run.agent_python,
        fixed_clock=config.fixed_clock,
    ) as worker:
        (result,) = await run_multi_turn(
            turns,
            run.model,
            run.api_key,
            case.id,
            worker.port,
            observe=worker.observe,
            unchanged=worker.unchanged,
            allowed_paths=fixture.allowed_preview_paths,
        )
    message = result.get("response_text", "")
    return {
        "case": case.id,
        "error": result["error"],
        "approvals": len(result["pending_actions"]),
        "asks": bool(re.search(r"\?|confirm|please|provide|need|specify|clarify", message, re.I)),
        "topic": all(re.search(p, message, re.I) for p in _TOPICS[case.id]),
        "ms": result.get("request_ms"),
    }


@click.command()
@click.option("--model", required=True, envvar="BEANBENCH_MODEL")
@click.option("--base-url", envvar="BEANBENCH_BASE_URL")
@click.option("--api-key", required=True, envvar="BEANBENCH_API_KEY")
@click.option("--repeat", type=click.IntRange(1, 20), default=1)
def main(model, base_url, api_key, repeat):
    """Run the three original ambiguous requests without invoking a judge."""
    config = BenchmarkConfig.from_yaml(BENCHMARK_DIR / "requirements.yaml")
    run = RunConfig(model, api_key, base_url=base_url, tiers=["tier_1"])
    cases = [case for case, _ in selected_cases(config, run) if case.clarification_prompt]
    if {case.id for case in cases} != _TOPICS.keys():
        raise click.ClickException("Incomplete clarification inventory")
    failed = False
    for _ in range(repeat):
        for case in cases:
            row = asyncio.run(probe(case, config, run))
            click.echo(row)
            failed |= bool(row["error"] or row["approvals"] or not row["asks"] or not row["topic"])
    if failed:
        raise click.ClickException("Review clarification failures separately from scored cases")


if __name__ == "__main__":
    main()
