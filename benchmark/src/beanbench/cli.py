"""Click CLI for BeanBench."""

import asyncio
import logging
import os
import sys
from pathlib import Path

import click

from . import cold_start
from .config import BenchmarkConfig
from .result_store import load_all_results
from .runner import RunConfig, run_benchmark

BENCHMARK_DIR = Path(__file__).resolve().parent.parent.parent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("beanbench")
logging.getLogger("httpx").setLevel(logging.WARNING)


@click.group()
@click.version_option(version="0.1.0", prog_name="beanbench")
def cli():
    """BeanBench — benchmark Agent-Core as a trustworthy Beancount collaborator."""


@cli.command()
@click.option(
    "--suite",
    type=click.Choice(["policy-supplied", "cold-start"]),
    default="policy-supplied",
    show_default=True,
    help="Run the historical policy controls or the separate first-turn ledger checks.",
)
@click.option(
    "--model",
    required=True,
    help="Agent-core LLM model name",
    envvar="BEANBENCH_MODEL",
)
@click.option(
    "--base-url",
    help="Agent-core LLM base URL (e.g. https://api.deepseek.com)",
    envvar="BEANBENCH_BASE_URL",
)
@click.option(
    "--api-key",
    help="Agent-core LLM API key",
    envvar="BEANBENCH_API_KEY",
)
@click.option(
    "--judge-model",
    help="Judge LLM model name (default: gpt-4o)",
    envvar="BEANBENCH_JUDGE_MODEL",
)
@click.option(
    "--judge-base-url",
    help="Judge LLM base URL",
    envvar="BEANBENCH_JUDGE_BASE_URL",
)
@click.option(
    "--judge-api-key",
    help="Judge LLM API key",
    envvar="BEANBENCH_JUDGE_API_KEY",
)
@click.option(
    "--judge-tier1",
    is_flag=True,
    default=False,
    help="Record an advisory judge score for failed Tier 1 facts. Cannot override a hard check.",
)
@click.option(
    "--langfuse-enabled",
    is_flag=True,
    default=False,
    help="Enable Langfuse tracing in agent-core",
)
@click.option(
    "--langfuse-public-key",
    help="Langfuse public key",
    envvar="LANGFUSE_PUBLIC_KEY",
)
@click.option(
    "--langfuse-secret-key",
    help="Langfuse secret key",
    envvar="LANGFUSE_SECRET_KEY",
)
@click.option(
    "--langfuse-base-url",
    help="Langfuse base URL",
    envvar="LANGFUSE_BASE_URL",
)
@click.option(
    "--tier",
    "tiers",
    multiple=True,
    type=click.Choice(["tier_1", "tier_2", "tier_3"]),
    help="Run only specific tier(s). Repeatable. Default: all tiers.",
)
@click.option(
    "--case-id",
    help="Run one explicit case ID, e.g. T1-07. Respects --tier when provided.",
)
@click.option(
    "--results-dir",
    type=click.Path(path_type=Path),
    help="Output directory. Defaults to results/ or results-cold-start/ for cold starts.",
)
@click.option("--agent-root", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--agent-python", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def run(**kwargs):
    """Run the benchmark suite against a local agent-core instance."""
    tiers = list(kwargs.pop("tiers", []))
    suite = kwargs.pop("suite")
    cold = suite == "cold-start"
    if cold and (tiers or kwargs.get("judge_tier1")):
        raise click.UsageError("cold-start has no tiers or judge")

    config_path = BENCHMARK_DIR / "requirements.yaml"
    if not config_path.exists():
        click.echo(f"ERROR: Benchmark config not found at {config_path}", err=True)
        sys.exit(1)

    config = BenchmarkConfig.from_yaml(config_path)

    api_key = kwargs.pop("api_key") or os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        click.echo(
            "WARNING: Missing --api-key, BEANBENCH_API_KEY or OPENAI_API_KEY.",
            err=True,
        )

    run_config = RunConfig(
        suite=suite,
        model=kwargs.pop("model"),
        api_key=api_key,
        base_url=kwargs.pop("base_url"),
        judge_model=kwargs.pop("judge_model"),
        judge_api_key=kwargs.pop("judge_api_key"),
        judge_base_url=kwargs.pop("judge_base_url"),
        judge_tier1=kwargs.pop("judge_tier1", False),
        langfuse_enabled=kwargs.pop("langfuse_enabled", False),
        langfuse_public_key=kwargs.pop("langfuse_public_key"),
        langfuse_secret_key=kwargs.pop("langfuse_secret_key"),
        langfuse_base_url=kwargs.pop("langfuse_base_url"),
        tiers=tiers,
        case_id=kwargs.pop("case_id"),
        results_dir=kwargs.pop("results_dir"),
        agent_root=kwargs.pop("agent_root"),
        agent_python=kwargs.pop("agent_python"),
    )

    benchmark_id = cold_start.BENCHMARK_ID if cold else config.benchmark_id
    click.echo(f"BeanBench — {suite} ({benchmark_id})")
    click.echo(f"Model: {run_config.model}")
    if not cold:
        click.echo(f"Tiers: {', '.join(run_config.tiers)}")
    if run_config.case_id:
        click.echo(f"Case: {run_config.case_id}")
    click.echo(f"Results dir: {run_config.results_dir}")
    click.echo()

    try:
        result = asyncio.run(run_benchmark(config, run_config))
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo()
    click.echo("=" * 60)
    click.echo("  BENCHMARK COMPLETE")
    click.echo("=" * 60)
    click.echo(f"  Model:           {result.model_id}")
    click.echo(f"  Judge model:     {result.judge_model}")
    click.echo(
        f"  Duration:        {(result.completed_at - result.started_at).total_seconds():.0f}s"
    )
    click.echo(f"  Cases:           {len(result.case_results)}")
    for tier_key, score in sorted(result.tier_scores.items()):
        click.echo(f"  {tier_key}:        {score}")
    click.echo(f"  Total score:     {result.total_score}")
    click.echo(f"  Violations:      {result.global_invariant_violations}")
    click.echo()
    if cold and any(not case.passed for case in result.case_results):
        raise click.ClickException("Cold-start acceptance failed. Check the case diagnostics.")


@cli.command()
@click.option(
    "--results-dir",
    default=str(BENCHMARK_DIR / "results"),
    help="Directory containing result JSON files",
)
@click.option(
    "--output",
    default="benchmark-report.html",
    help="Output HTML file path",
)
def report(results_dir: str, output: str):
    """Generate a self-contained HTML report from benchmark results."""
    from .reporter import generate_report

    results_path = Path(results_dir)
    if not results_path.exists():
        click.echo(f"ERROR: Results directory not found: {results_path}", err=True)
        sys.exit(1)

    all_results = load_all_results(results_path)
    if not all_results:
        click.echo(f"No result files found in {results_path}", err=True)
        sys.exit(1)

    try:
        html = generate_report(all_results)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    output_path = Path(output)
    with open(output_path, "w") as f:
        f.write(html)

    click.echo(f"Report written to {output_path.resolve()}")
    click.echo(f"  Runs: {len(all_results)}")
    click.echo(f"  Models: {len(set(r.get('model_id', '?') for r in all_results))}")


@cli.command()
@click.option(
    "--agent-root", required=True, type=click.Path(path_type=Path, exists=True, file_okay=False)
)
@click.option(
    "--agent-python", required=True, type=click.Path(path_type=Path, exists=True, dir_okay=False)
)
def identify(agent_root: Path, agent_python: Path) -> None:
    """Print a private runtime manifest for a clean worktree."""
    import json
    import subprocess

    from .comparison import identify

    try:
        click.echo(json.dumps(identify(agent_root, agent_python), indent=2))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException("Unable to identify clean runtime") from exc


@cli.command()
@click.option(
    "--variant", multiple=True, required=True, type=(str, click.Path(exists=True, path_type=Path))
)
@click.option("--model", required=True, envvar="BEANBENCH_MODEL")
@click.option("--case-id", required=True)
@click.option("--samples", type=click.IntRange(min=1), required=True)
@click.option("--warm", is_flag=True)
@click.option(
    "--rates", nargs=3, type=float, help="Per million input, cached input, output tokens."
)
@click.option("--base-url", required=True, envvar="BEANBENCH_BASE_URL")
@click.option("--results-dir", type=click.Path(path_type=Path), required=True)
def compare(variant, model, case_id, samples, warm, rates, base_url, results_dir):
    """Interleave variants against one case. Supply credentials through the environment."""
    import json
    import subprocess

    from .comparison import compare

    key = os.getenv("BEANBENCH_API_KEY")
    if not key or len({k for k, _ in variant}) != len(variant):
        raise click.ClickException("Set BEANBENCH_API_KEY and provide distinct variant labels")
    config = BenchmarkConfig.from_yaml(BENCHMARK_DIR / "requirements.yaml")
    run = RunConfig(
        model,
        key,
        base_url=base_url,
        case_id=case_id,
        results_dir=results_dir,
        judge_model=os.getenv("BEANBENCH_JUDGE_MODEL"),
    )
    try:
        variants = {k: json.loads(p.read_text()) for k, p in variant}
        path = asyncio.run(compare(config, run, variants, samples, rates or (), warm))
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise click.ClickException(
            "Comparison stopped. Check identities and hard violations."
        ) from exc
    click.echo(path)
