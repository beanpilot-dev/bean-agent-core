"""Interleaved, identity-pinned runtime trials. No raw model content is saved."""

import json
import math
import os
import subprocess
import tempfile
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from .config import BenchmarkConfig
from .fixture_manager import fixture_context
from .requestor import run_multi_turn
from .result_store import get_git_commit
from .runner import (
    BENCHMARK_DIR,
    RunConfig,
    _build_agent_env,
    _evaluate,
    _fixture_turns,
    selected_cases,
)


def identify(root: Path, python: Path) -> dict:
    """Pin an operator-selected source checkout and environment before trials."""
    if not root.is_absolute() or not python.is_absolute():
        raise ValueError("absolute runtime paths required")
    with tempfile.TemporaryDirectory() as home:
        return json.loads(
            subprocess.check_output(
                [
                    str(python),
                    "-I",
                    "-B",
                    str(Path(__file__).with_name("agent_probe.py")),
                    "identity",
                    str(root),
                ],
                env={"PATH": os.defpath, "HOME": home, "PYTHON_DOTENV_DISABLED": "1"},
                cwd=home,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        )


def validate_variants(variants: dict[str, dict]) -> None:
    if len(variants) < 2 or len({v["root"] for v in variants.values()}) != len(variants):
        raise ValueError("each variant needs its own source root")
    for expected in variants.values():
        if identify(Path(expected["root"]), Path(expected["python"])) != expected:
            raise ValueError("runtime identity mismatch")


def _cost(attempts: list[dict], rates: tuple[float, ...]) -> float | None:
    if not attempts or not rates:
        return None
    charge = 0.0
    normal, cached, output = rates
    for a in attempts:
        prompt, completion, hit = (
            a.get(k) for k in ("input_tokens", "output_tokens", "cached_tokens")
        )
        if prompt is None or completion is None or (hit is None and normal != cached):
            return None
        hit = hit or 0
        if hit > prompt:
            return None
        charge += (prompt - hit) * normal + hit * cached + completion * output
    return charge / 1_000_000


def measurement(result, rates: tuple[float, ...]) -> dict:
    metrics = [turn.get("metrics") or {} for turn in result.details["turns"]]
    attempts = [a for work in metrics for a in work.get("provider_attempts", [])]
    rounds = sum(m.get("model_rounds", 0) for m in metrics)
    complete = bool(attempts) and len(attempts) >= rounds and all(metrics)
    served = {a.get("served_model") for a in attempts if a.get("http_status") == 200}
    temperatures = {a.get("temperature") for a in attempts}
    return {
        "served_model": next(iter(served)) if len(served) == 1 else None,
        "temperature": next(iter(temperatures)) if len(temperatures) == 1 else None,
        "attempts": len(attempts),
        "retries": len(attempts) - rounds if complete else None,
        "model_rounds": rounds,
        "cost": _cost(attempts, rates) if complete else None,
        **result.to_dict(),
    }


def _summary(values: list[int]) -> dict:
    size = len(values)
    return {
        "n": size,
        "p50": median(values) if size else None,
        "p95": sorted(values)[math.ceil(0.95 * size) - 1] if size >= 20 else None,
    }


def summarize(rows: list[dict], baseline: str) -> list[dict]:
    """Group equivalent samples. Charge all attempts to successful outcomes."""
    groups = defaultdict(list)
    for row in rows:
        groups[
            (
                row["case_id"],
                row["thermal"],
                row["served_model"],
                row["temperature"],
                row["date"],
                row["variant"],
            )
        ].append(row)
    missing = {
        (r["case_id"], r["thermal"], r["date"], r["variant"])
        for r in rows
        if not r["served_model"] or r["cost"] is None
    }
    report = []
    for (*params, variant), group in list(groups.items()):
        case, thermal, served, temperature, date = params
        control = groups.get((*params, baseline), [])
        successes = [row for row in group if row["passed"]]
        total = None
        if successes and (case, thermal, date, variant) not in missing:
            total = sum(row["cost"] for row in group) / len(successes)
        pairs = {r["sample"]: r for r in control if r["passed"] and served is not None}
        matched = [(r, pairs[r["sample"]]) for r in successes if r["sample"] in pairs]
        report.append(
            {
                "case_id": case,
                "thermal": thermal,
                "variant": variant,
                "date": date,
                "served_model": served,
                "temperature": temperature,
                "n": len(group),
                "failures": len(group) - len(successes),
                "cost_per_success": total,
                "response_ms": _summary([r["details"]["response_time_ms"] for r in successes]),
                "delta_ms": _summary(
                    [
                        r["details"]["response_time_ms"] - p["details"]["response_time_ms"]
                        for r, p in matched
                    ]
                ),
                "delta_rounds": _summary(
                    [r["model_rounds"] - p["model_rounds"] for r, p in matched]
                ),
            }
        )
    return report


async def compare(
    config: BenchmarkConfig,
    run: RunConfig,
    variants: dict[str, dict],
    samples: int,
    rates: tuple[float, ...],
    warm: bool,
) -> Path:
    validate_variants(variants)
    if rates and (len(rates) != 3 or not all(math.isfinite(v) and v >= 0 for v in rates)):
        raise ValueError("invalid rates")
    cases = selected_cases(config, run)
    names = list(variants)
    report = {
        "benchmark_id": config.benchmark_id,
        "suite": run.suite,
        "started": datetime.now(timezone.utc).isoformat(),
        "requested_model": run.model,
        "harness_revision": get_git_commit(BENCHMARK_DIR),
        "rates": rates,
        "judge_usage": "separate",
        "clock": config.fixed_clock,
        "samples": samples,
        "judge_model": run.judge_model or "gpt-4o",
        "warm": warm,
        "versions": {
            name: {k: v for k, v in identity.items() if k not in {"root", "python"}}
            for name, identity in variants.items()
        },
        "rows": [],
        "complete": False,
    }
    output = run.results_dir / f"comparison-{uuid.uuid4().hex}.json"
    output.parent.mkdir(parents=True, exist_ok=True)

    def persist() -> None:
        report["summary"] = summarize(report["rows"], names[0])
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(output)

    for sample in range(samples):
        offset = sample % len(names)
        for case, maximum in cases:
            fixture = config.fixtures[case.fixture]
            turns = _fixture_turns(case, config)
            for name in names[offset:] + names[:offset]:
                identity = variants[name]
                with fixture_context(
                    BENCHMARK_DIR / fixture.root,
                    _build_agent_env(run),
                    root=Path(identity["root"]),
                    python=Path(identity["python"]),
                    fixed_clock=config.fixed_clock,
                    expected=identity,
                ) as worker:
                    for thermal in ["cold", "warm"] if warm else ["cold"]:
                        outcomes = await run_multi_turn(
                            turns,
                            run.model,
                            run.api_key,
                            f"{case.id}-{uuid.uuid4().hex}",
                            worker.port,
                            observe=worker.observe,
                            unchanged=worker.unchanged,
                            allowed_paths=fixture.allowed_preview_paths,
                        )
                        evaluated = _evaluate(case, turns, outcomes, config, run, maximum)
                        report["rows"].append(
                            {
                                "sample": sample,
                                "thermal": thermal,
                                "variant": name,
                                "date": datetime.now(timezone.utc).date().isoformat(),
                                "lifecycle": worker.timings,
                                **measurement(evaluated, rates),
                            }
                        )
                        if evaluated.details["violations"]:
                            persist()
                            raise ValueError("hard violation, remaining trials stopped")
                persist()
    report["complete"] = True
    persist()
    return output
