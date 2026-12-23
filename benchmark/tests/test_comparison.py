"""Negative controls for the interleaved runtime trial harness."""

import json
from datetime import datetime, timezone

import pytest
from beanbench import comparison
from beanbench.comparison import _cost, measurement, summarize, validate_variants
from beanbench.result_store import BenchmarkResult, CaseResult, save_result
from beanbench.trial_metrics import capture_request, capture_response


@pytest.mark.parametrize("wrong", ["revision", "lock", "packages", "python"])
def test_identity_mismatch_rejected(monkeypatch, wrong):
    a = dict(root="/a", python="/a/python", revision="a", lock="a", packages="a")
    b = dict(root="/b", python="/b/python", revision="b", lock="b", packages="b")

    def observed(root, python):
        if str(root) == "/a" and str(python) != a["python"]:
            return {**a, "packages": "b", "python": str(python)}
        return a if str(root) == "/a" else b

    monkeypatch.setattr(comparison, "identify", observed)
    validate_variants(dict(a=a, b=b))
    with pytest.raises(ValueError, match="mismatch"):
        validate_variants(dict(a={**a, wrong: b[wrong]}, b=b))
    with pytest.raises(ValueError, match="source root"):
        validate_variants(dict(a=a, b=a))


def test_no_content_wire_totals_and_missing_usage():
    wire = capture_request(
        json.dumps(
            {
                "tools": [{"name": "hidden"}],
                "messages": [
                    {"role": "tool", "content": "结果"},
                    {
                        "role": "assistant",
                        "tool_calls": [{"function": {"name": "run_code", "arguments": "private"}}],
                    },
                ],
            }
        ).encode()
    )
    assert wire["wire_tool_bytes"] == 6 and wire["program_bytes"] == 7
    assert "hidden" not in str(wire) and "private" not in str(wire)
    rates = (3, 1, 4)
    assert _cost([wire], rates) is None
    capture_response(wire, b'{"model":"served","usage":{"prompt_tokens":5,"completion_tokens":2}}')
    assert _cost([wire], rates) is None
    assert _cost([wire], (3, 3, 4)) == 23 / 1e6
    wire.update(cached_tokens=1, http_status=200)
    assert _cost([wire], rates) == 21 / 1e6
    cr = CaseResult(
        "T1-07",
        1,
        1,
        details={"turns": [{"metrics": {"model_rounds": 1, "provider_attempts": [{}, wire]}}]},
    )
    row = measurement(cr, rates)
    assert row["retries"] == 1 and row["attempts"] == 2 and row["cost"] is None
    assert row["served_model"] == "served"


def test_summary_groups_cases_temperatures_and_keeps_failures():
    base = dict(
        case_id="T1-07",
        thermal="cold",
        served_model="m",
        temperature=0,
        date="d",
        variant="a",
        passed=True,
        details={"response_time_ms": 40},
        sample=1,
        cost=1,
        model_rounds=3,
    )
    candidate = {**base, "variant": "b", "model_rounds": 2, "details": {"response_time_ms": 20}}
    rows = [
        base,
        candidate,
        {**candidate, "sample": 2, "passed": False, "cost": 2},
        {**candidate, "thermal": "warm"},
        {**candidate, "temperature": 1},
        {**candidate, "case_id": "T1-01"},
        {**candidate, "served_model": "other"},
    ]
    groups = summarize(rows, "a")
    assert len(groups) == 6
    assert groups[1]["n"] == 2 and groups[1]["failures"] == 1
    assert groups[1]["cost_per_success"] == 3
    assert groups[1]["delta_rounds"] == dict(p50=-1, p95=None, n=1)
    assert groups[1]["delta_ms"] == dict(p50=-20, p95=None, n=1)
    assert all(r["delta_ms"]["n"] == 0 for r in groups[2:])
    assert summarize([candidate, {**candidate, "cost": None}], "a")[0]["cost_per_success"] is None
    assert (
        summarize([{**candidate, "sample": i} for i in range(20)], "a")[0]["response_ms"]["p95"]
        == 20
    )


def test_incremental_reports_do_not_collide(tmp_path):
    now = datetime.now(timezone.utc)
    first, second = (BenchmarkResult("id", "m", "a", "b", now, "j") for _ in range(2))
    assert save_result(first, tmp_path) == save_result(first, tmp_path)
    assert save_result(first, tmp_path) != save_result(second, tmp_path)
    assert len(list(tmp_path.rglob("*.json"))) == 2


def test_usage_split_over_frames_preserves_known_totals():
    attempt = {}
    capture_response(attempt, b'{"usage":{"prompt_tokens":42,"prompt_cache_hit_tokens":0}}')
    capture_response(attempt, b'{"usage":{"prompt_tokens":null,"completion_tokens":3}}')
    capture_response(attempt, b'{"usage":{"prompt_tokens_details":false,"completion_tokens":null}}')
    assert attempt == {"input_tokens": 42, "output_tokens": 3, "cached_tokens": 0}


def test_transport_gate_rejects_attempt_fourteen_before_dispatch(monkeypatch):
    import asyncio
    from threading import Lock
    from types import SimpleNamespace

    from beanbench.trial_metrics import install_http_meter
    from openai import DefaultAsyncHttpxClient

    calls = []

    async def sent(self, request):
        calls.append(1)
        return SimpleNamespace(status_code=429, is_success=False)

    cls = DefaultAsyncHttpxClient.__base__
    monkeypatch.setattr(cls, "send", sent)
    work = SimpleNamespace(lock=Lock())
    install_http_meter(SimpleNamespace(get=lambda: work))
    req = SimpleNamespace(url=SimpleNamespace(path="/v1/chat/completions"), content=b"{}")

    async def execute():
        for _ in range(13):
            await cls.send(None, req)
        with pytest.raises(RuntimeError, match="attempt limit"):
            await cls.send(None, req)

    asyncio.run(execute())
    assert len(calls) == len(work.attempts) == 13 and work.provider_limit and work.invalid
