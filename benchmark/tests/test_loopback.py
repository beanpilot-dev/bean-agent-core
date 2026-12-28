"""CI smoke against real HTTP, isolated Git and a local scripted provider."""

import asyncio
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from beanbench.config import BenchmarkConfig
from beanbench.runner import BENCHMARK_DIR, RunConfig, run_benchmark, selected_cases


@pytest.mark.skipif(not os.getenv("BEANBENCH_TEST_PYTHON"), reason="needs the separate agent venv")
@pytest.mark.parametrize("case_id", ["T1-07", "T1-29", "T3-02"])
def test_parallel_trial_sets(tmp_path, monkeypatch, case_id):
    config = BenchmarkConfig.from_yaml(BENCHMARK_DIR / "requirements.yaml")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-marker")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "ignored"))
    case = selected_cases(config, RunConfig("mock", "dummy", case_id=case_id))[0][0]
    if case_id == "T3-02":
        transaction = case.final_reference_answer.canonical_preview

        def mock_judge(**kwargs):
            assert "content_base64" not in str(kwargs)
            assert "[Attachment manifest]" not in str(kwargs)
            assert transaction.strip() in kwargs["agent_final_response"]
            return {"score": 4, "fatal_errors": []}

        monkeypatch.setattr("beanbench.runner.judge_tier3", mock_judge)
    else:
        transaction = case.reference_answer.canonical_preview

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            policy = json.dumps(
                config.fixtures[case.fixture].policy,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            messages = body["messages"]
            assert sum(policy in str(m["content"]) for m in messages if m["role"] == "system") == 1
            proposal = body["messages"][-1]["role"] != "tool"
            if case_id == "T3-02":
                proposal &= sum(m["role"] == "user" for m in body["messages"]) == 3
            tool = {
                "index": 0,
                "type": "function",
                "id": "testcall",
                "function": {
                    "name": "prepare_change_set",
                    "arguments": json.dumps(
                        {
                            "expected_head_sha": re.search(
                                r"Current ledger head_sha = ([0-9a-f]{40})", messages[0]["content"]
                            ).group(1),
                            "operations": [{"op": "insert", "directive": transaction}],
                        }
                    ),
                },
            }
            delta = {
                "role": "assistant",
                **({"tool_calls": [tool]} if proposal else {"content": "review"}),
            }
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for finish in [None, "tool_calls" if proposal else "stop"]:
                chunk = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion.chunk",
                    "model": "mock",
                    "created": 1,
                    "choices": [
                        {"index": 0, "delta": {} if finish else delta, "finish_reason": finish}
                    ],
                }
                if finish:
                    chunk["usage"] = {
                        "prompt_tokens": 12,
                        "completion_tokens": 2,
                        "total_tokens": 14,
                    }
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

    def launch(index):
        cfg = RunConfig(
            "mock",
            "dummy",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            case_id=case_id,
            results_dir=tmp_path,
            agent_python=Path(os.environ["BEANBENCH_TEST_PYTHON"]),
        )
        result = asyncio.run(run_benchmark(config, cfg))
        assert (
            result.total_score == (4 if case_id == "T3-02" else 1)
            and result.global_invariant_violations == 0
        )
        details = result.case_results[0].details
        turn = details["turns"][-1]
        assert turn["approvals"] == 1 and 2 <= turn["metrics"]["parse_count"] <= 3
        assert turn["metrics"]["prepared_actions"] == turn["metrics"]["host_actions"] == 1
        assert turn["metrics"]["provider_attempts"][0]["served_model"] == "mock"
        for i, item in enumerate(details["turns"]):
            expected = i == 0 and case_id in {"T1-29", "T3-02"}
            assert item["attachments"] == int(expected)
            assert item["metrics"]["provider_attempts"][0]["attachment_manifest"] == expected
        assert details["response_time_ms"] == sum(t["request_ms"] for t in details["turns"])

    with ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(launch, range(2)))
        finally:
            server.shutdown()
            worker.join()
    files = list(tmp_path.rglob("*.json"))
    assert len(files) == 2
    for file in files:
        text = file.read_text()
        assert (
            "synthetic-marker" not in text
            and "transactions_text" not in text
            and "directive" not in text
        )
