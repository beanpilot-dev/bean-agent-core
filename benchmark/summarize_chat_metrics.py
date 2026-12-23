"""Report numeric p50/p95 by service and outcome from trusted local logs on stdin."""

import json
import math
import sys
from collections.abc import Iterable

_FIELDS = {
    "chat.provider": ("first_usable_ms", "duration_ms"),
    "chat.work": (
        "model_rounds",
        "repeated_read_rounds",
        "model_ms",
        "tool_results",
        "tool_result_bytes",
        "parse_count",
        "parse_ms",
        "worker_wait_ms",
    ),
    "chat.delivery": ("first_text_ms", "approval_ready_ms", "duration_ms"),
}
_OUTCOMES = {
    "chat.provider": ("completed", "timeout", "incomplete", "cancelled"),
    "chat.work": ("completed", "incomplete", "failed"),
    "chat.delivery": ("succeeded", "incomplete", "failed"),
}


def summarize(lines: Iterable[str]) -> dict[str, object]:
    samples: dict[str, dict[str, list[int]]] = {}
    for line in lines:
        # Both Python's default logger and container logs can prefix the JSON object.
        start = line.find("{")
        if start < 0:
            continue
        try:
            row = json.loads(line[start:])
        except (ValueError, RecursionError):
            continue
        if not isinstance(row, dict):
            continue
        event, outcome = row.get("event"), row.get("outcome")
        if not isinstance(event, str) or outcome not in _OUTCOMES.get(event, ()):
            continue
        group = samples.setdefault(f"{event}.{outcome}", {})
        for field in _FIELDS[event]:
            value = row.get(field)
            if type(value) is int and value >= 0:
                group.setdefault(field, []).append(value)
    result = {}
    for key, group in samples.items():
        metrics = {}
        for field, values in group.items():
            values.sort()
            size = len(values)
            metrics[field] = {
                "n": size,
                "p50": values[math.ceil(0.50 * size) - 1],
                "p95": values[math.ceil(0.95 * size) - 1],
            }
            if key.startswith("chat.provider."):
                metrics[field].update(mean=sum(values) / size, maximum=values[-1])
        if key.startswith("chat.provider."):
            metrics["timeout_count"] = (
                len(group.get("duration_ms", [])) if key.endswith(".timeout") else 0
            )
        result[key] = metrics
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(sys.stdin), indent=2, sort_keys=True))
