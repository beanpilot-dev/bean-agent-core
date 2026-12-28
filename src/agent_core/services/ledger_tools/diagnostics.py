"""Locate native validation failures without exposing raw diagnostics or paths."""

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..ledger_paths import sidecar_target_file
from ..types import LedgerConfig

_LIMIT = 20
_PREFIXES = {
    "Invalid reference to unknown account": "unknown_account",
    "Unopened account": "unknown_account",
    "Invalid reference to inactive account": "inactive_account",
    "Invalid currency": "invalid_currency",
    "Duplicate open directive": "duplicate_open",
    "Duplicate close directive": "duplicate_close",
    "Duplicate balance assertion": "duplicate_balance",
    "Transaction does not balance": "transaction_not_balanced",
    "Balance failed": "balance_assertion_failed",
    "Unused Pad entry": "unused_pad",
}


def _code(error: object) -> str:
    """Native messages may contain financial data. Only fixed labels leave this module."""
    message = getattr(error, "message", "")
    if isinstance(message, str):
        for prefix, code in _PREFIXES.items():
            if message.startswith(prefix):
                return code
    kind = type(error).__name__
    if kind in {"ParserError", "LexerError", "ParserSyntaxError"}:
        return "syntax_error"
    if kind in {"BookingError", "ReductionError", "AmbiguousMatchError", "SelfReduxError"}:
        return "booking_error"
    if kind in {"CategorizationError", "InterpolationError"}:
        return "interpolation_error"
    if kind == "PadError":
        return "padding_error"
    return "beancount_validation_error"


def _locations(
    draft: str, config: LedgerConfig, files: Mapping[str, str | None], items: list[dict[str, Any]]
) -> dict[tuple[str, int], int]:
    """Only attribute a line if the exact proposed text appears at its replay position.

    Existing entries can also fail after an edit. In that case the returned code
    has no operation index. Never guess based on a similar-looking directive.
    """
    lookup: dict[tuple[str, int], int] = {}
    lines = {k: (v or "").split("\n") for k, v in files.items()}

    def mark(path: str, first: int, text: str, index: int) -> None:
        block = text.split("\n")
        end = first - 1 + len(block)
        if first < 1 or [s.removesuffix("\r") for s in lines[path][first - 1 : end]] != block:
            return
        for line in range(first, end + 1):
            lookup[str(Path(draft, path)), line] = index

    # Splices were applied from the end. Count preceding changes in source order.
    shifts: dict[str, int] = defaultdict(int)
    existing = [(i, item) for i, item in enumerate(items) if item["type"] != "insert"]
    for i, item in sorted(existing, key=lambda pair: pair[1]["source_start_line"]):
        path = item["source_path"]
        old = item["old_directive"]
        text = item.get("new_directive", "")
        if text:
            mark(path, item["source_start_line"] + shifts[path], text, i)
        shifts[path] += len(text.splitlines()) - len(old.splitlines())

    # Each append emits one leading and one trailing newline.
    path = sidecar_target_file(config)
    if path in lines:
        end = len(lines[path]) - 1
        for i in reversed(range(len(items))):
            if items[i]["type"] == "insert":
                text = items[i]["diff"].strip()
                first = end - text.count("\n")
                mark(path, first, text, i)
                end = first - 2
    return lookup


def failures(
    errors: tuple[object, ...],
    draft: str,
    config: LedgerConfig,
    files: Mapping[str, str | None],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    locations = _locations(draft, config, files, items)
    issues = []
    for error in errors[:_LIMIT]:
        source = getattr(error, "source", None)
        index = None
        if isinstance(source, dict):
            file, line = source.get("filename"), source.get("lineno")
            if isinstance(file, str) and type(line) is int:
                index = locations.get((file, line))
        issue: dict[str, Any] = {"code": _code(error)}
        if index is not None:
            issue["operation_index"] = index
        issues.append(issue)
    if not issues:
        issues.append({"code": "beancount_validation_error"})
    return {
        "error_count": max(1, len(errors)),
        "error_type": issues[0]["code"],
        "issues": issues,
        "issues_truncated": len(errors) > _LIMIT,
    }
