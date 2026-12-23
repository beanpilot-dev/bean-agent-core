"""Project a service result once, without copying unrelated fields into chat."""

import json
from typing import Any

from agent_core.services.bql import QueryFailure
from agent_core.services.types import QueryResult

MAX_BQL_RESULT_BYTES = 64 * 1024


def _error(result: QueryResult) -> dict[str, Any]:
    # The underlying query engine can include raw ledger lines in its diagnostics.
    return {"status": "ERROR", "error_code": result.error_code or "QUERY_FAILED"}


def balance_result(result: QueryResult) -> dict[str, Any]:
    if result.status != "SUCCESS":
        return _error(result)
    return {
        "status": result.status,
        "account": result.account,
        "as_of": result.as_of,
        "balance": result.balance,
    }


def _bql_limit() -> dict[str, Any]:
    return {
        "status": "ERROR",
        "error_code": "BQL_LIMIT_EXCEEDED",
        "hint": "Narrow the date range or aggregate fewer columns, then retry.",
    }


def bql_result(result: QueryResult) -> dict[str, Any]:
    if result.error is QueryFailure.SNAPSHOT:
        return {
            "status": "ERROR",
            "error_code": "BQL_SNAPSHOT_TOO_LARGE",
            "hint": "This snapshot cannot run BQL. Use a dedicated lookup or report the limit.",
        }
    if result.error is QueryFailure.LIMIT:
        return _bql_limit()
    if result.status != "SUCCESS":
        return _error(result)
    # BQL provides no page total. QueryResult.total defaults to zero even for
    # nonempty data, so only return the actual row count here.
    visible = {"status": result.status, "count": result.count, "rows": result.rows}
    encoded = json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode()) > MAX_BQL_RESULT_BYTES:
        return _bql_limit()
    return visible


def transaction_page(result: QueryResult) -> dict[str, Any]:
    if result.status != "SUCCESS":
        return _error(result)
    return {
        "status": result.status,
        "count": result.count,
        "rows": result.rows,
        "total": result.total,
        "truncated": result.truncated,
        "omitted": result.omitted,
        "filters_applied": result.filters_applied,
    }


def transaction_detail(result: QueryResult) -> dict[str, Any]:
    if result.status != "SUCCESS":
        return _error(result)
    # The nested detail contains lot costs missing from the legacy flat postings.
    # Keep this single authoritative copy, with edit references at the top level.
    if not result.transaction or not result.transaction.get("revision_fingerprint"):
        raise ValueError("Missing authoritative transaction detail")
    return {**result.transaction, "status": result.status}
