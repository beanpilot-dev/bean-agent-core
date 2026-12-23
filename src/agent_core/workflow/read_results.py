"""Project a service result once, without copying unrelated fields into chat."""

from typing import Any

from agent_core.services.types import QueryResult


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


def bql_result(result: QueryResult) -> dict[str, Any]:
    if result.status != "SUCCESS":
        return _error(result)
    # BQL provides no page total. QueryResult.total defaults to zero even for
    # nonempty data, so only return the actual row count here.
    return {"status": result.status, "count": result.count, "rows": result.rows}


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
