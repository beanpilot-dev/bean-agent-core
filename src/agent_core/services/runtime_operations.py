"""Translate structured runtime changes into arguments for the shared mutation handlers.

This layer has no workspace and performs no ledger reads, validation replay or writes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from .beancount import is_valid_account_name
from .runtime_protocol import (
    RuntimeProtocolError,
    argument_keys,
    invalid_argument,
    iso_date,
    single_line,
)

STRUCTURED_OPERATION_KEYS = {
    "create_transaction",
    "update_transaction",
    "delete_transaction",
    "open_account",
    "close_account",
    "set_price",
    "set_balance_checkpoint",
}


def _render_units(value: object, path: str = "units") -> str:
    if not isinstance(value, dict) or set(value) != {"number", "currency"}:
        raise invalid_argument("units must contain number and currency", path)
    number = value.get("number")
    currency = value.get("currency")
    if not isinstance(number, str) or not re.fullmatch(r"[-+]?\d+(?:\.\d+)?", number):
        raise invalid_argument("units.number must be a decimal string", f"{path}.number")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z][A-Z0-9\-]{0,14}", currency):
        raise invalid_argument("units.currency is invalid", f"{path}.currency")
    try:
        Decimal(number)
    except InvalidOperation as exc:
        raise invalid_argument("units.number is invalid", f"{path}.number") from exc
    return f"{number} {currency}"


def _render_cost(value: object, path: str) -> str:
    if not isinstance(value, dict):
        raise invalid_argument("cost must be an object", path)
    argument_keys(value, {"number", "currency", "date"}, path=path)
    number = value.get("number")
    if not isinstance(number, str) or not re.fullmatch(r"\+?[0-9]+(?:\.[0-9]+)?", number):
        raise invalid_argument(
            "cost.number must be a non-negative decimal string", f"{path}.number"
        )
    currency = value.get("currency")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z][A-Z0-9\-]{0,14}", currency):
        raise invalid_argument("cost.currency is invalid", f"{path}.currency")
    rendered = f"{number} {currency}"
    if "date" in value:
        try:
            lot_date = iso_date(value["date"], f"{path}.date")
        except RuntimeProtocolError as exc:
            raise invalid_argument("cost.date must be an ISO date", f"{path}.date") from exc
        rendered += f", {lot_date}"
    return "{" + rendered + "}"


def _render_transaction(value: object, path: str = "transaction") -> str:
    if not isinstance(value, dict):
        raise invalid_argument("transaction must be an object", path)
    allowed = {"date", "flag", "payee", "narration", "postings", "tags", "links", "meta"}
    argument_keys(value, allowed, path=path)
    try:
        transaction_date = iso_date(value.get("date"), f"{path}.date")
    except RuntimeProtocolError as exc:
        raise invalid_argument(str(exc), f"{path}.date") from exc
    flag = value.get("flag", "*")
    if not isinstance(flag, str) or not re.fullmatch(r"[*!PQRSTUC]", flag):
        raise invalid_argument("transaction.flag is invalid", f"{path}.flag")
    labels: list[str] = []
    for field, limit in (("payee", 200), ("narration", 500)):
        if value.get(field) is None:
            continue
        field_path = f"{path}.{field}"
        try:
            label = single_line(value[field], field_path, limit)
        except RuntimeProtocolError as exc:
            raise invalid_argument(str(exc), field_path) from exc
        labels.append(label.replace('"', "'"))
    if not labels:
        raise invalid_argument("transaction needs payee or narration", f"{path}.narration")
    postings = value.get("postings")
    if not isinstance(postings, list) or not 2 <= len(postings) <= 20:
        raise invalid_argument("transaction.postings count is invalid", f"{path}.postings")
    description = " ".join(f'"{label}"' for label in labels)
    lines = [f"{transaction_date} {flag} {description}"]
    for posting_index, posting in enumerate(postings):
        posting_path = f"{path}.postings[{posting_index}]"
        if not isinstance(posting, dict):
            raise invalid_argument("posting must be an object", posting_path)
        argument_keys(posting, {"account", "units", "cost"}, path=posting_path)
        account = posting.get("account")
        if not isinstance(account, str) or not is_valid_account_name(account):
            raise invalid_argument("posting.account is invalid", f"{posting_path}.account")
        if posting.get("units") is None:
            raise invalid_argument("posting.units is required", f"{posting_path}.units")
        units = _render_units(posting["units"], f"{posting_path}.units")
        cost = (
            f" {_render_cost(posting['cost'], f'{posting_path}.cost')}" if "cost" in posting else ""
        )
        lines.append(f"  {account}  {units}{cost}")
    tags = value.get("tags", [])
    links = value.get("links", [])
    if (
        not isinstance(tags, list)
        or not isinstance(links, list)
        or len(tags) > 20
        or len(links) > 20
    ):
        raise invalid_argument("transaction tags and links are bounded arrays", f"{path}.tags")
    for tag in tags:
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9_\-/]{1,80}", tag):
            raise invalid_argument("transaction tag is invalid", f"{path}.tags")
        lines[0] += f" #{tag}"
    for link in links:
        if not isinstance(link, str) or not re.fullmatch(r"[A-Za-z0-9_\-/]{1,80}", link):
            raise invalid_argument("transaction link is invalid", f"{path}.links")
        lines[0] += f" ^{link}"
    if value.get("meta") not in (None, {}):
        raise invalid_argument("transaction metadata is not supported yet", f"{path}.meta")
    return "\n".join(lines)


def _require_operation_text(operation: dict[str, Any], key: str) -> str:
    return single_line(operation.get(key), f"operation.{key}", 1_000)


def _optional_operation_text(operation: dict[str, Any], key: str, max_length: int) -> str | None:
    value = operation.get(key)
    return None if value is None else single_line(value, f"operation.{key}", max_length)


def _currency(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z][A-Z0-9\-]{0,14}", value):
        raise RuntimeProtocolError("INVALID_ARGUMENTS", "operation.currency is invalid")
    return value


@dataclass(frozen=True)
class OperationArguments:
    handler_key: str
    kwargs: dict[str, Any]
    review_reason: str | None = None


def operation_arguments(
    operation: object,
    whitelist: list[str] | None,
    *,
    operation_index: int,
) -> OperationArguments:
    """Translate one wire operation without giving it access to the ledger."""
    if not isinstance(operation, dict) or set(operation) - {
        "kind",
        "transaction",
        "transaction_ref",
        "revision_fingerprint",
        "account_name",
        "currency",
        "open_date",
        "display_name",
        "close_date",
        "price_date",
        "base_commodity",
        "price",
        "quote_commodity",
        "source",
        "effective_at",
        "observed_date",
        "amount",
        "assertion_date",
        "adjustment_account",
        "cutoff",
        "reason",
        "account",
    }:
        raise invalid_argument("operation has unsupported fields", f"operations[{operation_index}]")
    kind = operation.get("kind")
    if kind not in STRUCTURED_OPERATION_KEYS:
        raise RuntimeProtocolError(
            "UNSUPPORTED_CHANGE",
            "operation kind is not supported",
            details={
                "path": f"operations[{operation_index}].kind",
                "operation_index": operation_index,
                "supported_kinds": sorted(STRUCTURED_OPERATION_KEYS),
                "remediation": (
                    "Use one published canonical kind. For a transaction use "
                    "kind=create_transaction with nested transaction, postings, and units. "
                    "Do not retry the unchanged payload or invent another shape."
                ),
            },
        )
    if kind == "create_transaction":
        return OperationArguments(
            "commit_transaction",
            {
                "transaction_text": _render_transaction(
                    operation.get("transaction"),
                    f"operations[{operation_index}].transaction",
                ),
                "commit_message": "",
                "whitelist": whitelist,
            },
        )
    if kind == "update_transaction":
        return OperationArguments(
            "update_transaction",
            {
                "transaction_ref": _require_operation_text(operation, "transaction_ref"),
                "revision_fingerprint": _require_operation_text(operation, "revision_fingerprint"),
                "new_transaction_text": _render_transaction(
                    operation.get("transaction"),
                    f"operations[{operation_index}].transaction",
                ),
                "commit_message": "",
                "whitelist": whitelist,
            },
        )
    if kind == "delete_transaction":
        reason = _require_operation_text(operation, "reason")
        return OperationArguments(
            "delete_transaction",
            {
                "transaction_ref": _require_operation_text(operation, "transaction_ref"),
                "revision_fingerprint": _require_operation_text(operation, "revision_fingerprint"),
                "commit_message": "",
            },
            review_reason=reason,
        )
    if kind == "open_account":
        return OperationArguments(
            "open_account",
            {
                "account_name": _require_operation_text(operation, "account_name"),
                "currency": _currency(operation.get("currency")),
                "open_date": iso_date(operation.get("open_date"), "open_date"),
                "display_name": _optional_operation_text(operation, "display_name", 200),
            },
        )
    if kind == "close_account":
        return OperationArguments(
            "close_account",
            {
                "account_name": _require_operation_text(operation, "account_name"),
                "close_date": iso_date(operation.get("close_date"), "close_date"),
                "commit_message": "",
            },
        )
    if kind == "set_price":
        fields = (
            "price_date",
            "base_commodity",
            "price",
            "quote_commodity",
            "source",
            "effective_at",
        )
        return OperationArguments("price", _text_arguments(operation, fields))
    if operation.get("assertion_date") is not None:
        fields = ("assertion_date", "account", "currency", "adjustment_account")
        return OperationArguments("balance_update", _text_arguments(operation, fields))

    fields = ("observed_date", "account", "amount", "currency", "adjustment_account")
    kwargs = _text_arguments(operation, fields)
    kwargs["cutoff"] = operation.get("cutoff", "end_of_day")
    return OperationArguments("balance_reconciliation", kwargs)


def _text_arguments(operation: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    kwargs = {key: _require_operation_text(operation, key) for key in fields}
    kwargs["commit_message"] = ""
    return kwargs
