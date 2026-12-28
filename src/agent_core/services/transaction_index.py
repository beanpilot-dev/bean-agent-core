"""Parser-backed transaction identity, lookup, and source extraction.

The index deliberately retains transaction facts and the exact directive bytes,
but never retains a complete source file.  Both search and mutation lookup use
this module so they cannot disagree about where a directive ends.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from functools import cached_property
from pathlib import PurePosixPath

from beancount.core.data import Transaction

from .beancount import Beancount, LedgerServiceError, _ParsedLedger
from .types import LedgerConfig

_REFERENCE_PREFIX = "txn_v1_"
_REFERENCE_RE = re.compile(r"^txn_v1_([A-Za-z0-9_-]+)_([0-9a-f]{16})$")
_RESERVED_METADATA = {"filename", "lineno"}
_NATIVE_ACCOUNT_ROOTS = {"Assets", "Liabilities", "Equity", "Income", "Expenses"}


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _json_value(value: object) -> object:
    """Convert parser values to bounded JSON-safe values."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_value(item) for item in value]
    return str(value)


def _user_metadata(meta: object) -> dict[str, object]:
    if not isinstance(meta, dict):
        return {}
    return {
        str(key): _json_value(value)
        for key, value in meta.items()
        if key not in _RESERVED_METADATA and not str(key).startswith("__")
    }


def _units(units: object) -> dict[str, str] | None:
    number = getattr(units, "number", None)
    currency = getattr(units, "currency", None)
    if number is None or not isinstance(currency, str):
        return None
    return {"number": str(number), "currency": currency}


def _posting_facts(posting: object, include_metadata: bool) -> dict[str, object]:
    facts: dict[str, object] = {"account": str(getattr(posting, "account", ""))}
    units = _units(getattr(posting, "units", None))
    if units is not None:
        facts["units"] = units
    flag = getattr(posting, "flag", None)
    if flag is not None:
        facts["flag"] = str(flag)
    for field_name in ("cost", "price"):
        value = getattr(posting, field_name, None)
        if value is not None:
            facts[field_name] = str(value)
    if include_metadata:
        metadata = _user_metadata(getattr(posting, "meta", None))
        if metadata:
            facts["metadata"] = metadata
    return facts


def _posting_cost_basis(posting: object) -> dict[str, str] | None:
    """Describe a booked cost without changing canonical transaction facts."""
    cost = getattr(posting, "cost", None)
    result = _units(cost)
    if result is None:
        return None
    lot_date = getattr(cost, "date", None)
    if isinstance(lot_date, date):
        result["date"] = lot_date.isoformat()
    label = getattr(cost, "label", None)
    if label is not None:
        result["label"] = str(label)
    return result


def _directive_facts(entry: object, include_metadata: bool = True) -> dict[str, object]:
    return {
        "date": getattr(entry, "date").isoformat(),
        "flag": str(getattr(entry, "flag", "")),
        "payee": getattr(entry, "payee", None),
        "narration": getattr(entry, "narration", None),
        "tags": sorted(str(tag) for tag in (getattr(entry, "tags", None) or ())),
        "links": sorted(str(link) for link in (getattr(entry, "links", None) or ())),
        "metadata": _user_metadata(getattr(entry, "meta", None)) if include_metadata else {},
        "postings": [
            _posting_facts(posting, include_metadata)
            for posting in (getattr(entry, "postings", None) or ())
        ],
    }


def _normalize_source_path(workspace: str, filename: object) -> str | None:
    if not isinstance(filename, str):
        return None
    workspace_abs = os.path.realpath(workspace)
    filename_abs = os.path.realpath(
        filename if os.path.isabs(filename) else os.path.join(workspace, filename)
    )
    relative = os.path.relpath(filename_abs, workspace_abs)
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return None
    return PurePosixPath(relative).as_posix()


def _source_bytes(workspace: str, relative_path: str) -> bytes:
    path = os.path.join(workspace, *PurePosixPath(relative_path).parts)
    with open(path, "rb") as source:
        return source.read()


def _extract_directive(lines: list[bytes], start_line: int) -> tuple[bytes, int, int]:
    """Extract one directive from its parser line without normalizing bytes.

    A directive starts at its parser-provided header line and continues through
    contiguous indented lines.  Blank lines and unindented comments belong to
    surrounding source, not to the directive.  This covers metadata, comments
    inside a transaction, and multi-line postings while keeping adjacent
    directives separate.
    """
    start = start_line - 1
    if start < 0 or start >= len(lines):
        raise LedgerServiceError("Transaction source location is unavailable")
    end = start
    for index in range(start + 1, len(lines)):
        body = lines[index].rstrip(b"\r\n")
        if not body.strip():
            break
        if body.startswith((b" ", b"\t")):
            end = index
            continue
        break
    return b"".join(lines[start : end + 1]), start_line, end + 1


def _reference_payload(
    relative_path: str, start_line: int, occurrence: int, directive_identity: str
) -> dict[str, object]:
    return {
        "version": 1,
        "path": relative_path,
        "start_line": start_line,
        "occurrence": occurrence,
        "directive_identity": directive_identity,
    }


def mint_transaction_ref(payload: dict[str, object]) -> str:
    canonical = _canonical_json(payload).encode("utf-8")
    encoded = base64.urlsafe_b64encode(canonical).decode("ascii").rstrip("=")
    checksum = hashlib.sha256(canonical).hexdigest()[:16]
    return f"{_REFERENCE_PREFIX}{encoded}_{checksum}"


def parse_transaction_ref(transaction_ref: str) -> dict[str, object] | None:
    """Validate and decode the documented opaque reference grammar."""
    if not isinstance(transaction_ref, str):
        return None
    match = _REFERENCE_RE.fullmatch(transaction_ref)
    if match is None:
        return None
    encoded, checksum = match.groups()
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError, binascii.Error):
        return None
    if not isinstance(payload, dict):
        return None
    if hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16] != checksum:
        return None
    if (
        payload.get("version") != 1
        or not isinstance(payload.get("path"), str)
        or not isinstance(payload.get("start_line"), int)
        or not isinstance(payload.get("occurrence"), int)
        or not isinstance(payload.get("directive_identity"), str)
        or payload["start_line"] < 1
        or payload["occurrence"] < 1
        or PurePosixPath(payload["path"]).is_absolute()
        or ".." in PurePosixPath(payload["path"]).parts
    ):
        return None
    return payload


@dataclass(frozen=True)
class IndexedTransaction:
    """Facts retained for one parsed transaction, never its containing file."""

    relative_path: str
    start_line: int
    end_line: int
    occurrence: int
    directive: str
    entry: Transaction
    posting_cost_basis: tuple[dict[str, str] | None, ...] = ()

    @property
    def facts(self) -> dict[str, object]:
        # Construct disposable dictionaries only for the requested page.
        return _directive_facts(self.entry)

    @cached_property
    def directive_identity(self) -> str:
        return hashlib.sha256(_canonical_json(self.facts).encode("utf-8")).hexdigest()

    @cached_property
    def transaction_ref(self) -> str:
        return mint_transaction_ref(
            _reference_payload(
                self.relative_path, self.start_line, self.occurrence, self.directive_identity
            )
        )

    @property
    def revision_fingerprint(self) -> str:
        return "sha256:" + hashlib.sha256(self.directive.encode("utf-8")).hexdigest()

    def summary(self) -> dict[str, object]:
        facts = self.facts
        return {
            "transaction_ref": self.transaction_ref,
            "date": facts["date"],
            "payee": facts["payee"],
            "narration": facts["narration"],
            "postings": [
                {
                    "account": posting["account"],
                    "amount": " ".join(
                        (posting.get("units") or {}).get(key, "") for key in ("number", "currency")
                    ).strip(),
                }
                for posting in facts["postings"]
            ],
        }

    def detail(self) -> dict[str, object]:
        facts = self.facts
        costs = self.posting_cost_basis
        postings = []
        for index, posting in enumerate(facts["postings"]):
            detail = dict(posting)
            if index < len(costs) and costs[index] is not None:
                detail["cost_basis"] = dict(costs[index])
            postings.append(detail)
        return {
            "transaction_ref": self.transaction_ref,
            "directive": self.directive,
            "source_path": self.relative_path,
            "source_start_line": self.start_line,
            "source_end_line": self.end_line,
            "payee": facts["payee"],
            "narration": facts["narration"],
            "tags": facts["tags"],
            "links": facts["links"],
            "metadata": facts["metadata"],
            "postings": postings,
            "revision_fingerprint": self.revision_fingerprint,
        }


class TransactionIndex:
    """Build and resolve the current parser-backed transaction index."""

    def __init__(self, transactions: list[IndexedTransaction]) -> None:
        self.transactions = tuple(transactions)
        self._files: dict[str, list[IndexedTransaction]] = {}
        self._irregular: set[str] = set()
        for txn in transactions:
            source = self._files.setdefault(txn.relative_path, [])
            source.append(txn)
            if txn.occurrence != len(source):
                self._irregular.add(txn.relative_path)

    @classmethod
    def build(cls, workspace: str, ledger_config: LedgerConfig | None = None) -> "TransactionIndex":
        parsed = Beancount.parsed_ledger(workspace, ledger_config)
        if parsed.errors:
            raise LedgerServiceError("Ledger could not be parsed")
        return parsed.index(cls, lambda: cls._build(workspace, parsed))

    @classmethod
    def _build(cls, workspace: str, parsed: _ParsedLedger) -> "TransactionIndex":
        paths: dict[str, str | None] = {}
        files: dict[str, list[bytes]] = {}
        occurrences: dict[str, int] = {}
        transactions = []
        for entry in parsed.entries:
            if not isinstance(entry, Transaction):
                continue
            name, line = entry.meta.get("filename"), entry.meta.get("lineno")
            if not isinstance(name, str) or not isinstance(line, int):
                continue
            if name not in paths:
                source = parsed.source_path(workspace, name)
                paths[name] = _normalize_source_path(workspace, str(source))
            relative = paths[name]
            if relative is None:
                continue
            if relative not in files:
                files[relative] = _source_bytes(workspace, relative).splitlines(keepends=True)
            block, start, end = _extract_directive(files[relative], line)
            occurrences[relative] = occurrences.get(relative, 0) + 1
            transactions.append(
                IndexedTransaction(
                    relative,
                    start,
                    end,
                    occurrences[relative],
                    block.decode("utf-8"),
                    entry,
                    tuple(_posting_cost_basis(p) for p in entry.postings),
                )
            )
        return cls(transactions)

    def resolve(self, transaction_ref: str) -> tuple[str, IndexedTransaction | None]:
        payload = parse_transaction_ref(transaction_ref)
        if payload is None:
            return "MALFORMED_TRANSACTION_REF", None
        path = str(payload["path"])
        source = self._files.get(path, [])
        occurrence = payload["occurrence"]
        if type(occurrence) is not int:
            return "MALFORMED_TRANSACTION_REF", None
        # An occurrence is one-based and unique within its source. Verify the
        # exact minted reference. A positional hit alone never authorizes an edit.
        if path in self._irregular:
            # Manually assembled or filtered indexes need not be consecutive.
            same = [t for t in source if t.occurrence == occurrence]
            matches = [t for t in same if t.transaction_ref == transaction_ref]
            if len(matches) > 1:
                return "AMBIGUOUS_TRANSACTION_REF", None
            if matches:
                return "OK", matches[0]
            if same:
                return "STALE_TRANSACTION_REF", None
        elif 1 <= occurrence <= len(source):
            item = source[occurrence - 1]
            if item.transaction_ref == transaction_ref:
                return "OK", item
            return "STALE_TRANSACTION_REF", None

        if any(t.start_line == payload["start_line"] for t in source) or any(
            t.directive_identity == payload["directive_identity"] for t in source
        ):
            return "STALE_TRANSACTION_REF", None
        return "TRANSACTION_NOT_FOUND", None

    def search(
        self,
        account: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        narration_contains: str | None = None,
    ) -> list[IndexedTransaction]:
        account_pattern = re.compile(account) if account else None
        result: list[IndexedTransaction] = []
        for transaction in self.transactions:
            transaction_date = transaction.entry.date
            if date_from and transaction_date < date_from:
                continue
            if date_to and transaction_date > date_to:
                continue
            narration = transaction.entry.narration or ""
            if narration_contains and narration_contains not in narration:
                continue
            if account_pattern and not any(
                account_pattern.search(p.account) for p in transaction.entry.postings
            ):
                continue
            result.append(transaction)
        return sorted(
            result,
            key=lambda item: (
                -item.entry.date.toordinal(),
                item.relative_path,
                item.start_line,
            ),
        )
