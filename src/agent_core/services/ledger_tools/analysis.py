"""Deterministic reads and differences computed from booked entries."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from beancount.core import data
from beancount.core.amount import Amount
from beancount.core.inventory import Inventory
from beancount.ops.balance import get_balance_tolerance

from ..beancount import _ParsedLedger
from ..bql import QueryFailure, query_rows
from ..runtime_protocol import RuntimeProtocolError
from .catalog import Inventory as InventoryRead
from .source import account_in_scope

MAX_IMPACTS = 100


def _relative(root: Path, name: str) -> str:
    path = Path(name)
    if path.is_absolute() and path.is_relative_to(root) and ".." not in path.parts:
        return str(path.relative_to(root))
    return "<generated>"


def _query_entry(root: Path, entry: data.Directive) -> data.Directive:
    """Remove host paths before BQL can project, slice or transform them."""

    def clean(meta):
        if not meta:
            return meta
        return {**meta, "filename": _relative(root, str(meta.get("filename", "")))}

    entry = entry._replace(meta=clean(entry.meta))
    if isinstance(entry, data.Transaction):
        return entry._replace(postings=[p._replace(meta=clean(p.meta)) for p in entry.postings])
    if isinstance(entry, data.Document):
        return entry._replace(filename=_relative(root, entry.filename))
    return entry


def query(parsed: _ParsedLedger, workspace: str, bql: str) -> dict[str, Any]:
    if parsed.errors and not parsed.balance_errors_only:
        raise RuntimeProtocolError("LEDGER_INVALID", "Candidate is unavailable for BQL")
    root = Path(workspace).resolve()
    entries = [_query_entry(root, entry) for entry in parsed.entries]
    options = {
        **parsed.options,
        "filename": "<ledger>",
        "include": [],
        "documents": [],
        "pythonpath": [],
    }
    rows, error = query_rows(entries, options, bql)
    if error:
        if error == "Invalid BQL column names":
            raise RuntimeProtocolError(
                "BQL_COLUMNS", "Use distinct column aliases without __proto__"
            )
        if isinstance(error, QueryFailure):
            raise RuntimeProtocolError("BQL_LIMIT_EXCEEDED", "Query exceeds a resource limit")
        raise RuntimeProtocolError(
            "BQL_FAILED", "Use a single read-only SELECT, JOURNAL or BALANCES statement"
        )
    return {"count": len(rows), "rows": rows}


def _cost(cost: Any) -> dict[str, str] | None:
    if cost is None:
        return None
    return {
        "number": str(cost.number),
        "currency": cost.currency,
        **({"date": cost.date.isoformat()} if cost.date else {}),
        **({"label": cost.label} if cost.label else {}),
    }


def _quantity(units: Amount | None) -> tuple[Decimal, str]:
    if (
        units is None
        or not isinstance(units.number, Decimal)
        or not units.number.is_finite()
        or not units.currency
    ):
        raise RuntimeProtocolError("LEDGER_INVALID", "Unresolved posting amount")
    return units.number, units.currency


def inventory(parsed: _ParsedLedger, args: InventoryRead) -> dict[str, Any]:
    """Quantities by commodity, with cost lots retained separately."""
    if not any(
        a.account_name == args.account
        or (args.descendants and a.account_name.startswith(args.account + ":"))
        for a in parsed.account_index
    ):
        raise RuntimeProtocolError("UNKNOWN_ACCOUNT", "Resolve an exact account first")
    positions: dict[str, Inventory] = defaultdict(Inventory)
    units: dict[str, Decimal] = defaultdict(Decimal)
    for txn in parsed.entries:
        if not isinstance(txn, data.Transaction):
            continue
        if args.before and txn.date.isoformat() >= args.before:
            continue
        for p in txn.postings:
            if p.account != args.account and not (
                args.descendants and p.account.startswith(args.account + ":")
            ):
                continue
            number, currency = _quantity(p.units)
            if args.currency and currency != args.currency:
                continue
            positions[p.account].add_position(p)
            units[currency] += number
    if args.currency:
        units.setdefault(args.currency, Decimal(0))
    return {
        "account": args.account,
        "before": args.before,
        "descendants": args.descendants,
        "units": {currency: str(number) for currency, number in sorted(units.items())},
        "positions": [
            {
                "account": account,
                "number": str(p.units.number),
                "currency": p.units.currency,
                "cost": _cost(p.cost),
            }
            for account, lots in sorted(positions.items())
            for p in lots
        ],
    }


def outside_postings(parsed: _ParsedLedger, scope: list[str]) -> Counter[tuple[Any, ...]]:
    """Keep the other legs of each out-of-scope posting, including generated ones.

    Two Pads on the same day can swap amounts at one shared offset account.
    Comparing individual postings or net changes would miss the rebooking.
    Ignore locations because unrelated edits can shift source lines.
    """
    return Counter(
        (
            entry.date,
            entry.flag,
            entry.payee,
            entry.narration,
            entry.tags,
            entry.links,
            tuple((p.account, p.units, p.cost, p.price, p.flag) for p in entry.postings),
        )
        for entry in parsed.entries
        if isinstance(entry, data.Transaction)
        and any(not account_in_scope(p.account, scope) for p in entry.postings)
    )


def _facts(parsed: _ParsedLedger):
    # Beancount sorts Balance before transactions on its date. Accumulate in
    # native order so subtree checks also include Pad and booked interpolations.
    totals: dict[tuple[str, str], Decimal] = defaultdict(Decimal)
    lots: dict[tuple[str, str, Any], Decimal] = defaultdict(Decimal)
    pad: dict[tuple[str, str, str], Decimal] = defaultdict(Decimal)
    checks = {}
    seen: Counter[tuple[str, str, str]] = Counter()
    pads = {
        (e.meta["filename"], e.meta["lineno"]) for e in parsed.entries if isinstance(e, data.Pad)
    }
    for entry in parsed.entries:
        if isinstance(entry, data.Transaction):
            for posting in entry.postings:
                number, currency = _quantity(posting.units)
                account = posting.account
                lots[account, currency, posting.cost] += number
                if entry.flag == "P" and (entry.meta["filename"], entry.meta["lineno"]) in pads:
                    pad[entry.date.isoformat(), account, currency] += number
                while account:
                    totals[account, currency] += number
                    account = account.rpartition(":")[0]
        elif isinstance(entry, data.Balance):
            expected, currency = _quantity(entry.amount)
            key = (entry.date.isoformat(), entry.account, currency)
            actual = totals[entry.account, currency]
            checks[*key, seen[key]] = {
                "target": str(expected),
                "actual": str(actual),
                "difference": str(actual - expected),
                "tolerance": str(get_balance_tolerance(entry, parsed.options)),
                "passed": entry.diff_amount is None,
            }
            seen[key] += 1
    return lots, checks, pad


def _page(rows: list[dict[str, Any]], budget: int) -> dict[str, Any]:
    # The three pages share 48 KiB. Reserve space for diagnostics and an
    # optional candidate query. Never split a check, label or decimal value.
    page: list[dict[str, Any]] = []
    for row in rows[:MAX_IMPACTS]:
        budget -= len(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode()) + 1
        if budget < 0 and page:
            break
        page.append(row)
    return {"rows": page, "total": len(rows), "truncated": len(rows) > len(page)}


def impact(base: _ParsedLedger, candidate: _ParsedLedger) -> dict[str, Any] | None:
    if candidate.errors and not candidate.balance_errors_only:
        # A partial booking must not be presented as computed accounting facts.
        return None
    old, checks, old_pad = _facts(base)
    new, current, new_pad = _facts(candidate)
    lots = []
    for key in sorted(old.keys() | new.keys(), key=str):
        if old[key] == new[key]:
            continue
        account, currency, cost = key
        lots.append(
            {
                "account": account,
                "currency": currency,
                "cost": _cost(cost),
                "before": str(old[key]),
                "after": str(new[key]),
                "delta": str(new[key] - old[key]),
            }
        )
    assertions = []
    for identity in sorted(checks.keys() | current.keys()):
        previous, after = checks.get(identity), current.get(identity)
        if previous != after or (after and not after["passed"]):
            day, account, currency, occurrence = identity
            assertions.append(
                {
                    "date": day,
                    "account": account,
                    "currency": currency,
                    "occurrence": occurrence,
                    "before": previous,
                    "after": after,
                }
            )
    # Show conflicts first even when many independent assertions have changed.
    assertions.sort(key=lambda row: (row["after"] or {}).get("passed", True))
    padding = [
        {
            "date": day,
            "account": name,
            "currency": symbol,
            "before": str(old_pad[key]),
            "after": str(new_pad[key]),
            "delta": str(new_pad[key] - old_pad[key]),
        }
        for key in sorted(new_pad.keys() | old_pad.keys())
        if old_pad[key] != new_pad[key]
        for day, name, symbol in [key]
    ]
    return {
        "positions": _page(lots, 16 * 1024),
        "assertions": _page(assertions, 24 * 1024),
        "padding": _page(padding, 8 * 1024),
    }
