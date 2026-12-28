"""Bounded, Beancount-native facts derived from a parsed ledger."""

from __future__ import annotations

import calendar
import json
import time
from collections import defaultdict
from datetime import date
from decimal import Decimal
from threading import Lock
from typing import Any, Callable, Iterable, Sequence, TypeVar

from beancount.core.account_types import DEFAULT_ACCOUNT_TYPES, AccountTypes

from .beancount import decimal_context_key
from .ledger_calendar import account_status

MAX_CONTEXT_ACCOUNTS = 120
MAX_BALANCE_ACCOUNTS = 50
MAX_FLOW_MONTHS = 3
MAX_RECENT_TRANSACTIONS = 8
MAX_RECENT_POSTINGS_PER_TRANSACTION = 12
MAX_RECENT_LABELS = 12
MAX_COMMODITIES = 64
MAX_FLOW_COMMODITY_ROWS = 32
MAX_RECENT_LEDGER_TEXT_CHARS = 4_000
MAX_LEDGER_CONTEXT_CHARS = 24_000


def _root(account: object) -> str | None:
    return account.partition(":")[0] if isinstance(account, str) else None


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value))
    except (ArithmeticError, TypeError, ValueError):
        return None


def _number(value: object) -> str:
    decimal = _decimal(value) or Decimal("0")
    if decimal == 0:
        return "0"
    return format(decimal, "f")


def _posting_amount(posting: object) -> tuple[str, Decimal] | None:
    units = getattr(posting, "units", None)
    commodity = getattr(units, "currency", None)
    number = _decimal(getattr(units, "number", None))
    if not isinstance(commodity, str) or number is None:
        return None
    return commodity, number


def _transactions(entries: Iterable[object]) -> list[object]:
    return [entry for entry in entries if entry.__class__.__name__ == "Transaction"]


def _entry_accounts(entries: Iterable[object]) -> set[str]:
    accounts: set[str] = set()
    for entry in entries:
        account = getattr(entry, "account", None)
        if isinstance(account, str):
            accounts.add(account)
        for posting in getattr(entry, "postings", ()) or ():
            posting_account = getattr(posting, "account", None)
            if isinstance(posting_account, str):
                accounts.add(posting_account)
    return accounts


def _group_accounts(
    accounts: set[str], roots: tuple[str, ...]
) -> tuple[dict[str, list[str]], bool, int]:
    grouped = {
        root: sorted(account for account in accounts if _root(account) == root) for root in roots
    }
    total = sum(len(values) for values in grouped.values())
    if total <= MAX_CONTEXT_ACCOUNTS:
        return grouped, False, 0

    selected = {root: [] for root in roots}
    remaining = {root: list(values) for root, values in grouped.items()}
    while sum(len(values) for values in selected.values()) < MAX_CONTEXT_ACCOUNTS:
        progressed = False
        for root in roots:
            if (
                remaining[root]
                and sum(len(values) for values in selected.values()) < MAX_CONTEXT_ACCOUNTS
            ):
                selected[root].append(remaining[root].pop(0))
                progressed = True
        if not progressed:
            break
    return selected, True, total - MAX_CONTEXT_ACCOUNTS


def _active_accounts(entries: Iterable[object], as_of: date, known: set[str]) -> set[str]:
    opened: dict[str, date] = {}
    closed: dict[str, date] = {}
    for entry in entries:
        entry_date = getattr(entry, "date", None)
        account = getattr(entry, "account", None)
        if not isinstance(entry_date, date) or not isinstance(account, str):
            continue
        if entry.__class__.__name__ == "Open":
            opened[account] = entry_date
        elif entry.__class__.__name__ == "Close":
            closed[account] = entry_date
    return {
        name
        for name in known
        if account_status(opened.get(name), closed.get(name), as_of) == "open"
    }


def _month_offset(year: int, month: int, offset: int) -> tuple[int, int]:
    absolute = year * 12 + month - 1 + offset
    return absolute // 12, absolute % 12 + 1


def _month_name(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def _monthly_amounts(
    transactions: Iterable[object], as_of: date, types: AccountTypes
) -> dict[str, dict[str, dict[str, Decimal]]]:
    monthly: dict[str, dict[str, dict[str, Decimal]]] = defaultdict(
        lambda: {"income": defaultdict(Decimal), "expenses": defaultdict(Decimal)}
    )
    start = _month_offset(as_of.year, as_of.month, -MAX_FLOW_MONTHS)
    for transaction in transactions:
        transaction_date = getattr(transaction, "date", None)
        if not isinstance(transaction_date, date) or transaction_date > as_of:
            continue
        if (transaction_date.year, transaction_date.month) < start:
            continue
        month = _month_name(transaction_date.year, transaction_date.month)
        for posting in getattr(transaction, "postings", ()) or ():
            root = _root(getattr(posting, "account", None))
            if root not in (types.income, types.expenses) or types.count(root) != 1:
                continue
            amount = _posting_amount(posting)
            if amount is None:
                continue
            commodity, number = amount
            key = "income" if root == types.income else "expenses"
            # Beancount income postings are credits (negative); expose the
            # conventional positive income magnitude while preserving signs for
            # expense refunds and corrections.
            monthly[month][key][commodity] += -number if root == types.income else number
    return monthly


def _amount_rows(values: dict[str, Decimal]) -> tuple[list[dict[str, str]], bool, int]:
    rows = [
        {"commodity": commodity, "amount": _number(values[commodity])}
        for commodity in sorted(values)
        if values[commodity] != 0
    ]
    return (
        rows[:MAX_FLOW_COMMODITY_ROWS],
        len(rows) > MAX_FLOW_COMMODITY_ROWS,
        max(0, len(rows) - MAX_FLOW_COMMODITY_ROWS),
    )


def _flow_month(name: str, values: dict[str, dict[str, Decimal]]) -> dict[str, Any]:
    income, income_truncated, income_omitted = _amount_rows(values["income"])
    expenses, expenses_truncated, expenses_omitted = _amount_rows(values["expenses"])
    result: dict[str, Any] = {"month": name, "income": income, "expenses": expenses}
    if income_truncated:
        result["income_truncated"] = True
        result["income_omitted"] = income_omitted
    if expenses_truncated:
        result["expenses_truncated"] = True
        result["expenses_omitted"] = expenses_omitted
    return result


def _flow_summary(transactions: list[object], as_of: date, types: AccountTypes) -> dict[str, Any]:
    monthly = _monthly_amounts(transactions, as_of, types)
    complete_months: list[dict[str, Any]] = []
    for offset in range(-MAX_FLOW_MONTHS, 0):
        year, month = _month_offset(as_of.year, as_of.month, offset)
        name = _month_name(year, month)
        values = monthly.get(name, {"income": {}, "expenses": {}})
        complete_months.append(_flow_month(name, values))
    current_name = _month_name(as_of.year, as_of.month)
    current = monthly.get(current_name, {"income": {}, "expenses": {}})
    current_partial = _flow_month(current_name, current)
    current_partial["through"] = as_of.isoformat()
    current_partial = {
        "month": current_partial.pop("month"),
        "through": current_partial.pop("through"),
        **current_partial,
    }
    return {
        "basis": "beancount_income_and_expense_postings",
        "complete_months": complete_months,
        "current_partial_month": current_partial,
    }


def _ledger_metadata(
    entries: Sequence[object],
    transactions: list[object],
    active: set[str],
    types: AccountTypes,
    as_of: date,
    bean_check_passed: bool,
) -> dict[str, Any]:
    transaction_dates = sorted(
        getattr(transaction, "date")
        for transaction in transactions
        if isinstance(getattr(transaction, "date", None), date)
    )
    account_counts = {
        root: sum(1 for account in active if _root(account) == root) for root in types
    }
    commodities: set[str] = set()
    for transaction in transactions:
        for posting in getattr(transaction, "postings", ()) or ():
            amount = _posting_amount(posting)
            if amount is not None:
                commodities.add(amount[0])
    for entry in entries:
        amount = getattr(entry, "amount", None)
        commodity = getattr(amount, "currency", None)
        if isinstance(commodity, str) and entry.__class__.__name__ == "Balance":
            commodities.add(commodity)

    commodity_list = sorted(commodities)
    metadata: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "date_range": {},
        "current_month_is_partial": as_of.day < calendar.monthrange(as_of.year, as_of.month)[1],
        "commodities": commodity_list[:MAX_COMMODITIES],
        "account_counts": account_counts,
        "account_types": types._asdict(),
        "bean_check_passed": bean_check_passed,
    }
    if transaction_dates:
        metadata["date_range"] = {
            "from": transaction_dates[0].isoformat(),
            "to": transaction_dates[-1].isoformat(),
        }
    if len(commodity_list) > MAX_COMMODITIES:
        metadata["commodities_truncated"] = True
        metadata["commodities_omitted"] = len(commodity_list) - MAX_COMMODITIES
    return metadata


def _balance_snapshot(
    transactions: list[object], as_of: date, types: AccountTypes
) -> dict[str, Any]:
    positions: dict[str, dict[str, Decimal]] = defaultdict(lambda: defaultdict(Decimal))
    for transaction in transactions:
        transaction_date = getattr(transaction, "date", None)
        if not isinstance(transaction_date, date) or transaction_date > as_of:
            continue
        for posting in getattr(transaction, "postings", ()) or ():
            account = getattr(posting, "account", None)
            root = _root(account)
            if (
                not isinstance(account, str)
                or root not in (types.assets, types.liabilities, types.equity)
                or types.count(root) != 1
            ):
                continue
            amount = _posting_amount(posting)
            if amount is None:
                continue
            commodity, number = amount
            positions[account][commodity] += number

    nonzero_accounts = [
        account for account in positions if any(value != 0 for value in positions[account].values())
    ]
    ordered = sorted(
        nonzero_accounts,
        key=lambda account: (types.index(account.partition(":")[0]), account),
    )
    selected = ordered[:MAX_BALANCE_ACCOUNTS]
    omitted_accounts = max(0, len(ordered) - len(selected))
    result: dict[str, Any] = {
        "scope": "nonzero_assets_liabilities_equity",
        "complete": omitted_accounts == 0,
        "accounts": [
            {
                "account": account,
                "positions": [
                    {"number": _number(number), "commodity": commodity}
                    for commodity, number in sorted(positions[account].items())
                    if number != 0
                ],
            }
            for account in selected
        ],
    }
    if omitted_accounts:
        result["omitted_accounts"] = omitted_accounts
    return result


def _recent_transaction(transaction: object) -> dict[str, Any]:
    result: dict[str, Any] = {"date": getattr(transaction, "date").isoformat()}
    for key in ("flag", "payee", "narration"):
        value = getattr(transaction, key, None)
        if value is not None:
            result[key] = value
    tags = sorted(getattr(transaction, "tags", ()) or ())
    links = sorted(getattr(transaction, "links", ()) or ())
    if tags:
        result["tags"] = tags[:MAX_RECENT_LABELS]
        if len(tags) > MAX_RECENT_LABELS:
            result["tags_truncated"] = True
    if links:
        result["links"] = links[:MAX_RECENT_LABELS]
        if len(links) > MAX_RECENT_LABELS:
            result["links_truncated"] = True
    postings: list[dict[str, Any]] = []
    all_postings = list(getattr(transaction, "postings", ()) or ())
    for posting in all_postings[:MAX_RECENT_POSTINGS_PER_TRANSACTION]:
        account = getattr(posting, "account", None)
        amount = _posting_amount(posting)
        if not isinstance(account, str):
            continue
        item: dict[str, Any] = {"account": account}
        if amount is not None:
            commodity, number = amount
            item.update({"number": _number(number), "commodity": commodity})
        postings.append(item)
    result["postings"] = postings
    omitted_postings = max(0, len(all_postings) - MAX_RECENT_POSTINGS_PER_TRANSACTION)
    if omitted_postings:
        result["postings_truncated"] = True
        result["postings_omitted"] = omitted_postings
    return result


def _recent_activity(transactions: list[object], as_of: date) -> dict[str, Any]:
    eligible = [
        transaction
        for transaction in transactions
        if isinstance(getattr(transaction, "date", None), date)
        and getattr(transaction, "date") <= as_of
    ]
    eligible.sort(key=lambda transaction: getattr(transaction, "date"))
    selected = eligible[-MAX_RECENT_TRANSACTIONS:]
    result: dict[str, Any] = {
        "transactions": [_recent_transaction(transaction) for transaction in selected],
    }
    omitted_transactions = max(0, len(eligible) - len(selected))
    if omitted_transactions:
        result["truncated"] = True
        result["omitted_transactions"] = omitted_transactions
    return result


def _recent_ledger_text(
    raw_text: str, max_chars: int = MAX_RECENT_LEDGER_TEXT_CHARS
) -> dict[str, Any]:
    truncated = len(raw_text) > max_chars
    result: dict[str, Any] = {"text": raw_text[-max_chars:] if truncated else raw_text}
    if truncated:
        result["truncated"] = True
    return result


def _context_size(context: dict[str, Any]) -> int:
    return len(json.dumps(context, ensure_ascii=False, separators=(",", ":")))


def _enforce_context_budget(context: dict[str, Any]) -> dict[str, Any]:
    if _context_size(context) <= MAX_LEDGER_CONTEXT_CHARS:
        context["context_truncated"] = False
        if _context_size(context) <= MAX_LEDGER_CONTEXT_CHARS:
            return context

    context["context_truncated"] = True
    raw = context.get("recent_ledger_text")
    if isinstance(raw, dict):
        raw["text"] = str(raw.get("text", ""))[-1_000:]
        raw["truncated"] = True
    activity = context.get("recent_activity")
    if isinstance(activity, dict):
        transactions = activity.get("transactions")
        if isinstance(transactions, list) and len(transactions) > 4:
            activity["transactions"] = transactions[-4:]
            activity["truncated"] = True
            activity["omitted_transactions"] = (
                activity.get("omitted_transactions", 0) + len(transactions) - 4
            )
    balance = context.get("balance_snapshot")
    if isinstance(balance, dict) and isinstance(balance.get("accounts"), list):
        accounts = balance["accounts"]
        if len(accounts) > 20:
            balance["accounts"] = accounts[:20]
            balance["complete"] = False
            balance["omitted_accounts"] = balance.get("omitted_accounts", 0) + len(accounts) - 20
    accounts = context.get("accounts")
    if isinstance(accounts, dict):
        for root in accounts:
            values = accounts.get(root)
            if isinstance(values, list):
                omitted = max(0, len(values) - 24)
                if omitted:
                    accounts[root] = values[:24]
                    context["accounts_truncated"] = True
                    context["accounts_omitted"] = context.get("accounts_omitted", 0) + omitted
    prompt_accounts = context.get("prompt_accounts")
    if isinstance(prompt_accounts, dict):
        for root in prompt_accounts:
            values = prompt_accounts.get(root)
            if isinstance(values, list):
                omitted = max(0, len(values) - 24)
                if omitted:
                    prompt_accounts[root] = values[:24]
                    context["accounts_complete"] = False
                    context["prompt_accounts_truncated"] = True
                    context["prompt_accounts_omitted"] = (
                        context.get("prompt_accounts_omitted", 0) + omitted
                    )
    while _context_size(context) > MAX_LEDGER_CONTEXT_CHARS:
        changed = False
        if isinstance(raw, dict) and len(str(raw.get("text", ""))) > 200:
            raw["text"] = str(raw.get("text", ""))[-200:]
            raw["truncated"] = True
            changed = True
        elif isinstance(activity, dict) and activity.get("transactions"):
            transactions = activity["transactions"]
            if transactions:
                activity["transactions"] = transactions[1:]
                activity["truncated"] = True
                activity["omitted_transactions"] = activity.get("omitted_transactions", 0) + 1
                changed = True
        elif isinstance(balance, dict) and balance.get("accounts"):
            balance_accounts = balance["accounts"]
            if balance_accounts:
                balance["accounts"] = balance_accounts[:-1]
                balance["complete"] = False
                balance["omitted_accounts"] = balance.get("omitted_accounts", 0) + 1
                changed = True
        elif isinstance(accounts, dict) and any(
            isinstance(values, list) and values for values in accounts.values()
        ):
            for root in reversed(accounts):
                values = accounts.get(root)
                if isinstance(values, list) and values:
                    values.pop()
                    context["accounts_truncated"] = True
                    context["accounts_omitted"] = context.get("accounts_omitted", 0) + 1
                    changed = True
                    break
        elif isinstance(prompt_accounts, dict):
            for root in reversed(prompt_accounts):
                values = prompt_accounts.get(root)
                if isinstance(values, list) and values:
                    values.pop()
                    context["accounts_complete"] = False
                    context["prompt_accounts_truncated"] = True
                    context["prompt_accounts_omitted"] = (
                        context.get("prompt_accounts_omitted", 0) + 1
                    )
                    changed = True
                    break
        if not changed:
            break

    if _context_size(context) > MAX_LEDGER_CONTEXT_CHARS:
        context["recent_ledger_text"] = {"text": "", "truncated": True}
        context["recent_activity"] = {
            "transactions": [],
            "truncated": True,
            "omitted_transactions": context.get("recent_activity", {}).get(
                "omitted_transactions", 0
            ),
        }
        context["balance_snapshot"] = {
            "scope": "nonzero_assets_liabilities_equity",
            "accounts": [],
            "complete": False,
            "omitted_accounts": context.get("balance_snapshot", {}).get("omitted_accounts", 0),
        }
        context["prompt_accounts"] = {root: [] for root in context["prompt_accounts"]}
        context["accounts_scope"] = "income_expense"
        context["accounts_complete"] = False
        context["prompt_accounts_truncated"] = True
        context["prompt_accounts_omitted"] = context.get("prompt_accounts_omitted", 0)
        context["accounts_truncated"] = True
        if _context_size(context) > MAX_LEDGER_CONTEXT_CHARS:
            raise ValueError("Ledger context cannot be bounded")
    return context


class DayFacts:
    """One bounded value per parsed snapshot, isolated from prompt trimming."""

    def __init__(self) -> None:
        self._lock: Lock = Lock()
        self._key: tuple[object, ...] | None = None
        self._value: bytes = b""

    def get(
        self, day: date, types: AccountTypes, build: Callable[[], dict[str, Any]]
    ) -> dict[str, Any]:
        key = (day, types, decimal_context_key())
        with self._lock:
            if key == self._key:
                return json.loads(self._value)
            facts = build()
            payload = json.dumps(facts, ensure_ascii=False, separators=(",", ":")).encode()
            if len(payload) <= 2 * MAX_LEDGER_CONTEXT_CHARS:
                self._key, self._value = key, payload
            return facts


_T = TypeVar("_T")


class _Measure:
    def __init__(self, timings_ms: dict[str, float] | None):
        self.timings_ms: dict[str, float] | None = timings_ms

    def __call__(self, name: str, callback: Callable[[], _T]) -> _T:
        started = time.perf_counter()
        value = callback()
        if self.timings_ms is not None:
            self.timings_ms[name] = round((time.perf_counter() - started) * 1000, 2)
        return value


def build_ledger_context(
    entries: Sequence[object],
    *,
    as_of: date,
    target: str,
    raw_text: str,
    bean_check_passed: bool,
    account_types: AccountTypes = DEFAULT_ACCOUNT_TYPES,
    timings_ms: dict[str, float] | None = None,
    facts: DayFacts | None = None,
) -> dict[str, Any]:
    timed = _Measure(timings_ms)

    def build() -> dict[str, Any]:
        return _derive_day_facts(entries, as_of, account_types, bean_check_passed, timed)

    context = facts.get(as_of, account_types, build) if facts and bean_check_passed else build()
    context["target"] = target
    context["recent_ledger_text"] = timed(
        "recent_ledger_text", lambda: _recent_ledger_text(raw_text)
    )
    return _enforce_context_budget(context)


def _derive_day_facts(
    entries: Sequence[object],
    as_of: date,
    account_types: AccountTypes,
    bean_check_passed: bool,
    timed: _Measure,
) -> dict[str, Any]:
    transactions = _transactions(entries)
    known_accounts = _entry_accounts(entries)
    active = _active_accounts(entries, as_of, known_accounts)
    roots = tuple(root for root in account_types if account_types.count(root) == 1)
    flow_roots = tuple(r for r in (account_types.income, account_types.expenses) if r in roots)
    grouped, accounts_truncated, accounts_omitted = timed(
        "account_extraction", lambda: _group_accounts(known_accounts, roots)
    )
    prompt_accounts, prompt_accounts_truncated, prompt_accounts_omitted = timed(
        "prompt_account_extraction",
        lambda: _group_accounts(active, flow_roots),
    )
    ledger_meta: dict[str, Any] = timed(
        "ledger_metadata",
        lambda: _ledger_metadata(
            entries, transactions, active, account_types, as_of, bean_check_passed
        ),
    )

    balance_snapshot = timed(
        "balance_snapshot", lambda: _balance_snapshot(transactions, as_of, account_types)
    )
    flow_summary = timed("flow_summary", lambda: _flow_summary(transactions, as_of, account_types))
    # Beancount accepts shared role names. A posting under such a root cannot
    # be classified uniquely. Includes can also introduce unknown names.
    unclassified = sum(_root(name) not in roots for name in known_accounts)
    if len(roots) < len(account_types):
        ledger_meta["ambiguous_account_roots"] = sorted(set(account_types) - set(roots))
    if unclassified:
        ledger_meta["unclassified_accounts"] = unclassified
        balance_snapshot["complete"] = False
        flow_summary["complete"] = False
    recent_activity = timed("recent_context", lambda: _recent_activity(transactions, as_of))
    return {
        "status": "CLEAN" if bean_check_passed else "ERROR",
        "target": "",
        "accounts": grouped,
        "prompt_accounts": prompt_accounts,
        "accounts_scope": "income_expense",
        "accounts_complete": not prompt_accounts_truncated and not unclassified,
        "prompt_accounts_truncated": prompt_accounts_truncated,
        "prompt_accounts_omitted": prompt_accounts_omitted,
        "accounts_truncated": accounts_truncated,
        "accounts_omitted": accounts_omitted,
        "ledger_meta": ledger_meta,
        "balance_snapshot": balance_snapshot,
        "flow_summary": flow_summary,
        "recent_activity": recent_activity,
        "recent_ledger_text": {},
        "errors": None if bean_check_passed else "bean-check failed",
    }
