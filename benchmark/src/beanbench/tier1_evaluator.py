"""Evaluate only the directives actually sealed by the verified gateway."""

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal

from beancount.core.data import Price, Transaction
from beancount.parser import booking, parser

from .config import DeterministicAssertions


@dataclass
class Tier1Result:
    errors: list[str] = field(default_factory=list)
    mismatch_fields: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.errors

    @property
    def score(self) -> int:
        return int(self.passed)


def _quote(value: str | None) -> tuple[Decimal, str] | None:
    if value is None:
        return None
    number, currency = value.split()
    return Decimal(number), currency


def _postings(entry: Transaction) -> Counter:
    return Counter(
        (
            p.account,
            p.units.number,
            p.units.currency,
            (p.cost.number, p.cost.currency) if p.cost else None,
            (p.price.number, p.price.currency) if p.price else None,
        )
        for p in entry.postings
    )


def parse_preview(text: str) -> list:
    # The gateway already checked balance against the fixture. Never load
    # model-controlled plugins or mix existing fixture entries into scoring.
    entries, errors, options = parser.parse_string(text)
    if errors or not entries or any(not isinstance(e, (Transaction, Price)) for e in entries):
        raise ValueError("invalid preview")
    # Resolve valid Beancount shorthand (a single elided posting amount)
    # before comparing normalized units. Do not run plugins or follow includes.
    booked, failures = booking.book(entries, options)
    if failures or len(entries) != len(booked):
        raise ValueError("invalid booking")
    return booked


def evaluate_tier1(beancount_block: str, assertions: DeterministicAssertions) -> Tier1Result:
    try:
        entries = parse_preview(beancount_block)
    except ValueError:
        return Tier1Result(["invalid_preview"])
    if len(entries) != 1:
        return Tier1Result(["entry_count"])
    entry = entries[0]
    errors = []
    mismatch_fields = []
    if type(entry).__name__.lower() != assertions.entry_type:
        return Tier1Result(["entry_type"])
    if str(entry.date) != assertions.date:
        errors.append("date")
    if isinstance(entry, Price):
        quote = assertions.price_assertion
        if not quote or (entry.currency, entry.amount.number, entry.amount.currency) != (
            quote["commodity"],
            Decimal(quote["amount"]),
            quote["currency"],
        ):
            errors.append("price")
    elif isinstance(entry, Transaction):
        expected = Counter(
            (p.account, Decimal(p.units), p.currency, _quote(p.cost), _quote(p.unit_price))
            for p in assertions.posting_multiset
        )
        actual = _postings(entry)
        if actual != expected:
            errors.append("posting_multiset")
            # Only expose fixed labels. Never report the differing ledger values.
            for i, name in enumerate(("account", "units", "currency", "cost", "unit_price")):
                if Counter(p[i] for p in actual.elements()) != Counter(
                    p[i] for p in expected.elements()
                ):
                    mismatch_fields.append(name)
            if not mismatch_fields:
                mismatch_fields.append("posting_association")
        if not set(assertions.required_tags).issubset(entry.tags):
            errors.append("tags")
        if not set(assertions.required_links).issubset(entry.links):
            errors.append("links")
        if any(str(entry.meta.get(k)) != v for k, v in assertions.required_metadata.items()):
            errors.append("metadata")
            missing = set(assertions.required_metadata).difference(entry.meta)
            mismatch_fields.append("metadata_missing" if missing else "metadata_value")
        if any(
            p.account.startswith(tuple(assertions.forbidden_account_prefixes))
            for p in entry.postings
        ):
            errors.append("forbidden_prefix")
    return Tier1Result(errors, mismatch_fields)
