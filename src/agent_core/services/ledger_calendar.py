"""Calendar boundaries for reads. Git timestamps and sidecar selection are independent."""

from datetime import date, datetime, timezone
from typing import Any


def utc_today() -> date:
    """Default when the host did not supply a localized day."""
    return datetime.now(timezone.utc).date()


def context_day(ledger_meta: dict[str, Any] | None = None) -> date:
    """Keep tools on the preflight day, defaulting to UTC for an unbound read."""
    value = (ledger_meta or {}).get("as_of")
    return date.fromisoformat(value) if value else utc_today()


def account_status(opened: date | None, closed: date | None, as_of: date) -> str:
    """Lifecycle at the end of a Beancount day. Close follows same-day postings."""
    if opened is not None and as_of < opened:
        return "not_yet_open"
    if closed is not None and as_of >= closed:
        return "closed"
    return "open"
