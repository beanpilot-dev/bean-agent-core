"""Beancount infrastructure utilities: CLI helpers, parse cache, workspace fingerprinting.

This module is intentionally free of domain/LLM logic.  It owns:
  - _ParsedLedger   — lightweight dataclass produced by the parser cache
  - Beancount       — static CLI helpers (bean-check, bean-format), read-only BQL,
                      in-process parse cache, and workspace fingerprinting
  - _cfg / _repo_path — tiny helpers shared with LedgerService (imported there)

Kept separate from LedgerService so each class has a single clear responsibility
and can be tested in isolation.
"""

import io
import logging
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import getcontext
from functools import cached_property
from pathlib import Path, PurePosixPath
from threading import Lock
from types import MappingProxyType
from typing import Any, TypeVar, cast

from beancount import loader
from beancount.core import account as bean_account
from beancount.core import data
from beancount.core.account_types import DEFAULT_ACCOUNT_TYPES, AccountTypes
from beancount.ops.balance import BalanceError
from beancount.parser import printer
from beancount.parser.options import get_account_types

from .bql import QuerySnapshot
from .chat_metrics import ledger_parse
from .types import DEFAULT_LEDGER_CONFIG, LedgerConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared error type (also used by LedgerService)
# ---------------------------------------------------------------------------

class LedgerFormatError(Exception):
    """A formatter failed before publication."""


class LedgerServiceError(Exception):
    """Unrecoverable ledger operation failure."""


# ---------------------------------------------------------------------------
# Tiny helpers (also imported by ledger.py for LedgerService use)
# ---------------------------------------------------------------------------

def _cfg(ledger_config: LedgerConfig | None) -> LedgerConfig:
    return ledger_config or DEFAULT_LEDGER_CONFIG


def _repo_path(workspace: str, rel_path: str) -> str:
    normalized = PurePosixPath(rel_path).as_posix().strip("/")
    parts = PurePosixPath(normalized).parts
    if not normalized or rel_path.startswith("/") or ".." in parts:
        raise LedgerServiceError("Ledger path must stay inside the repository")
    return os.path.join(workspace, *parts)


# ---------------------------------------------------------------------------
# Cache dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParsedLedgerAccount:
    """Lifecycle facts for one native account from the included ledger."""

    account_name: str
    status: str
    open_date: date | None = None
    close_date: date | None = None
    declared_currencies: tuple[str, ...] = ()
    display_name: str | None = None
    first_posting_date: date | None = None


_Fingerprint = tuple[tuple[str, int, int, int], ...]
_Lifecycle = data.Open | data.Close
_Index = TypeVar("_Index")


@dataclass(frozen=True)
class _AccountLookup:
    accounts: tuple[ParsedLedgerAccount, ...]
    positions: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class _ParsedLedger:
    entries: tuple[data.Directive, ...]
    errors: tuple[object, ...]
    error_output: str
    options: Mapping[str, Any] = field(default_factory=dict, repr=False)
    source_root: str = field(default="", repr=False)
    _indexes: dict[type, object] = field(default_factory=dict, compare=False, repr=False)
    _index_lock: Lock = field(default_factory=Lock, compare=False, repr=False)

    def index(self, kind: type[_Index], build: Callable[[], _Index]) -> _Index:
        """Only permission-independent, snapshot-local, thread-safe facts belong here."""
        with self._index_lock:
            if kind not in self._indexes:
                self._indexes[kind] = build()
            return cast(_Index, self._indexes[kind])

    @property
    def _accounts(self) -> _AccountLookup:
        return self.index(_AccountLookup, lambda: _build_account_index(self.entries))

    @property
    def account_index(self) -> tuple[ParsedLedgerAccount, ...]:
        return self._accounts.accounts

    def account_transactions(self, account: str) -> Iterator[data.Transaction]:
        """Keep native ordering. A multi-leg transaction appears once per account."""
        for position in self._accounts.positions.get(account, ()):
            entry = self.entries[position]
            assert isinstance(entry, data.Transaction)
            yield entry

    @cached_property
    def account_directives(self) -> Mapping[str, tuple[_Lifecycle, ...]]:
        directives: dict[str, list[_Lifecycle]] = defaultdict(list)
        for entry in self.entries:
            if isinstance(entry, (data.Open, data.Close)):
                directives[entry.account].append(entry)
        return MappingProxyType({k: tuple(v) for k, v in directives.items()})

    def source_path(self, workspace: str, filename: str) -> Path:
        """Map native provenance into the caller's copy without visiting an old checkout."""
        source = Path(filename)
        if not self.source_root or workspace == self.source_root:
            return source
        relative = source.relative_to(self.source_root)
        if ".." in relative.parts:
            raise LedgerServiceError("Invalid source location")
        return Path(workspace).absolute() / relative

    def sources(self, workspace: str) -> set[Path]:
        return {self.source_path(workspace, name) for name in self.options.get("include", ())}

    @cached_property
    def queries(self) -> QuerySnapshot:
        root = Path(self.source_root) if self.source_root else None
        return QuerySnapshot(self.entries, self.options, root)

    @property
    def account_types(self) -> AccountTypes:
        return get_account_types(self.options) if self.options else DEFAULT_ACCOUNT_TYPES

    def query(self, bql: str) -> tuple[list[dict[str, str]], str | None]:
        if self.errors and not self.balance_errors_only:
            return [], "Ledger unavailable for queries"
        return self.queries.query(bql)

    @cached_property
    def balance_errors_only(self) -> bool:
        # BalanceError also covers invalid currencies and unknown accounts.
        # A failed checkpoint has exactly one error and one recorded difference.
        if not self.errors or not all(isinstance(e, BalanceError) for e in self.errors):
            return False
        return len(self.errors) == sum(
            isinstance(entry, data.Balance) and entry.diff_amount is not None
            for entry in self.entries
        )


_Load = Callable[[], _ParsedLedger]
_LoadVersion = Callable[[_Load], _ParsedLedger]


def decimal_context_key() -> tuple[object, ...]:
    """Arithmetic policy affects parsing, booking, balance checks and summaries.

    Sticky flags record past operations and do not control future arithmetic.
    """
    ctx = getcontext()
    return (
        ctx.prec, ctx.rounding, ctx.Emin, ctx.Emax, ctx.clamp, ctx.capitals,
        frozenset(ctx.traps.items()),
    )


@dataclass
class _CacheEntry:
    lock: Lock = field(default_factory=Lock)
    snapshot: _ParsedLedger | None = None
    fingerprint: _Fingerprint | None = None
    arithmetic: tuple[object, ...] | None = None
    initial_load: _LoadVersion | None = None


def _parse_snapshot(main: str, root: str) -> _ParsedLedger:
    """Load without reading, deleting or creating a disk cache in a repository.

    Beancount 3's public load_file uses a disk cache. Even disabling it via
    initialize() removes existing files, and changes process-wide behavior.
    Keep this version-specific adapter local and fail closed on incompatible APIs.
    """
    try:
        if not callable(getattr(loader, "_uncached_load_file", None)):
            raise LedgerServiceError("Unsupported Beancount loader")
        entries, errors, options = loader._uncached_load_file(
            os.path.abspath(main), None, None, None
        )
        output = io.StringIO()
        printer.print_errors(errors, file=output)
        return _ParsedLedger(
            tuple(entries), tuple(errors), output.getvalue(), MappingProxyType(options), root
        )
    except Exception as exc:
        return _ParsedLedger((), (exc,), str(exc), source_root=root)


_NATIVE_ACCOUNT_ROOTS = {"Assets", "Liabilities", "Equity", "Income", "Expenses"}


def is_valid_account_name(value: str) -> bool:
    """Use Beancount's full account grammar within the supported ledger roots."""
    return value.partition(":")[0] in _NATIVE_ACCOUNT_ROOTS and bean_account.is_valid(value)


def _native_account(value: object) -> str | None:
    # Parsed entries can use ledger-configured root names. Validate the grammar
    # without narrowing an already accepted ledger to the default five names.
    return value if isinstance(value, str) and bean_account.is_valid(value) else None


def _safe_display_name(meta: object) -> str | None:
    if not isinstance(meta, dict):
        return None
    value = meta.get("name")
    if not isinstance(value, str):
        return None
    normalized = " ".join(value.split())
    return normalized[:200] or None


def _build_account_index(entries: Sequence[object]) -> _AccountLookup:
    """Build account lifecycle facts from the parsed include graph only."""
    facts: dict[str, dict[str, Any]] = {}
    positions: dict[str, list[int]] = defaultdict(list)

    def ensure(account: object) -> dict[str, Any] | None:
        # Repeated postings overwhelmingly refer to an existing account.
        # Avoid validating the same name and allocating default facts per leg.
        if isinstance(account, str) and account in facts:
            return facts[account]
        account_name = _native_account(account)
        if account_name is None:
            return None
        facts[account_name] = {
            "open_dates": [],
            "close_dates": [],
            "currencies": set(),
            "display_name": None,
            "last_lifecycle": None,
            "first_posting_date": None,
        }
        return facts[account_name]

    for position, entry in enumerate(entries):
        entry_type = entry.__class__.__name__
        account_fact = ensure(getattr(entry, "account", None))
        if account_fact is not None:
            entry_date = getattr(entry, "date", None)
            if entry_type == "Open":
                if isinstance(entry_date, date):
                    account_fact["open_dates"].append(entry_date)
                    current = account_fact["last_lifecycle"]
                    if current is None or entry_date >= current[0]:
                        account_fact["last_lifecycle"] = (entry_date, "open")
                currencies = getattr(entry, "currencies", None) or ()
                account_fact["currencies"].update(
                    currency for currency in currencies if isinstance(currency, str)
                )
                display_name = _safe_display_name(getattr(entry, "meta", None))
                if display_name is not None:
                    account_fact["display_name"] = display_name
            elif entry_type == "Close":
                if isinstance(entry_date, date):
                    account_fact["close_dates"].append(entry_date)
                    current = account_fact["last_lifecycle"]
                    if current is None or entry_date >= current[0]:
                        account_fact["last_lifecycle"] = (entry_date, "closed")

        for posting in getattr(entry, "postings", ()) or ():
            if (fact := ensure(getattr(posting, "account", None))) is not None:
                if isinstance(entry, data.Transaction):
                    rows = positions[posting.account]
                    if not rows or rows[-1] != position:
                        rows.append(position)
                day = getattr(entry, "date", None)
                first = fact["first_posting_date"]
                if isinstance(day, date) and (first is None or day < first):
                    fact["first_posting_date"] = day

    indexed: list[ParsedLedgerAccount] = []
    for account_name in sorted(facts):
        fact = facts[account_name]
        last_lifecycle = fact["last_lifecycle"]
        status = last_lifecycle[1] if last_lifecycle is not None else "open"
        indexed.append(
            ParsedLedgerAccount(
                account_name=account_name,
                status=status,
                open_date=min(fact["open_dates"], default=None),
                close_date=max(fact["close_dates"], default=None),
                declared_currencies=tuple(sorted(fact["currencies"])),
                display_name=fact["display_name"],
                first_posting_date=fact["first_posting_date"],
            )
        )
    return _AccountLookup(
        tuple(indexed), MappingProxyType({k: tuple(v) for k, v in positions.items()})
    )


# ---------------------------------------------------------------------------
# Beancount CLI helpers
# ---------------------------------------------------------------------------

class Beancount:
    _parsed_cache: dict[tuple[str, str], _CacheEntry] = {}
    _cache_lock = Lock()

    @staticmethod
    def _bean_bin(_workspace: str, name: str) -> str:
        # A ledger is data. Resolve tools next to the runtime interpreter,
        # never from a checkout or its PATH. Do not pass runtime credentials.
        return os.path.join(os.path.dirname(sys.executable), name)

    @staticmethod
    def _run_cli(workspace: str, name: str, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [Beancount._bean_bin(workspace, name), *args],
            cwd=workspace,
            env={
                "PATH": os.defpath,
                "PYTHONNOUSERSITE": "1",
                "PYTHONSAFEPATH": "1",
                "PYTHONUTF8": "1",
            },
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            timeout=30,
        )

    @staticmethod
    def bean_check(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> tuple[bool, str]:
        if os.environ.get("BEANPILOT_BEANCOUNT_VALIDATE_MODE") == "cli":
            return Beancount._bean_check_cli(workspace, ledger_config)

        parsed = Beancount._load_ledger(workspace, ledger_config)
        return not parsed.errors, parsed.error_output

    @staticmethod
    def _bean_check_cli(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> tuple[bool, str]:
        main = _repo_path(workspace, _cfg(ledger_config).entry_path)
        result = Beancount._run_cli(workspace, "bean-check", main)
        return result.returncode == 0, result.stdout + result.stderr

    @staticmethod
    def _cache_key(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> tuple[str, str]:
        config = _cfg(ledger_config)
        return os.path.abspath(workspace), config.entry_path

    @staticmethod
    def bind_initial_read(workspace: str, config: LedgerConfig, load: _LoadVersion) -> None:
        """Only the first read of a new authorized checkout may reuse a version."""
        key = Beancount._cache_key(workspace, config)
        with Beancount._cache_lock:
            Beancount._parsed_cache.setdefault(key, _CacheEntry(initial_load=load))

    @staticmethod
    def _load_ledger(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> _ParsedLedger:
        key = Beancount._cache_key(workspace, ledger_config)
        # Coalesce parallel tools on this exact entry point. A concurrent
        # invalidation drops the slot so a late parse cannot republish it.
        with Beancount._cache_lock:
            slot = Beancount._parsed_cache.setdefault(key, _CacheEntry())
        with slot.lock:
            fingerprint = Beancount._workspace_fingerprint(workspace)
            arithmetic = decimal_context_key()
            if (
                slot.snapshot is None
                or slot.fingerprint != fingerprint
                or slot.arithmetic != arithmetic
            ):
                def load() -> _ParsedLedger:
                    with ledger_parse():
                        return _parse_snapshot(_repo_path(*key), key[0])

                initial, slot.initial_load = slot.initial_load, None
                slot.snapshot = initial(load) if initial else load()
                slot.fingerprint = fingerprint
                slot.arithmetic = arithmetic
            return slot.snapshot

    @staticmethod
    def parsed_ledger(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> _ParsedLedger:
        """Return the cached parsed ledger used by in-process validation."""
        return Beancount._load_ledger(workspace, ledger_config)

    @staticmethod
    def _workspace_fingerprint(workspace: str) -> _Fingerprint:
        # Includes can use arbitrary extensions and glob patterns. Detect new
        # matches as well as replacements preserving both size and mtime.
        fingerprint: list[tuple[str, int, int, int]] = []
        for dirpath, dirnames, filenames in os.walk(workspace):
            dirnames[:] = [d for d in dirnames if d not in {".git", ".venv"}]
            for filename in filenames:
                path = os.path.join(dirpath, filename)
                try:
                    stat = os.stat(path)
                except FileNotFoundError:
                    continue
                rel_path = os.path.relpath(path, workspace)
                fingerprint.append((rel_path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size))
        return tuple(sorted(fingerprint))

    @staticmethod
    def invalidate_cache(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> None:
        with Beancount._cache_lock:
            Beancount._parsed_cache.pop(Beancount._cache_key(workspace, ledger_config), None)

    @staticmethod
    def invalidate_workspace(workspace: str) -> None:
        workspace_abs = os.path.abspath(workspace)
        with Beancount._cache_lock:
            for key in list(Beancount._parsed_cache):
                if key[0] == workspace_abs:
                    Beancount._parsed_cache.pop(key, None)

    @staticmethod
    def bean_format(workspace: str, file_path: str) -> None:
        try:
            result = Beancount._run_cli(workspace, "bean-format", file_path)
            if result.returncode != 0:
                logger.warning("bean-format failed exit_code=%s", result.returncode)
                raise LedgerFormatError("Ledger formatting failed")
            with open(file_path, encoding="utf-8") as source:
                original = source.read()
            if not result.stdout.strip() and original.strip():
                raise LedgerFormatError("Ledger formatter returned empty output")
            if original != result.stdout:
                with open(file_path, "w", encoding="utf-8") as target:
                    target.write(result.stdout)
                Beancount.invalidate_workspace(workspace)
        except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
            raise LedgerFormatError("Ledger formatting unavailable") from exc

    @staticmethod
    def run_bql_rows(
        workspace: str, bql: str, ledger_config: LedgerConfig | None = None
    ) -> tuple[list[dict[str, str]], str | None]:
        return Beancount.parsed_ledger(workspace, ledger_config).query(bql)
