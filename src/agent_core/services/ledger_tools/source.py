"""Address authored entries. Booked entries can include synthetic transactions.

Only parser-recognized dated entries from the active include graph have source
identities. The caller never supplies a path or byte offset to a mutation.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from beancount.core import data, getters
from beancount.parser import lexer, parser

from ..beancount import Beancount, _ParsedLedger
from ..ledger_paths import has_management_header, is_managed_ledger_path
from ..mutations.facts import SemanticFact
from ..mutations.sidecar import _require_sidecar_path
from ..runtime_protocol import RuntimeProtocolError
from ..transaction_index import _posting_cost_basis, _posting_facts
from ..types import LedgerConfig
from .catalog import MAX_DIRECTIVE, Directives

_CONTROLS = {"INCLUDE", "PLUGIN", "OPTION", "PUSHTAG", "POPTAG", "PUSHMETA", "POPMETA"}
_UNSAFE_CHAR = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u0085\u2028\u2029]")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def accounts(entry: data.Directive) -> list[str]:
    return sorted(getters.get_entry_accounts(entry))


def account_in_scope(name: str, scope: list[str]) -> bool:
    return any(name == prefix or name.startswith(prefix + ":") for prefix in scope)


def in_scope(entry: data.Directive, scope: list[str] | None) -> bool:
    if not scope:
        return True
    # Account-scoped conversations cannot change global settings or use
    # untyped custom entries to make writes outside the conversation.
    names = accounts(entry)
    return bool(names) and all(account_in_scope(name, scope) for name in names)


def parse_directive(text: str, target: Path) -> data.Directive:
    """Parse ONE dated block without invoking the loader or resolving includes."""
    if _UNSAFE_CHAR.search(text) or any(
        line and line[0] not in " \t" for line in text.split("\n")[1:]
    ):
        raise RuntimeProtocolError(
            "INVALID_DIRECTIVE", "Use one dated directive with indented continuation lines"
        )
    for position, (token, _, value, *_) in enumerate(lexer.lex_iter_string(text)):
        if position == 0 and token != "DATE":
            raise RuntimeProtocolError("INVALID_DIRECTIVE", "Begin with a date")
        if token in _CONTROLS or (token == "KEY" and value in {b"filename", b"lineno"}):
            raise RuntimeProtocolError("UNSUPPORTED_CONTROL", "File controls are not directives")
    try:
        entries, errors, options = parser.parse_string(text, report_filename=str(target))
    except (ValueError, ArithmeticError, UnicodeError):
        raise RuntimeProtocolError("INVALID_DIRECTIVE", "Invalid directive syntax") from None
    # A standalone block has no surrounding option "name_assets" etc. Defer
    # only root validity to the full file in the disposable candidate. The
    # native parser still provides the original account for scope checks.
    syntax_errors = [
        error for error in errors if not error.message.startswith("Invalid account name: ")
    ]
    if syntax_errors or len(entries) != 1 or options.get("include") or options.get("plugin"):
        raise RuntimeProtocolError("INVALID_DIRECTIVE", "Check native Beancount syntax")
    entry = entries[0]
    if entry.meta["filename"] != str(target) or entry.meta["lineno"] != 1:
        raise RuntimeProtocolError("INVALID_DIRECTIVE", "Invalid directive source")
    if isinstance(entry, data.Document):
        # Parse against an unrelated directory as well. A relative path must
        # resolve relative to the directive, never the machine running Core.
        check = parser.parse_string(text, report_filename="/__relative__/source.bean")[0][0]
        path = Path(entry.filename)
        if (
            not isinstance(check, data.Document)
            or not path.is_relative_to(target.parent)
            or path.resolve() != path
            or not path.is_file()
            or check.filename != str(Path("/__relative__") / path.relative_to(target.parent))
        ):
            raise RuntimeProtocolError(
                "DOCUMENT_UNAVAILABLE", "Use an existing relative document under the ledger file"
            )
    return entry


def _spans(source: str) -> dict[int, int]:
    """Inclusive physical lines from the Beancount lexer, including multiline strings.

    Whitespace and trailing standalone comments do not belong to an entry. A
    DATE in a posting or metadata value is not a new directive.
    """
    spans: dict[int, int] = {}
    start = None
    first = True
    for token, line, *_ in lexer.lex_iter_string(source):
        if token == "EOL":
            first = True
            continue
        if first and token != "INDENT":
            start = line if token == "DATE" else None
        first = False
        if start is not None and token != "INDENT":
            spans[start] = line
    return spans


@dataclass(frozen=True, slots=True)
class Authored:
    path: str
    start: int
    end: int
    text: str
    kind: str
    day: str
    names: tuple[str, ...]
    booked: data.Directive | None
    editable: bool = False

    @property
    def revision(self) -> str:
        return "sha256:" + _digest(self.text)

    @property
    def ref(self) -> str:
        return "dir1_" + _digest(f"{self.path}\0{self.start}\0{self.revision}")

    def summary(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "kind": self.kind,
            "date": self.day,
            "editable": self.editable,
            "summary": self.text.partition("\n")[0][:240],
        }

    def detail(self) -> dict[str, Any]:
        result = {
            **self.summary(),
            "revision": self.revision,
            "directive": self.text,
            "source": {"path": self.path, "start": self.start, "end": self.end},
            "accounts": list(self.names),
        }
        if isinstance(self.booked, data.Transaction):
            postings = []
            for p in self.booked.postings:
                posting = _posting_facts(p, include_metadata=False)
                if cost := _posting_cost_basis(p):
                    posting["cost_basis"] = cost
                postings.append(posting)
            result["postings"] = postings
        return result


def included_sources(workspace: str, config: LedgerConfig) -> list[Path]:
    return _sources(workspace, Beancount.parsed_ledger(workspace, config))


def _sources(workspace: str, parsed: _ParsedLedger) -> list[Path]:
    root = Path(workspace).resolve()
    sources = []
    for path in sorted(parsed.sources(workspace)):
        if (
            not path.is_relative_to(root)
            or path.resolve() != path
            or ".git" in path.relative_to(root).parts
            or not path.is_file()
        ):
            raise RuntimeProtocolError("INVALID_SOURCE", "Source outside the active ledger")
        sources.append(path)
    if not sources:
        raise RuntimeProtocolError("INVALID_SOURCE", "Ledger source unavailable")
    return sources


def read_facts(workspace: str, config: LedgerConfig) -> tuple[SemanticFact, ...]:
    root = Path(workspace).resolve()
    return tuple(
        SemanticFact("included_file_digest", str(path.relative_to(root)), _digest(path.read_text()))
        for path in included_sources(workspace, config)
    )


class SourceTable:
    """Immutable source facts independent of caller scope and management layout."""

    def __init__(self, root: Path, parsed: _ParsedLedger, paths: list[Path]):
        booked = {
            (e.meta.get("filename"), e.meta.get("lineno"), type(e)): e for e in parsed.entries
        }
        self.by_ref: dict[str, Authored] = {}
        for path in paths:
            relative = str(path.relative_to(root))
            native_path = str(Path(parsed.source_root, relative))
            source = path.read_bytes().decode("utf-8")
            lines = source.split("\n")
            lines = [line + "\n" for line in lines[:-1]] + lines[-1:]
            spans = _spans(source)
            entries, errors, _ = parser.parse_string(source, report_filename=str(path))
            if errors or len(entries) != len(spans):
                raise RuntimeProtocolError("INVALID_SOURCE", "Cannot locate source directives")
            for entry in entries:
                start = entry.meta.get("lineno")
                if (
                    type(start) is not int
                    or start not in spans
                    or entry.meta.get("filename") != str(path)
                ):
                    raise RuntimeProtocolError("INVALID_SOURCE", "Ambiguous source directive")
                end = spans.pop(start)
                text = "".join(lines[start - 1 : end])
                item = Authored(
                    relative,
                    start,
                    end,
                    text,
                    type(entry).__name__.lower(),
                    entry.date.isoformat(),
                    tuple(accounts(entry)),
                    booked.get((native_path, start, type(entry))),
                )
                self.by_ref[item.ref] = item
        self.newest = tuple(
            sorted(
                self.by_ref.values(), key=lambda row: (row.day, row.path, row.start), reverse=True
            )
        )


class SourceIndex:
    """Resolve permissions against this caller and the current checkout."""

    def __init__(self, workspace: str, config: LedgerConfig, scope: list[str] | None = None):
        root = Path(workspace).resolve()
        parsed = Beancount.parsed_ledger(workspace, config)
        paths = _sources(workspace, parsed)
        self._scope = scope
        self._workspace = workspace
        self._config = config
        self._managed: dict[str, bool] = {}
        self._table = parsed.index(SourceTable, lambda: SourceTable(root, parsed, paths))

    def _authorize(self, item: Authored) -> Authored:
        if len(item.text) > MAX_DIRECTIVE:
            return item
        # All includes have already passed _sources. Check write eligibility
        # only for files actually on this page and never across requests.
        if item.path not in self._managed:
            self._managed[item.path] = is_managed_ledger_path(item.path, self._config) and (
                self._config.management_id == "legacy"
                or has_management_header(Path(self._workspace, item.path), self._config)
            )
            if self._managed[item.path]:
                _require_sidecar_path(self._workspace, item.path, self._config)
        if not self._managed[item.path]:
            return item
        scope = self._scope
        if scope and (not item.names or not all(account_in_scope(n, scope) for n in item.names)):
            return item
        return replace(item, editable=True)

    def get(self, ref: str) -> Authored:
        item = self._table.by_ref.get(ref)
        if item is None:
            raise RuntimeProtocolError(
                "STALE_DIRECTIVE", "The source changed or is unavailable. Search again"
            )
        return self._authorize(item)

    def search(self, filters: Directives) -> dict[str, Any]:
        text = filters.text.casefold() if filters.text else None

        def matches(item: Authored) -> bool:
            if filters.kind and filters.kind != item.kind:
                return False
            if (filters.date_from and item.day < filters.date_from) or (
                filters.date_to and item.day > filters.date_to
            ):
                return False
            if filters.account and not any(
                name == filters.account
                or (filters.descendants and name.startswith(filters.account + ":"))
                for name in item.names
            ):
                return False
            return not text or text in item.text.casefold()

        rows = self._table.newest
        if not (filters.kind or filters.date_from or filters.date_to or filters.account or text):
            page = list(rows[filters.offset : filters.offset + filters.limit])
            total = len(rows)
        else:
            total = 0
            page = []
            for item in rows:
                if matches(item):
                    if total >= filters.offset and len(page) < filters.limit:
                        page.append(item)
                    total += 1
        return {
            "rows": [self._authorize(item).summary() for item in page],
            "total": total,
            "count": len(page),
            "offset": filters.offset,
            "truncated": total > filters.offset + len(page),
        }
