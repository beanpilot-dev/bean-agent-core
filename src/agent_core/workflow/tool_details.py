"""Private chat-only tool projections. No SDK IDs, envelopes or untyped payloads."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypeGuard

from beancount.parser import parser
from pydantic_ai.messages import ModelMessage, ToolCallPart, ToolReturnPart

from agent_core.services.activity import ActivityEmitter
from agent_core.services.ledger_tools.catalog import KINDS, MAX_DIRECTIVE
from agent_core.services.ledger_tools.source import accounts

_EVENT_BYTES = 16 * 1024
_TURN_BYTES = 128 * 1024
_MAX_EVENTS = 32
_MAX_ITEMS = 32
_MAX_TEXT = 2048
_Outcome = Literal["returned", "failed", "approval_required", "guide_suggestion"]
_Object = dict[str, object]
_Input = Mapping[str, object] | Mapping[object, object]
_Rule: TypeAlias = (
    type[str] | type[bool] | type[int] | type[float] | re.Pattern[str]
    | set[str] | dict[str, "_Rule"] | list["_Rule"]
)


def _fields(text: str = "", /, **other: _Rule) -> dict[str, _Rule]:
    return {**dict.fromkeys(text.split(), str), **other}


_EDIT = {"insert", "replace", "delete"}
_REF = re.compile(r"dir1_[a-f0-9]{64}")
_OPERATION = _fields(op=_EDIT, ref=_REF)
_SUMMARY = _fields("date", kind=set(KINDS), accounts=[str])
_ATTACHMENT = re.compile(r"att_[0-9]{1,3}")
_ARGUMENTS = {
    "ledger_status": _fields(include_guide=bool),
    "ledger_accounts": _fields("query account_type as_of status", offset=int, limit=int),
    # A substring lookup can contain the entire authored line.
    "ledger_directives": _fields(
        "account date_from date_to", kind=set(KINDS), descendants=bool, offset=int, limit=int,
    ),
    "ledger_get_directive": _fields(ref=_REF),
    "ledger_inventory": _fields("account currency before", descendants=bool),
    "ledger_query": _fields("bql"),
    "ledger_simulate": _fields("bql", operations=[_OPERATION]),
    "prepare_change_set": _fields(operations=[_OPERATION]),
    "prepare_guide_change": _fields(action={"add", "remove", "replace", "clear"}),
    "attachment_read": _fields(attachment_id=_ATTACHMENT, offset_line=int, limit_lines=int),
    "attachment_search": _fields(attachment_id=_ATTACHMENT, max_matches=int),
    "market_fetch_price": _fields("instrument"),
}
_PAGE = _fields(offset=int, count=int, total=int, truncated=bool)
# Authored.summary()["summary"] contains a literal source line, including notes and comments.
_ENTRY = _fields("date", kind=set(KINDS), editable=bool)
# BeanQuery column aliases are model-controlled. Never turn arbitrary column
# names into keys in a browser object, even for an authenticated request.
_QUERY_ROW = _fields(
    "date year month day account currency number amount payee narration flag units position "
    + "balance cost price weight count total sum value quantity net income expenses assets "
    + "liabilities equity actual expected difference tolerance discrepancy "
    + "sum(position) sum(units) sum(number) count(*)"
)
_QUERY = _fields(count=int, rows=[_QUERY_ROW])
_COST = _fields("number currency date label")
_ASSERTION = _fields("target actual difference tolerance", passed=bool)
_IMPACT: dict[str, _Rule] = {
    name: _fields(total=int, truncated=bool, rows=[row])
    for name, row in {
        "positions": _fields("account currency before after delta", cost=_COST),
        "padding": _fields("date account currency before after delta"),
        "assertions": _fields(
            "date account currency", occurrence=int, before=_ASSERTION, after=_ASSERTION,
        ),
    }.items()
}
_VALIDATION = _fields(
    status={"validated", "failed"}, operation_count=int, transaction_count=int,
    historical_edit_count=int, assertion_count=int, account_closure_count=int, error_count=int,
)
_RESULTS = {
    "ledger_status": _fields(
        preflight=_fields(status={"CLEAN", "BALANCE_ERRORS", "UNCHECKED"}, error_count=int),
        ledger=_fields(
            "as_of booking processing_mode", included_file_count=int, operating_currencies=[str],
        ),
    ),
    "ledger_accounts": _fields(
        "as_of", **_PAGE, rows=[_fields(
            "account_name display_name status open_date close_date", declared_currencies=[str],
            has_postings=bool, within_conversation_scope=bool,
        )],
    ),
    "ledger_directives": _fields(**_PAGE, rows=[_ENTRY]),
    "ledger_get_directive": _fields(entry=_fields(
        **_ENTRY, accounts=[str],
        postings=[_fields("account price", units=_fields("number currency"))],
    )),
    "ledger_inventory": _fields(
        "account before", descendants=bool,
        positions=[_fields("account number currency", cost=_COST)],
    ),
    "ledger_query": _QUERY,
    "ledger_simulate": _fields(validation=_VALIDATION, query=_QUERY, impact=_IMPACT),
    "attachment_read": _fields(offset_line=int, end_line=int, total_lines=int, truncated=bool),
    "attachment_search": _fields(match_count=int, truncated=bool),
    "market_fetch_price": _fields(
        "instrument quote_currency provider effective_date effective_at freshness", price=float,
    ),
}
_PREVIEW = _fields(validation=_VALIDATION, items=[_fields(kind=set(KINDS), type=_EDIT)])
_ERRORS = set("""
    INVALID_ARGUMENTS CONCURRENT_REVISION BQL_COLUMNS BQL_LIMIT_EXCEEDED BQL_FAILED
    LEDGER_INVALID LEDGER_UNAVAILABLE VALIDATION_FAILED UNKNOWN_ACCOUNT ATTACHMENT_NOT_FOUND
    INVALID_OFFSET INVALID_LIMIT INVALID_QUERY ATTACHMENT_UNAVAILABLE INVALID_INSTRUMENT
    INVALID_FX_PAIR PROVIDER_UNAVAILABLE PROVIDER_INVALID_RESPONSE unchanged_rejected_input
    separate_preparation_required CONVERSATION_SCOPE DUPLICATE_TARGET INVALID_SOURCE
    DOCUMENT_UNAVAILABLE STALE_DIRECTIVE LAYOUT_INVALID NO_CHANGE REVIEW_LIMIT WRITE_DISABLED
    INVALID_DIRECTIVE UNSUPPORTED_VALIDATION_MODE INVALID_CANDIDATE KIND_MISMATCH
    READ_ONLY_DIRECTIVE STALE_REVISION UNSUPPORTED_CONTROL
    INPUT_TOO_LARGE RESULT_TOO_LARGE
""".split())
# A permitted business field can still contain pasted credentials, raw
# exception text, serialized data or a path. Omit the entire value, including
# any suffix, rather than trying to edit arbitrary strings in place.
_PRIVATE_TEXT = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}\s*(?:(?:open|close|commodity|pad|balance|txn|note|event|query|"
    + r'price|document|custom)\b|[A-Z*?!&#%](?=\s|"))|'
    + r"[\x00-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069\ud800-\udfff{}\\]|^\s*\[|://|@|"
    + r"(?<!\s)/|/(?!\s)|\.(?:beancount|bean|pem|key|git)\b|"
    + r"bearer|authorization|cookie|api[_ -]?key|secret|password|token|signature|"
    + r"private[_ -]?key|credential|oauth|gh[pousr]_|github_pat_|sk[-_]|"
    + r"AIza|AKIA|eyJ[A-Za-z0-9_-]+\.|-----BEGIN|chain[_ -]?of[_ -]?thought|"
    + r"reasoning|<think|system[_ -]?prompt|traceback|exception|stderr|stdout|"
    + r"opaque_payload|execution_spec|pending_action|runtime_seal|approval_proof|"
    + r"base64|[A-Za-z0-9_=-]{40,}", re.IGNORECASE,
)
_PRIVATE_COLUMN = re.compile(
    r"constructor|prototype|toString|valueOf|hasOwnProperty|isPrototypeOf|propertyIsEnumerable|"
    + r"toLocaleString|cells|meta|path|file|source|line(?:no|number)|digest|prompt|reasoning|"
    + r"thought|attachment|grant|payload|token|key|header|credential|message|content|diff|"
    + r"directive|guide|error|trace|log|raw|private|internal|system|auth|json|url|uri|id$",
    re.IGNORECASE,
)
_PRIVATE_QUERY = re.compile(
    r"(?:\b|_)meta(?:data)?\b|\b(?:filename|location|lineno|source|filepath|path)\b"
    + r'|#notes\b|"notes"',
    re.IGNORECASE,
)


def _size(value: object) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


def _is_object(value: object) -> TypeGuard[dict[object, object]]:
    return type(value) is dict


def _is_array(value: object) -> TypeGuard[list[object]]:
    return type(value) is list


def _pages(data: _Input) -> Iterator[list[object]]:
    for value in data.values():
        if _is_array(value) and value:
            yield value
        elif _is_object(value):
            yield from _pages(value)


@dataclass
class _Projection:
    """Only build values described by the static shape. Drop whole oversized rows."""

    truncated: bool = False
    summarize: bool = False

    def operation(self, text: object) -> _Object:
        # A successful simulation or preparation already accepted this single
        # dated block. Read native fields in memory without replaying the tool,
        # loading any file, or exposing the source, narration or metadata.
        if type(text) is str and 0 < len(text) <= MAX_DIRECTIVE:
            try:
                entries = parser.parse_string(text)[0]
                if len(entries) == 1:
                    entry = entries[0]
                    return self.fields({
                        "kind": type(entry).__name__.lower(),
                        "date": entry.date.isoformat(),
                        "accounts": accounts(entry),
                    }, _SUMMARY)
            except (ArithmeticError, ValueError, UnicodeError):
                pass
        self.truncated = True
        return {}

    def aliases(self, row: _Input) -> list[_Object]:
        cells: list[_Object] = []
        for key, value in row.items():
            if key in _QUERY_ROW:
                continue
            if (
                len(cells) >= _MAX_ITEMS or type(key) is not str
                or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,47}", key)
                or _PRIVATE_TEXT.search(key) or _PRIVATE_COLUMN.search(key)
            ):
                self.truncated = True
                continue
            if (item := self.value(value, str)) is not None:
                cells.append({"column": key, "value": item})
        return cells

    def fields(self, source: _Input, shape: Mapping[str, _Rule]) -> _Object:
        result: _Object = {}
        # Query aliases are projected separately. The response status is
        # already carried alongside this projection.
        if shape is not _QUERY_ROW and any(
            key not in shape and key != "status" and value is not None
            for key, value in source.items()
        ):
            self.truncated = True
        if shape is _QUERY_ROW and (cells := self.aliases(source)):
            result["cells"] = cells
        if shape is _OPERATION and self.summarize and source.get("op") in ("insert", "replace"):
            result.update(self.operation(source.get("directive")))
        for key, schema in shape.items():
            if key not in source:
                continue
            value = source[key]
            if value is None:
                result[key] = None
                continue
            if key == "instrument" and type(value) is str and re.fullmatch(
                r"[a-zA-Z]{3}/[a-zA-Z]{3}", value
            ):
                result[key] = value
                continue
            if (item := self.value(value, schema)) is not None:
                result[key] = item
        return result

    def value(self, value: object, schema: _Rule) -> object:
        if isinstance(schema, dict) and _is_object(value):
            return self.fields(value, schema)
        if isinstance(schema, list) and _is_array(value):
            items: list[object] = []
            used = 0
            for entry in value[:_MAX_ITEMS]:
                item = self.value(entry, schema[0])
                if item is None:
                    continue
                used += _size(item) + 1
                if used > _EVENT_BYTES - 1024:
                    break
                items.append(item)
            self.truncated |= len(items) != len(value)
            return items
        if schema is bool and type(value) is bool:
            return value
        if schema is int and type(value) is int and 0 <= value < 2**53:
            return value
        if schema is float and (type(value) is float or type(value) is int) and abs(value) < 2**53:
            return value
        if type(value) is str and len(value) <= _MAX_TEXT:
            if isinstance(schema, re.Pattern) and schema.fullmatch(value):
                return value
            if isinstance(schema, set) and value in schema:
                return value
            if schema is str and not _PRIVATE_TEXT.search(value):
                return value
        self.truncated = True
        return None


def _error_code(value: _Input) -> _Object:
    status = value.get("status")
    key = "error" if status == "repairable_error" else "error_code"
    code = value.get(key)
    if status in ("repairable_error", "ERROR") and type(code) is str and code in _ERRORS:
        return {"status": status, key: code}
    return {}


@dataclass(repr=False)
class _Call:
    name: str
    sequence: int
    part: ToolCallPart | None


class ToolDetails:
    """One private stream. Only activity sequences cross the call identity boundary."""

    def __init__(self, emitter: ActivityEmitter) -> None:
        self.emitter: ActivityEmitter = emitter
        self._active: dict[str, _Call] = {}
        self._remaining: int = _TURN_BYTES
        self._events: int = 0

    def started(self, part: ToolCallPart, valid: bool = True) -> Iterator[_Object]:
        name, key = part.tool_name, part.tool_call_id
        if not key or key in self._active or name not in _ARGUMENTS:
            return
        start = self.emitter.tool(name, "started")
        self._active[key] = _Call(name, self.emitter.sequence, part if valid else None)
        yield start
        if not valid:
            yield from self._end(key, "failed", {})

    def returned(self, part: ToolReturnPart) -> Iterator[_Object]:
        name, key = part.tool_name, part.tool_call_id
        call = self._active.get(key)
        if not call or call.name != name:
            return
        # A retry's content is SDK feedback and can include raw rejected inputs.
        if part.outcome != "success" or not _is_object(part.content):
            yield from self._end(key, "failed", {})
            return
        expected = "ok" if name.startswith("ledger_") else "SUCCESS"
        if name not in _RESULTS or part.content.get("status") != expected:
            yield from self._end(key, "failed", part.content)
            return
        yield from self._end(key, "returned", part.content)

    def proposed(self, key: str, action: _Object | None = None) -> Iterator[_Object]:
        """Called only after the verified approval or guide event has been delivered."""
        call = self._active.get(key)
        if not call:
            return
        if action and call.name == "prepare_change_set":
            yield from self._end(key, "approval_required", action)
        elif action is None and call.name == "prepare_guide_change":
            yield from self._end(key, "guide_suggestion", {})

    def unresolved(self) -> Iterator[_Object]:
        for key in list(self._active):
            yield from self._end(key, "failed", {})

    def nonstreaming(self, history: list[ModelMessage]) -> Iterator[_Object]:
        """The empty-stream fallback runs without events. Use only its new SDK parts."""
        for message in history:
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    yield from self.started(part)
                elif isinstance(part, ToolReturnPart):
                    yield from self.returned(part)

    def _end(self, key: str, outcome: _Outcome, result: _Input) -> Iterator[_Object]:
        call = self._active.pop(key)
        end = self.emitter.tool(call.name, "failed" if outcome == "failed" else "completed")
        sequence = self.emitter.sequence
        yield end
        if self._events >= _MAX_EVENTS or self._remaining <= 0:
            return
        try:
            detail = self._project(call, sequence, outcome, result)
        except Exception:
            # Optional display data cannot abort a chat, leak an exception or
            # invalidate the verified approval that preceded it.
            return
        size = _size(detail)
        if size <= min(_EVENT_BYTES, self._remaining):
            self._events += 1
            self._remaining -= size
            yield detail

    def _project(self, call: _Call, end: int, outcome: _Outcome, raw: _Input) -> _Object:
        projection = _Projection(truncated=call.part is None, summarize=outcome != "failed")
        args = call.part.args_as_dict() if call.part else {}
        arguments = projection.fields(args, _ARGUMENTS[call.name])
        query_tool = call.name in ("ledger_query", "ledger_simulate")
        bql = arguments.get("bql")
        if query_tool and isinstance(bql, str) and _PRIVATE_QUERY.search(bql):
            _ = arguments.pop("bql", None)
            projection.truncated = True
        if outcome == "approval_required":
            display = raw["display"]
            if not _is_object(display):
                raise ValueError("Invalid approval display")
            result = projection.fields({
                "validation": raw["validation"], "items": display["items"],
            }, _PREVIEW)
        elif outcome == "returned":
            result = {"status": raw["status"], **projection.fields(raw, _RESULTS[call.name])}
            # A harmless alias cannot make a metadata or source query suitable
            # for retention. Keep only the count if the query itself is hidden.
            if query_tool and not arguments.get("bql"):
                page = result if call.name == "ledger_query" else result.get("query")
                if _is_object(page) and "rows" in page:
                    _ = page.pop("rows")
                    projection.truncated = True
        else:
            result = _error_code(raw)
        detail: _Object = {
            "type": "tool_detail", "version": 1, "run_id": self.emitter.run_id,
            "start_sequence": call.sequence, "end_sequence": end,
            "tool_name": call.name, "outcome": outcome, "arguments": arguments,
            "result": result, "truncated": projection.truncated,
        }
        # A simulation can carry several independently paged impact lists.
        # Preserve their counts and complete rows, including precise quantities.
        while _size(detail) > _EVENT_BYTES:
            detail["truncated"] = True
            if largest := max(_pages(detail), key=_size, default=None):
                del largest[len(largest) // 2:]
            else:
                detail["result"] = {}
                break
        return detail
