"""Compile original-source edits and evaluate exactly one final candidate.

No database, model, Git transport or publication capability is available here.
"""

from __future__ import annotations

import difflib
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..beancount import Beancount, LedgerFormatError
from ..ledger_paths import loaded_sources_cover, sidecar_target_file
from ..mutations.applier import MutationApplier
from ..mutations.coordinator import MutationCoordinator
from ..mutations.plans import MutationOperation, MutationPlan, output_digest
from ..mutations.sidecar import FilesystemSidecarMutationStore
from ..plugin_policy import RepositoryPluginRejectedError, enforce_plugin_policy
from ..runtime_protocol import RuntimeProtocolError
from ..types import LedgerConfig
from .analysis import impact, outside_postings, query
from .catalog import Delete, Edit, Insert, Prepare, Replace, Simulate
from .diagnostics import failures
from .source import Authored, SourceIndex, in_scope, parse_directive, read_facts


@dataclass(frozen=True)
class Proposal:
    """Host-only evidence. Never return the executable plan to the model."""

    plan: MutationPlan
    items: list[dict[str, Any]]
    validation: dict[str, Any]
    changes: dict[str, Any]
    diff: str
    paths: list[str]


def _edit(
    root: Path,
    config: LedgerConfig,
    scope: list[str] | None,
    edit: Edit,
    previous: Authored | None,
) -> tuple[MutationOperation, dict[str, Any]]:
    if previous:
        if isinstance(edit, Insert) or edit.revision != previous.revision:
            raise RuntimeProtocolError("STALE_REVISION", "Read the current directive again")
        if not previous.editable:
            raise RuntimeProtocolError("READ_ONLY_DIRECTIVE", "The source is outside edit scope")
        if not edit.reason.strip():
            raise RuntimeProtocolError("INVALID_ARGUMENTS", "Give a reason for the historical edit")
    path = previous.path if previous else sidecar_target_file(config)
    kind = previous.kind if previous else ""
    text = ""
    if not isinstance(edit, Delete):
        text = edit.directive.rstrip("\n")
        entry = parse_directive(text, root / path)
        if previous and type(entry) is not type(previous.entry):
            raise RuntimeProtocolError("KIND_MISMATCH", "Replacements must retain directive kind")
        if not in_scope(entry, scope):
            raise RuntimeProtocolError("CONVERSATION_SCOPE", "Directive outside account scope")
        kind = type(entry).__name__.lower()
    if previous:
        if text == previous.text.rstrip("\r\n"):
            raise RuntimeProtocolError("NO_CHANGE", "The edit has no effect")
        operation = MutationOperation(
            kind="delete" if isinstance(edit, Delete) else "replace",
            target_file=path,
            old_text=previous.text,
            target_start_line=previous.start,
            text=text,
        )
    else:
        operation = MutationOperation(kind="append", text=text)
    summary = f"{edit.op.capitalize()} {kind}"
    item: dict[str, Any] = {
        "kind": kind,
        "type": edit.op,
        "summary": summary,
        "diff": text or (previous.text if previous else ""),
    }
    if previous and isinstance(edit, (Replace, Delete)):
        item.update(
            ref=previous.ref,
            revision=previous.revision,
            old_directive=previous.text,
            review_reason=edit.reason,
            risk="high",
            source_path=path,
            source_start_line=previous.start,
        )
        if text:
            item["new_directive"] = text
    if kind in {"balance", "pad"}:
        item["warning"] = (
            "Checks the account subtree at the start of the given date."
            if kind == "balance"
            else "Padding can change when earlier postings change."
        )
    return operation, item


def _compile(
    workspace: str, config: LedgerConfig, scope: list[str] | None, edits: list[Edit]
) -> tuple[MutationPlan, list[dict[str, Any]]]:
    index = None
    targets: set[str] = set()
    updates: list[MutationOperation] = []
    inserts: list[MutationOperation] = []
    items: list[dict[str, Any]] = []
    for i, edit in enumerate(edits):
        try:
            previous = None
            if not isinstance(edit, Insert):
                if edit.ref in targets:
                    raise RuntimeProtocolError("DUPLICATE_TARGET", "Edit a source only once")
                index = index or SourceIndex(workspace, config, scope)
                previous = index.get(edit.ref)
                targets.add(edit.ref)
            op, item = _edit(Path(workspace).resolve(), config, scope, edit, previous)
            (updates if previous else inserts).append(op)
            items.append(item)
        except RuntimeProtocolError as exc:
            raise RuntimeProtocolError(
                exc.code, str(exc), details={"operation_index": i, "path": f"operations[{i}]"}
            ) from None
    # Splices cannot move a subsequent target. Appends keep their requested
    # relative order (significant for same-day booking) and never become targets.
    updates.sort(key=lambda op: (op.target_file or "", -(op.target_start_line or 0)))
    plan = MutationPlan(
        tuple(updates + inserts),
        "chore(ledger): apply reviewed changes",
        "Inspect the affected directives and review the complete candidate again.",
        semantic_facts=read_facts(workspace, config),
    )
    return MutationCoordinator.seal(workspace, plan, config), items


def _diff(original: dict[str, str | None], final: dict[str, str | None], paths: list[str]) -> str:
    pieces = []
    for path in paths:
        for line in difflib.unified_diff(
            (original[path] or "").splitlines(keepends=True),
            (final[path] or "").splitlines(keepends=True),
            fromfile="/dev/null" if original[path] is None else "a/" + path,
            tofile="b/" + path,
        ):
            pieces.append(
                line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            )
    return "".join(pieces)


def evaluate(
    workspace: str,
    config: LedgerConfig,
    scope: list[str] | None,
    args: Simulate | Prepare,
) -> dict[str, Any] | Proposal:
    base = Beancount.parsed_ledger(workspace, config)
    # Raw mode skips Beancount's built-in balance and pad plugins. A clean
    # loader result cannot establish validation in that mode.
    if base.options.get("plugin_processing_mode") == "raw":
        raise RuntimeProtocolError(
            "UNSUPPORTED_VALIDATION_MODE", "Raw processing skips balance and padding checks"
        )
    plan, items = _compile(workspace, config, scope, args.operations)
    store = FilesystemSidecarMutationStore()
    targets = tuple(p.path for p in plan.preconditions)
    original = dict(store.snapshot(workspace, targets, config).files)
    assert config.sidecar_main_path is not None
    existing = {config.sidecar_main_path, *(path for path, text in original.items() if text)}
    if not loaded_sources_cover(workspace, base, existing):
        raise RuntimeProtocolError("LAYOUT_INVALID", "Write target outside the active ledger")
    with tempfile.TemporaryDirectory(prefix="beanpilot-candidate-") as tmp:
        draft = str(Path(tmp, "ledger"))
        try:
            store.copy_workspace(workspace, draft)
            MutationApplier(store).apply(draft, plan, config)
            enforce_plugin_policy(draft, config)
            clean, _ = Beancount.bean_check(draft, config)
            applied = store.snapshot(draft, targets, config)
            if clean:
                for path, content in applied.files.items():
                    if original[path] != content:
                        Beancount.bean_format(draft, str(Path(draft, path)))
                if store.snapshot(draft, targets, config) != applied:
                    enforce_plugin_policy(draft, config)
                    Beancount.invalidate_workspace(draft)
                    clean, _ = Beancount.bean_check(draft, config)
            parsed = Beancount.parsed_ledger(draft, config)
            if not loaded_sources_cover(draft, parsed, targets):
                raise RuntimeProtocolError("LAYOUT_INVALID", "Candidate outside the active ledger")
            clean = clean and not parsed.errors
            final = dict(store.snapshot(draft, targets, config).files)
            validation: dict[str, Any] = {
                "status": "validated" if clean else "failed",
                "operation_count": len(items),
                "transaction_count": sum(i["kind"] == "transaction" for i in items),
                "historical_edit_count": sum(i["type"] != "insert" for i in items),
                "assertion_count": sum(i["kind"] == "balance" for i in items),
                "account_closure_count": sum(i["kind"] == "close" for i in items),
                "error_count": 0,
            }
            if not clean:
                validation.update(failures(parsed.errors, draft, config, final, items))
            if (
                scope
                and (clean or parsed.balance_errors_only)
                and outside_postings(base, scope) != outside_postings(parsed, scope)
            ):
                raise RuntimeProtocolError(
                    "CONVERSATION_SCOPE", "The candidate changes postings outside account scope"
                )
            changes = impact(base, parsed)
            if isinstance(args, Simulate):
                result: dict[str, Any] = {"validation": validation, "impact": changes}
                if args.bql and changes is not None:
                    result["query"] = query(parsed, draft, args.bql)
                return result
            if not clean or changes is None:
                raise RuntimeProtocolError(
                    "VALIDATION_FAILED",
                    "The candidate failed final ledger validation",
                    details={
                        "validation": validation,
                        "remediation": "Inspect ledger_simulate before revising the candidate.",
                    },
                )
            paths = [path for path in targets if original[path] != final[path]]
            if not paths:
                raise RuntimeProtocolError("NO_CHANGE", "No file would change")
            diff = _diff(original, final, paths)
            if not diff or len(diff.encode()) > 128 * 1024:
                raise RuntimeProtocolError("REVIEW_LIMIT", "Cannot display the full change")
            return Proposal(
                replace(plan, output_digest=output_digest(final)),
                items,
                validation,
                changes,
                diff,
                paths,
            )
        except (RepositoryPluginRejectedError, LedgerFormatError):
            raise RuntimeProtocolError("INVALID_CANDIDATE", "Candidate checks failed") from None
        finally:
            Beancount.invalidate_workspace(draft)
