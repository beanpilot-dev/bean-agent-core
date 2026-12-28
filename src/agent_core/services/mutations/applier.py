"""Sidecar-only replay of ordered mutation operations."""

from itertools import groupby

from ..types import LedgerConfig
from .persistence import SidecarMutationStore
from .plans import MutationOperation, MutationPlan
from .sidecar import FilesystemSidecarMutationStore


def _batch_key(operation: MutationOperation) -> tuple[str, str | None]:
    if (
        operation.kind in {"replace", "delete"}
        and operation.target_start_line
        and operation.old_text
    ):
        return "splice", operation.target_file
    if operation.kind in {"append", "price", "close"} and operation.text.strip():
        return "append", None
    return "single", None


def _disjoint(operations: list[MutationOperation]) -> bool:
    """Only bottom-up edits whose source line ranges cannot overlap."""
    previous = None
    for op in operations:
        start, text = op.target_start_line, op.old_text
        if start is None or start < 1 or not text:
            return False
        last = start + text.count("\n") - int(text.endswith("\n"))
        if previous is not None and last >= previous:
            return False
        previous = start
    return True


class MutationApplier:
    """Apply a plan to a supplied workspace without validation or publishing.

    This is deliberately the only operation replay implementation.  Both the
    isolated validator and approved executor receive the same applier instance.
    """

    def __init__(self, store: SidecarMutationStore | None = None) -> None:
        self._store = store or FilesystemSidecarMutationStore()

    def apply(
        self, workspace: str, plan: MutationPlan, config: LedgerConfig | None = None
    ) -> tuple[str, ...]:
        touched: dict[str, None] = {}
        for (kind, path), batch in groupby(plan.operations, _batch_key):
            ops = list(batch)
            if kind == "append":
                # append() already surrounds a block with one newline on each side.
                text = "\n\n".join(op.text.strip() for op in ops)
                touched[self._store.append(workspace, text, config)] = None
                continue
            # Ordered plans can refer to the output of earlier edits. Batch
            # only if the original file is sufficient to check every location.
            if kind == "splice" and path and len(ops) > 1 and _disjoint(ops):
                edits = [
                    (
                        op.target_start_line,
                        op.old_text or "",
                        "" if op.kind == "delete" else op.text,
                    )
                    for op in ops
                ]
                touched[self._store.splice(workspace, path, edits, config)] = None
                continue
            for operation in ops:
                touched[self._single(workspace, operation, config)] = None
        return tuple(touched)

    def _single(
        self, workspace: str, operation: MutationOperation, config: LedgerConfig | None
    ) -> str:
        if operation.kind in {"append", "close", "price"}:
            return self._store.append(workspace, operation.text, config)
        if operation.kind == "open":
            return self._store.open_directive(
                workspace, operation.account_name or "", operation.text, config
            )
        if operation.kind in {"replace", "delete"}:
            if not operation.target_file or operation.old_text is None:
                raise ValueError("Source edit is missing its precondition")
            if operation.kind == "delete":
                return self._store.delete(
                    workspace,
                    operation.target_file,
                    operation.old_text,
                    operation.target_start_line,
                    config,
                )
            return self._store.replace(
                workspace,
                operation.target_file,
                operation.old_text,
                operation.text,
                config,
                operation.target_start_line,
            )
        raise ValueError(f"Unsupported mutation operation: {operation.kind}")
