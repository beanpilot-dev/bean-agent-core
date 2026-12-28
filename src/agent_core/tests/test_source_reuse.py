"""Structural regression checks: count file work, not machine-specific milliseconds."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_core.services import transaction_index
from agent_core.services.beancount import Beancount
from agent_core.services.ledger_paths import sidecar_target_file
from agent_core.services.ledger_tools import source
from agent_core.services.ledger_tools.catalog import Directives
from agent_core.services.ledger_tools.source import SourceIndex, included_sources
from agent_core.services.mutations import sidecar
from agent_core.services.mutations.applier import MutationApplier
from agent_core.services.mutations.plans import MutationOperation, MutationPlan
from agent_core.services.transaction_index import TransactionIndex
from agent_core.services.types import LedgerConfig

_CFG = LedgerConfig()
_BLOCK = '2026-03-01 * "消费"\n  Assets:Cash  -1 CNY\n  Expenses:Food:Dining  1 CNY\n'


def test_one_split_and_one_source_parse_per_file_across_lookups(ledger_workspace: Path) -> None:
    workspace = str(ledger_workspace)
    path = ledger_workspace / sidecar_target_file()
    path.write_bytes(((_BLOCK + "\n") * 180).replace("\n", "\r\n").encode())
    count = len(included_sources(workspace, _CFG))
    splits: list[int] = []

    class File(bytes):
        def splitlines(self, keepends=False):
            splits.append(len(self))
            return super().splitlines(keepends=keepends)

    def lookup(offset: int):
        index = TransactionIndex.build(workspace)
        page = SourceIndex(workspace, _CFG).search(
            Directives(offset=offset, limit=1, kind="transaction")
        )
        return index, page

    def read(root: str, rel: str):
        return File((Path(root) / rel).read_bytes())

    with (
        patch.object(transaction_index, "_source_bytes", read),
        patch.object(source.parser, "parse_string", wraps=source.parser.parse_string) as parse,
        ThreadPoolExecutor(4) as pool,
    ):
        results = list(pool.map(lookup, [0, 1, 2, 179]))
        assert parse.call_count == count
        assert len(splits) == 2  # files containing transactions
    index = results[0][0]
    assert all(idx is index and page["total"] == 181 for idx, page in results)
    assert len({page["rows"][0]["ref"] for _, page in results}) == 4
    first, last = index.transactions[1], index.transactions[-1]
    assert first.directive.endswith("\r\n") and first.directive == last.directive
    assert first.transaction_ref != last.transaction_ref
    assert index.resolve(last.transaction_ref) == ("OK", last)
    assert TransactionIndex([last]).resolve(last.transaction_ref) == ("OK", last)
    assert (
        TransactionIndex([first, first]).resolve(first.transaction_ref)[0]
        == "AMBIGUOUS_TRANSACTION_REF"
    )
    assert index.resolve(replace(last, start_line=2).transaction_ref)[0] == "STALE_TRANSACTION_REF"
    # No view may mutate cached facts.
    expected = first.detail()
    first.facts.clear()
    assert first.detail() == expected
    path.write_text(_BLOCK.replace("消费", "改"))
    changed = TransactionIndex.build(workspace)
    assert (
        changed is not index
        and changed.resolve(first.transaction_ref)[0] == "STALE_TRANSACTION_REF"
    )
    assert SourceIndex(workspace, _CFG).search(Directives(kind="transaction"))["total"] == 2


def _apply(root: Path, *ops: MutationOperation):
    return MutationApplier().apply(str(root), MutationPlan(ops, "changes", "retry"), _CFG)


@pytest.mark.parametrize("eol", ["\n", "\r\n"])
def test_one_splice_and_one_append_match_ordered_replay(ledger_workspace: Path, eol: str) -> None:
    target = sidecar_target_file()
    path = ledger_workspace / target
    text = _BLOCK.replace("\n", eol)
    original = ((text + eol) * 119 + text.rstrip()).encode()
    path.write_bytes(original)
    ops = [
        MutationOperation(
            kind="delete" if i % 3 == 0 else "replace",
            target_file=target,
            target_start_line=1 + i * 4,
            old_text=text if i < 119 else text.rstrip(),
            text=_BLOCK.replace("消费", "新"),
        )
        for i in reversed(range(120))
    ]
    ops.extend(MutationOperation(kind="append", text="  " + _BLOCK + "\n") for _ in range(8))
    for op in ops:
        _apply(ledger_workspace, op)
    ordered = path.read_bytes()
    path.write_bytes(original)
    with (
        patch.object(sidecar, "splice", wraps=sidecar.splice) as splice,
        patch.object(sidecar, "append", wraps=sidecar.append) as append,
    ):
        assert _apply(ledger_workspace, *ops) == (target,)
        assert splice.call_count == append.call_count == 1
        assert path.read_bytes() == ordered


def test_disjoint_splice_checks_all_old_bytes_before_any_write(ledger_workspace: Path) -> None:
    target = sidecar_target_file()
    path = ledger_workspace / target
    original = (_BLOCK * 2).encode()
    path.write_bytes(original)
    last = MutationOperation(
        kind="delete", old_text=_BLOCK, target_start_line=4, target_file=target
    )
    stale = replace(last, target_start_line=1, old_text=_BLOCK.replace("消费", "不同"))
    with pytest.raises(ValueError, match="precondition"):
        _apply(ledger_workspace, last, stale)
    assert path.read_bytes() == original
    # A legacy plan can intentionally address the result of an earlier edit.
    update = replace(last, kind="replace", text=_BLOCK.replace("消费", "新"))
    delete = replace(last, old_text=update.text)
    _apply(ledger_workspace, update, delete)
    assert path.read_bytes() == _BLOCK.encode()
    Beancount.invalidate_workspace(str(ledger_workspace))
