"""Read-only BeanQuery adapter over an already validated Beancount snapshot."""

import csv
import io
from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
from typing import Any

import beanquery
from beancount.core import data, inventory
from beanquery.parser import ast
from beanquery.query_env import ColumnsRegistry
from beanquery.query_render import render_csv
from beanquery.sources.beancount import PostingsTable


def query_rows(
    entries: Sequence[data.Directive], options: Mapping[str, Any], bql: str
) -> tuple[list[dict[str, str]], str | None]:
    try:
        statement = beanquery.parser.parse(bql)
        # BeanQuery 0.2 may parse only the prefix before a semicolon. Execute
        # the inspected AST directly, never a command string or a shell script.
        suffix = bql[statement.parseinfo.endpos :].strip()
        readonly = isinstance(statement, (ast.Select, ast.Journal, ast.Balances))
        if not readonly or suffix not in ("", ";"):
            return [], "Expected a single SELECT, JOURNAL or BALANCES statement"

        # Quantization can add commodity contexts. Keep those and any temporary
        # entry-list changes from OPEN/CLOSE/CLEAR local to this query.
        local = dict(options)
        local["dcontext"] = deepcopy(options["dcontext"])
        connection = beanquery.connect(
            "beancount:", entries=list(entries), errors=[], options=local
        )
        # BeanQuery 0.2's global one-row cache prevents double accumulation
        # of a repeated balance column. Parallel queries could evict each
        # other's rows. Give this connection its own copy of the accessor.
        postings = connection.tables[None]
        if not isinstance(postings, PostingsTable):
            return [], "BQL query failed"
        postings.columns = ColumnsRegistry(postings.columns)
        balance = lru_cache(maxsize=1)(PostingsTable.balance.__wrapped__)
        postings.columns.register(inventory.Inventory)(balance)
        try:
            cursor = connection.execute(statement)
            output = io.StringIO(newline="")
            render_csv(cursor.description, cursor.fetchall(), local["dcontext"], output)
            output.seek(0)
            return [
                {name: value.strip() for name, value in row.items()}
                for row in csv.DictReader(output)
            ], None
        finally:
            balance.cache_clear()
            connection.close()
    except Exception:
        # Parser, compiler and evaluation errors can quote the query or ledger.
        return [], "BQL query failed"
