"""Isolated BeanQuery interpreter. Only the host writes to its private input pipe."""

import copy
import csv
import gc
import io
import json
import pickle
import resource
import signal
import sys
from decimal import localcontext
from typing import Any

import beanquery
from beanquery.parser import ast
from beanquery.query_render import render_csv
from beanquery.sources.beancount import PostingsTable

MAX_ROWS = 4096
MAX_BYTES = 512 * 1024
MAX_MEMORY = 448 * 1024 * 1024
CPU_SECONDS = 2


class OutputLimitError(Exception):
    pass


class BoundedCSV(io.StringIO):
    remaining = MAX_BYTES

    def write(self, value: str, /) -> int:
        self.remaining -= len(value.encode())
        if self.remaining < 0:
            raise OutputLimitError
        return super().write(value)


def evaluate(entries: tuple[Any, ...], options: dict[str, Any], bql: str) -> bytes:
    statement = beanquery.parser.parse(bql)
    # Execute the inspected AST, never a shell command or an unchecked suffix.
    suffix = bql[statement.parseinfo.endpos :].strip()
    if not isinstance(statement, (ast.Select, ast.Journal, ast.Balances)) or suffix not in (
        "",
        ";",
    ):
        return b'{"error":"statement"}'

    # Each execution gets a new connection, list, options and display context.
    # The booked directives in this single-snapshot worker are read-only.
    options = copy.deepcopy(options)
    connection = beanquery.connect("beancount:", entries=list(entries), errors=[], options=options)
    try:
        cursor = connection.execute(statement)
        # BeanQuery 0.2 materializes its internal rows during execute. The OS
        # limits cover that phase, before the renderer sees a single value.
        if cursor.rowcount > MAX_ROWS:
            raise OutputLimitError
        # A map cannot represent duplicate labels. The special __proto__ key is
        # also unsafe to pass through Javascript object construction.
        columns = cursor.description
        if columns is None:
            return b'{"error":"query"}'
        names = [col.name for col in columns]
        if len(set(names)) != len(names) or "__proto__" in names:
            return b'{"error":"columns"}'
        strings = {col.name for col in columns if col.datatype is str}
        output = BoundedCSV(newline="")
        render_csv(columns, cursor.fetchall(), options["dcontext"], output)
        output.seek(0)
        # Column names repeated per row and JSON escaping can expand compact CSV.
        # Limit each encoded row before adding it to the response.
        rows = bytearray(b'{"rows":[')
        for index, row in enumerate(csv.DictReader(output)):
            values = {
                name: value if name in strings else value.strip() for name, value in row.items()
            }
            if index:
                rows.extend(b",")
            rows.extend(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode())
            if len(rows) > MAX_BYTES:
                raise OutputLimitError
        rows.extend(b"]}")
        return bytes(rows)
    finally:
        PostingsTable.balance.cache_clear()
        connection.close()


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY, MAX_MEMORY))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    csv.field_size_limit(MAX_BYTES)
    # Expiry terminates the process even while native code is running.
    signal.signal(signal.SIGPROF, signal.SIG_DFL)
    source = sys.stdin.buffer
    if source.read(1) != b"S":
        return
    signal.setitimer(signal.ITIMER_PROF, CPU_SECONDS)
    # Only Core writes this pipe from its own in-memory directives. No
    # filesystem or client-supplied pickle is accepted. Keep the CPU timer
    # running through load and the first result, including garbage collection.
    gc.disable()
    options, count = pickle.load(source)
    entries = []
    while len(entries) < count:
        entries.extend(pickle.load(source))
    snapshot = tuple(entries)
    del entries
    gc.freeze()
    gc.enable()
    first = True
    while source.read(1) == b"Q":
        if not first:
            signal.setitimer(signal.ITIMER_PROF, CPU_SECONDS)
        first = False
        try:
            with localcontext():
                result = evaluate(snapshot, options, pickle.load(source))
        except OutputLimitError:
            result = b'{"error":"limit"}'
        except MemoryError:
            return
        except Exception:
            result = b'{"error":"query"}'
        gc.collect()
        signal.setitimer(signal.ITIMER_PROF, 0)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        sys.stdout.buffer.write(str(rss).encode() + b" " + result + b"\n")
        sys.stdout.buffer.flush()
        del result


if __name__ == "__main__":
    main()
