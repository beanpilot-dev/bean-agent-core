"""PreflightService — deterministic ledger validation before LLM invocation.

Runs fail-fast checks: is the sidecar configured? Does the ledger parse
cleanly? What accounts exist? These run BEFORE the conversation agent is
invoked, saving LLM token costs when setup is incomplete or the repo
is unreachable.
"""

import logging
from collections import defaultdict
from datetime import date
from pathlib import Path

from beancount.core import data

from .beancount import Beancount
from .inspection import check_sidecar_include, preflight_report
from .queries import LedgerQueryService
from .types import DEFAULT_LEDGER_CONFIG, LedgerConfig, PreflightResult

logger = logging.getLogger(__name__)


class PreflightError(Exception):
    """Unrecoverable preflight failure."""


class SetupRequiredError(PreflightError):
    """Sidecar include directive is missing from main.beancount."""


class BeancountSyntaxError(PreflightError):
    """bean-check failed — ledger contains syntax errors."""


class PreflightService:
    """Fail-fast deterministic ledger validation."""

    @staticmethod
    def validate(
        workspace: str, ledger_config: LedgerConfig | None = None, *, as_of: date | None = None,
        include_context: bool = True,
    ) -> PreflightResult:
        """Run full preflight: sidecar check + bean-check + account listing.

        Returns PreflightResult. Raises SetupRequiredError if sidecar
        include is missing — this is a hard block, not a soft warning.
        """
        config = ledger_config or DEFAULT_LEDGER_CONFIG
        report = preflight_report(
            workspace, config, as_of=as_of, include_context=include_context
        )
        if report.status == "SETUP_REQUIRED":
            msg = f"Sidecar include directive is missing from {config.entry_path}."
            raise SetupRequiredError(msg)

        return report

    @staticmethod
    def check_setup(workspace: str, ledger_config: LedgerConfig | None = None) -> bool:
        """Return True if the sidecar include directive is present."""
        return check_sidecar_include(workspace, ledger_config)

    @staticmethod
    def list_accounts(workspace: str, ledger_config: LedgerConfig | None = None) -> list[str]:
        """Return all account names from the ledger."""
        return LedgerQueryService.get_accounts(workspace, ledger_config)

    @staticmethod
    def get_raw_open_directives(
        workspace: str, ledger_config: LedgerConfig | None = None
    ) -> list[str]:
        """Return original Open lines strictly from the parsed include graph."""
        parsed = Beancount.parsed_ledger(workspace, ledger_config)
        lines_by_file: dict[Path, set[int]] = defaultdict(set)
        root = Path(workspace).resolve()
        for entry in parsed.entries:
            if isinstance(entry, data.Open):
                path = parsed.source_path(workspace, entry.meta["filename"]).resolve()
                if path.is_relative_to(root):
                    lines_by_file[path].add(entry.meta["lineno"])
        directives: list[str] = []
        for path, lines in sorted(lines_by_file.items()):
            with path.open(encoding="utf-8") as handle:
                directives.extend(
                    line.strip() for number, line in enumerate(handle, 1) if number in lines
                )
        return directives
