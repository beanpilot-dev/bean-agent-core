"""Shared snapshot operations. Hosts retain approval, authentication and transport."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, overload

from ..beancount import Beancount, LedgerServiceError
from ..ledger_calendar import context_day
from ..ledger_guide import read_guide
from ..queries import LedgerQueryService
from ..runtime_protocol import LedgerRead, RuntimeProtocolError
from ..types import LedgerConfig
from . import catalog
from .analysis import inventory, query
from .binding import checkout_revision
from .candidate import Proposal, evaluate
from .source import SourceIndex, included_sources


@dataclass(frozen=True)
class LedgerSession:
    workspace: str
    config: LedgerConfig
    head_sha: str
    branch: str
    scope: list[str] | None = None
    guide_access: bool = True
    git_env: dict[str, str] | None = None
    as_of: date = field(default_factory=context_day)

    @classmethod
    def from_checkout(
        cls,
        workspace: str,
        config: LedgerConfig | None,
        scope: list[str] | None,
        guide_access: bool,
    ) -> LedgerSession:
        head, branch = checkout_revision(workspace)
        return cls(workspace, config or LedgerConfig(), head, branch, scope, guide_access)

    @overload
    def invoke(
        self, name: Literal["prepare_change_set"], arguments: dict[str, Any]
    ) -> Proposal: ...

    @overload
    def invoke(self, name: LedgerRead, arguments: dict[str, Any]) -> dict[str, Any]: ...

    @overload
    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | Proposal: ...

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any] | Proposal:
        args = catalog.parse(name, arguments)
        expected = getattr(args, "expected_head_sha", None)
        if expected is not None and expected != self.head_sha:
            raise RuntimeProtocolError("CONCURRENT_REVISION", "Read the current revision again")
        try:
            result = self._dispatch(args)
            if isinstance(result, Proposal):
                return result
            response = {
                "status": "ok",
                "head_sha": self.head_sha,
                "branch": self.branch,
                **result,
            }
            catalog.require_bound(response)
            return response
        except RuntimeProtocolError:
            raise
        except (LedgerServiceError, ValueError, ArithmeticError, OSError, UnicodeError):
            raise RuntimeProtocolError("LEDGER_UNAVAILABLE", "Ledger check failed") from None

    def _dispatch(self, args: catalog.Arguments) -> dict[str, Any] | Proposal:
        workspace, config = self.workspace, self.config
        parsed = Beancount.parsed_ledger(workspace, config)
        if parsed.errors and not parsed.balance_errors_only:
            raise RuntimeProtocolError("LEDGER_INVALID", "Ledger preflight did not pass")
        raw = parsed.options.get("plugin_processing_mode") == "raw"
        if isinstance(args, catalog.Status):
            result: dict[str, Any] = {
                "preflight": {
                    "status": "UNCHECKED"
                    if raw
                    else "BALANCE_ERRORS"
                    if parsed.errors
                    else "CLEAN",
                    "error_count": len(parsed.errors),
                },
                "ledger": {
                    "entry_path": config.entry_path,
                    "sidecar_write_dir": config.sidecar_write_dir,
                    "sidecar_main_path": config.sidecar_main_path,
                    "included_file_count": len(included_sources(workspace, config)),
                    "operating_currencies": list(parsed.options.get("operating_currency", [])),
                    "account_types": parsed.account_types._asdict(),
                    "as_of": self.as_of.isoformat(),
                    "booking": str(parsed.options.get("booking_method", "")),
                    "processing_mode": "raw" if raw else "default",
                    "directive_kinds": list(catalog.KINDS),
                    "max_operations": catalog.MAX_OPERATIONS,
                    "max_argument_bytes": catalog.MAX_ARGUMENT_BYTES,
                },
            }
            # Other failures were rejected above. Raw mode bypasses assertion checks.
            if self.guide_access and not self.scope and not raw:
                guide = read_guide(
                    workspace, config, self.head_sha, include=args.include_guide, env=self.git_env
                )
                # Editable is a host decision used by private guide preflight.
                result["guide"] = {key: value for key, value in guide.items() if key != "editable"}
            return result
        if isinstance(args, catalog.Accounts):
            day = date.fromisoformat(args.as_of) if args.as_of else self.as_of
            found = LedgerQueryService.find_accounts(
                workspace,
                args.query,
                args.account_type or "",
                args.status,
                args.limit,
                self.scope,
                config,
                offset=args.offset,
                as_of=day,
            )
            if found.status != "SUCCESS":
                raise RuntimeProtocolError("INVALID_ARGUMENTS", "Invalid account search")
            return {
                "rows": found.candidates,
                "as_of": day.isoformat(),
                "offset": args.offset,
                "count": found.count,
                "total": found.total,
                "truncated": found.truncated,
            }
        if isinstance(args, catalog.Directives):
            return SourceIndex(workspace, config, self.scope).search(args)
        if isinstance(args, catalog.Detail):
            item = SourceIndex(workspace, config, self.scope).get(args.ref)
            return {"entry": item.detail()}
        if isinstance(args, catalog.Inventory):
            return inventory(parsed, args)
        if isinstance(args, catalog.Query):
            return query(parsed, workspace, args.bql)
        if isinstance(args, (catalog.Prepare, catalog.Simulate)):
            return evaluate(workspace, config, self.scope, args)
        raise RuntimeProtocolError("UNSUPPORTED_OPERATION", "Unknown ledger tool")
