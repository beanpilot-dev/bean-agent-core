"""Run-local activity events. The event boundary accepts no model or tool content."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Literal

ActivityVisibility = Literal["internal", "timeline", "details"]
StepState = Literal["started", "completed", "failed"]

# Tool names may be supplied by the model. Only public product names can reach
# either the timeline or observability. Unknown names get a generic event.
_TOOL_ACTORS = {
    "ledger_find_accounts": "agent",
    "ledger_account_balance": "analyst",
    "ledger_get_transaction": "agent",
    "ledger_find_transactions": "agent",
    "ledger_query": "analyst",
    "ledger_calculate_balance_adjustment": "analyst",
    "market_fetch_price": "analyst",
    "ledger_import_transactions": "agent",
    "ledger_open_account": "bookkeeper",
    "ledger_prepare_account_close": "agent",
    "ledger_prepare_change_set": "agent",
    "ledger_prepare_transaction_update": "agent",
    "ledger_prepare_transaction_delete": "agent",
    "ledger_prepare_price": "analyst",
    "ledger_prepare_balance_reconciliation": "analyst",
    "ledger_prepare_balance_update": "analyst",
    "attachment_read": "importer",
    "attachment_search": "importer",
    "run_code": "agent",
}
_TEXT = {
    "node": {
        "started": "Workflow step started",
        "completed": "Workflow step completed",
        "failed": "Workflow step failed",
    },
    "tool": {
        "started": "Tool started",
        "completed": "Tool completed",
        "failed": "Tool failed",
    },
    "attachment_read": {
        "started": "Reading attachment",
        "completed": "Finished reading attachment",
        "failed": "Failed to read attachment",
    },
    "attachment_search": {
        "started": "Searching attachment",
        "completed": "Finished searching attachment",
        "failed": "Failed to search attachment",
    },
}
_NUMERIC_KEYS = {"duration_ms", "task_count", "tool_count", "sequence", "count"}
_TOKEN = re.compile(r"[a-z][a-z_0-9.-]{0,79}")
_SAFE_LABELS = {
    "Starting the agent run",
    "Preparing the ledger workspace",
    "Ledger workspace is ready",
    "Checking ledger setup",
    "Ledger validation failed",
    "Balance checkpoint failed. Only checkpoint repair is available.",
    "Ledger setup passed validation",
    "Waiting for your confirmation",
    "Agent run completed",
    "Ledger setup needs attention",
    "Agent run failed",
    "Could not prepare the ledger workspace",
    "Preparing a response",
    "Running the agent loop",
    "Preview ready",
    "Agent loop completed",
    "Ledger tools completed",
    "Agent workflow failed",
} | {text for states in _TEXT.values() for text in states.values()}
_SAFE_DETAILS = {"Setup is incomplete", "Workspace cache is busy"}


def public_tool_name(name: str) -> str:
    return name if name in _TOOL_ACTORS else "unknown"


def _token(value: str) -> str:
    return value if _TOKEN.fullmatch(value) else "unknown"


def _counts(args: dict[str, Any]) -> dict[str, int | float]:
    return {
        key: round(value, 3)
        for key, value in args.items()
        if key in _NUMERIC_KEYS
        and type(value) in (int, float)
        and 0 <= value < 2**53
        and math.isfinite(value)
    }


@dataclass
class ActivityEmitter:
    """Build ordered activity SSE chunks for a single run."""

    run_id: str
    sequence: int = 0

    def emit(
        self,
        *,
        category: str,
        state: str,
        phase: str,
        actor: str,
        visibility: ActivityVisibility = "internal",
        display_key: str | None = None,
        display_args: dict[str, Any] | None = None,
        fallback_text: str | None = None,
        safe_detail_summary: str | None = None,
        task_id: str | None = None,
        event_key: str | None = None,
    ) -> dict[str, Any]:
        """Emit host-owned labels and counts. Use tool()/node() for SDK events."""
        self.sequence += 1
        key = _token(event_key or f"{phase}.{category}.{state}").replace(".", "_")
        chunk: dict[str, Any] = {
            "type": "activity",
            "event_id": f"{key}_{self.sequence}",
            "run_id": self.run_id,
            "sequence": self.sequence,
            "category": _token(category),
            "state": _token(state),
            "phase": _token(phase),
            "actor": _token(actor),
            "visibility": visibility if visibility in {"timeline", "details"} else "internal",
            "display_key": _token(display_key or f"agent.activity.{phase}.{state}"),
            "display_args": _counts(display_args or {}),
            "fallback_text": _label(fallback_text),
            "safe_detail_summary": (
                safe_detail_summary if safe_detail_summary in _SAFE_DETAILS else None
            ),
        }
        if task_id:
            chunk["task_id"] = _token(task_id)
        return chunk

    def tool(self, name: str, state: StepState) -> dict[str, Any]:
        return self._step("tool", public_tool_name(name), state)

    def node(self, name: str, state: StepState) -> dict[str, Any]:
        return self._step("node", name if name in {"agent", "tools"} else "unknown", state)

    def _step(self, kind: str, name: str, state: StepState) -> dict[str, Any]:
        return self.emit(
            category=kind,
            state=state,
            phase="execution",
            actor=_TOOL_ACTORS.get(name, "agent"),
            visibility="timeline" if state == "failed" else "details",
            display_key=f"agent.{kind}.{name}.{state}",
            fallback_text=_TEXT.get(name, _TEXT[kind])[state],
            task_id=f"{kind}_{name}",
            event_key=f"{kind}.{name}.{state}",
        )


def _label(value: str | None) -> str | None:
    if value is None:
        return None
    text = " ".join(value.split())
    return text if text in _SAFE_LABELS else None
