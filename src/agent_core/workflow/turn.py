"""Per-run host state. Only tool parameters are part of model schemas."""

from dataclasses import dataclass, field
from typing import Any

from agent_core.services.ledger_tools.service import LedgerSession
from agent_core.services.tool_ports import WorkflowToolDependencies
from agent_core.services.types import LedgerConfig


@dataclass
class Turn:
    workspace: str
    ports: WorkflowToolDependencies
    whitelist: list[str] | None = None
    ledger_config: LedgerConfig | None = None
    allowed_tools: frozenset[str] | None = None
    query: str = field(default="", repr=False)
    guide_head: str | None = None
    ledger: LedgerSession | None = field(default=None, repr=False)
    actions: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    guide_call: str | None = field(default=None, init=False)
    guide_change: dict[str, str] | None = field(default=None, init=False, repr=False)

    def require_tool(self, name: str) -> None:
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise ValueError("Tool unavailable for this turn")
