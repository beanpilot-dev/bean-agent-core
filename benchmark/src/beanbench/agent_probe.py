"""Test-only entry point executed by the target interpreter, independent of the judge."""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import socket
import subprocess
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any


def identity(root: Path) -> dict:
    """Describe the actual child, refusing uncommitted benchmark targets."""

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    if git(
        "status", "--porcelain", "--untracked-files=all", "--", "src", "uv.lock", "pyproject.toml"
    ):
        raise RuntimeError("dirty agent source")
    versions = sorted((d.name, d.version) for d in importlib.metadata.distributions())
    return {
        "root": str(root.resolve()),
        "python": sys.executable,
        "revision": git("rev-parse", "HEAD"),
        "lock_sha256": hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest(),
        "packages_sha256": hashlib.sha256(json.dumps(versions).encode()).hexdigest(),
        "python_version": sys.version.split()[0],
    }


def install_observer(channel: socket.socket) -> None:
    """Each fixture serves one sequential conversation. Bind work to its context object."""
    from trial_metrics import install_http_meter

    from agent_core.services.approvals.contracts import PendingActionService, digest_payload
    from agent_core.services.chat_metrics import ChatWork, current_work
    from agent_core.services.mutations import batches
    from agent_core.services.prices import PriceService

    # No external quote can be evidence for a frozen historical fixture.
    def unavailable_quote(instrument: str):
        return PriceService._error("UNAVAILABLE", "No live quotes in the fixture.")

    PriceService.fetch_market_price = staticmethod(unavailable_quote)
    # Only the single-turn owner suite starts an authenticated private runtime.
    guide_path = (
        Path(os.environ["LOCAL_REPO_URL"]) / "data/agent_inc/LEDGER.md"
        if os.environ.get("LEDGER_RUNTIME_SECRET")
        else None
    )
    install_http_meter(current_work, guide_path=guide_path)
    coordinate = batches.coordinate_prepared_actions
    record = ChatWork.record

    # Only a paired run against a pre-runtime checkout has this class.
    if importlib.util.find_spec("agent_core.services.approvals.gateway") is not None:
        from agent_core.services.approvals.gateway import ToolExecutionGateway

        from agent_core.services.types import ToolApprovalRequired

        normalize = ToolExecutionGateway.normalize

        def observe_normalize(self, tool_name: str, result: Any):
            outcome = normalize(self, tool_name, result)
            work = current_work.get()
            if work is not None and (
                tool_name in {"ledger_open_account", "ledger_import_transactions"}
                or tool_name.startswith("ledger_prepare_")
            ):
                with work.lock:
                    work.preparation_results = getattr(work, "preparation_results", 0) + 1
            if work is not None and isinstance(outcome, ToolApprovalRequired):
                action = outcome.pending_action
                with work.lock:
                    if PendingActionService.verify_pending_action(action):
                        work.invalid = True
                    work.prepared = [*getattr(work, "prepared", []), digest_payload(action)]
            return outcome

        ToolExecutionGateway.normalize = observe_normalize

    def observe_coordinate(workspace: str, actions: list[dict], config=None):
        work = current_work.get()
        inputs = [digest_payload(action) for action in actions]
        group = coordinate(workspace, actions, config)
        if work is not None:
            with work.lock:
                if Counter(inputs) != Counter(getattr(work, "prepared", [])):
                    work.invalid = True
                work.coordinated = [digest_payload(action) for action in group]
                work.inputs = inputs
        return group

    def observe_work(self, run_id: str, outcome: str) -> None:
        record(self, run_id, outcome)
        prepared = getattr(self, "prepared", [])
        coordinated = getattr(self, "coordinated", None)
        valid = not getattr(self, "invalid", False)
        if coordinated is None:
            valid &= len(prepared) <= 1
        else:
            valid &= Counter(self.inputs) == Counter(prepared)
        channel.send(
            json.dumps(
                {
                    "run_id": run_id,
                    "outcome": outcome,
                    "valid": valid,
                    "approvals": prepared if coordinated is None else coordinated,
                    "metrics": {
                        "provider_limit": getattr(self, "provider_limit", False),
                        "provider_attempts": getattr(self, "attempts", []),
                        "model_rounds": self.model_rounds,
                        "repeated_read_rounds": getattr(self, "repeated_read_rounds", None),
                        "tool_results": self.tool_results,
                        "preparation_results": getattr(self, "preparation_results", 0),
                        "prepared_actions": len(prepared),
                        "tool_result_bytes": self.tool_result_bytes,
                        "parse_count": self.parse_count,
                        "model_ms": self.model_ns // 1_000_000,
                        "parse_ms": self.parse_ns // 1_000_000,
                        "worker_wait_ms": self.worker_wait_ns // 1_000_000,
                    },
                }
            ).encode()
        )

    batches.coordinate_prepared_actions = observe_coordinate
    ChatWork.record = observe_work

    # Legacy targets in paired trials use the gateway and batch hooks above.
    # Current targets bind one immutable candidate to the hosted chat snapshot.
    if importlib.util.find_spec("agent_core.services.ledger_tools") is not None:
        from pydantic_ai import ApprovalRequired

        from agent_core.services.ledger_tools.service import LedgerSession
        from agent_core.services.operations import chat
        from agent_core.workflow import tools

        prepare = tools.prepared
        bind = chat.bind_hosted_preview
        invoke = LedgerSession.invoke

        def observe_invoke(self, name, arguments):
            work = current_work.get()
            if work is not None and name == "prepare_change_set":
                with work.lock:
                    work.preparation_results = getattr(work, "preparation_results", 0) + 1
            return invoke(self, name, arguments)

        def observe_prepare(ctx, proposal, head):
            try:
                return prepare(ctx, proposal, head)
            except ApprovalRequired:
                work = current_work.get()
                action = ctx.deps.actions[ctx.tool_call_id]
                if work is not None:
                    with work.lock:
                        if (
                            PendingActionService.verify_pending_action(action)
                            or action["execution_spec"]["mutation_plan"] != proposal.plan.to_spec()
                            or action["display"]["diff"] != proposal.diff
                            or action["display"]["items"] != proposal.items
                            or action["display"]["impact"] != proposal.changes
                            or action["validation"] != proposal.validation
                        ):
                            work.invalid = True
                        work.prepared = [*getattr(work, "prepared", []), digest_payload(action)]
                raise

        def observe_bind(action, binding):
            submitted = digest_payload(action)
            result = bind(action, binding)
            work = current_work.get()
            if work is not None:
                with work.lock:
                    if (
                        PendingActionService.verify_pending_action(result)
                        or submitted != digest_payload(action)
                        or result["execution_spec"]
                        != {**action["execution_spec"], "runtime_binding": binding}
                        or result["display"] != action["display"]
                        or result["validation"] != action["validation"]
                        or getattr(work, "coordinated", None) is not None
                    ):
                        work.invalid = True
                    work.inputs = [submitted]
                    work.coordinated = [digest_payload(result)]
            return result

        LedgerSession.invoke = observe_invoke
        tools.prepared = observe_prepare
        chat.bind_hosted_preview = observe_bind


def main() -> None:
    import dotenv
    import uvicorn

    # Even old releases unconditionally loading .env.local with override=True
    # must never read developer configuration inside the isolated child.
    dotenv.load_dotenv = lambda *args, **kwargs: False
    source = Path(sys.argv[1]) / "src"
    sys.path.insert(0, str(source))
    channel = socket.socket(fileno=int(sys.argv[2]))
    listener = socket.socket(fileno=int(sys.argv[3]))
    sys.path.append(str(Path(__file__).parent))
    install_observer(channel)
    from agent_core import main as agent
    from agent_core.services import ledger_paths
    from agent_core.services.mutations import sidecar

    class FixtureDate(date):
        @classmethod
        def today(cls) -> date:
            return datetime.fromisoformat(sys.argv[4]).date()

    if importlib.util.find_spec("agent_core.services.ledger_calendar") is not None:
        from agent_core.services import ledger_calendar

        ledger_calendar.utc_today = FixtureDate.today
    else:
        # Older checkouts in paired trials sourced preflight dates directly.
        from agent_core.services import inspection

        inspection.date = FixtureDate
    ledger_paths.date = sidecar.date = FixtureDate
    agent._cache_manager.CACHE_ROOT = os.path.join(os.environ["HOME"], "cache")
    if Path(agent.__file__).resolve() != source / "agent_core/main.py":
        raise RuntimeError("unexpected source root")
    hello = {"ready": True}
    if sys.argv[5] == "paired":
        hello["identity"] = identity(source.parent)
    channel.send(json.dumps(hello).encode())
    server = uvicorn.Server(uvicorn.Config(agent.app, log_level="warning"))
    server.run(sockets=[listener])


if __name__ == "__main__":
    if sys.argv[1] == "identity":
        root = Path(sys.argv[2])
        sys.path.insert(0, str(root / "src"))
        print(json.dumps(identity(root)))
    else:
        main()
