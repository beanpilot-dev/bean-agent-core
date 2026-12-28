"""Approved mutation replay, final validation, formatting, and publication."""

import os
import subprocess
from typing import Any, Protocol

from ..beancount import Beancount, LedgerFormatError, _cfg, _repo_path
from ..ledger_paths import loaded_sources_cover
from ..timing import stage_timer
from ..types import LedgerConfig
from .applier import MutationApplier
from .facts import semantic_facts_hold
from .persistence import SidecarMutationStore
from .plans import FilePrecondition, MutationPlan, output_digest
from .publisher import RepositoryPublisher
from .sidecar import FilesystemSidecarMutationStore
from .targets import potential_write_targets, sealed_write_set_matches
from .validator import BeancountLedgerValidator, LedgerValidator


class LedgerFormatter(Protocol):
    """Narrow formatter dependency used only by approved execution."""

    def format(self, workspace: str, path: str) -> None: ...


class BeancountLedgerFormatter:
    """Production adapter for the narrow formatting port."""

    def format(self, workspace: str, path: str) -> None:
        Beancount.bean_format(workspace, path)


class MutationExecutor:
    """Execute a sealed plan after fresh precondition checks.

    This component owns the active-workspace transaction boundary.  Its
    publisher is supplied only at the final publishing step; the applier and
    validator paths never receive a repository publishing capability.
    """

    def __init__(
        self,
        applier: MutationApplier | None = None,
        ledger_validator: LedgerValidator | None = None,
        formatter: LedgerFormatter | None = None,
        store: SidecarMutationStore | None = None,
    ) -> None:
        self._store = store or FilesystemSidecarMutationStore()
        self._applier = applier or MutationApplier(self._store)
        self._ledger_validator = ledger_validator or BeancountLedgerValidator()
        self._formatter = formatter or BeancountLedgerFormatter()

    def apply_and_publish(
        self,
        workspace: str,
        plan: MutationPlan,
        repo_url: str,
        git_service: RepositoryPublisher,
        github_token: str | None = None,
        config: LedgerConfig | None = None,
    ) -> tuple[tuple[str, ...], dict[str, Any], str]:
        resolved = _cfg(config)
        # Direct coordinator callers may execute an unsealed plan in tests or
        # internal workflows. Once preconditions exist, however, replay must
        # never derive a different target set from the one that was sealed.
        if plan.preconditions and not sealed_write_set_matches(plan, resolved):
            return (), {}, "MUTATION_PLAN_WRITE_SET_MISMATCH"
        write_targets = potential_write_targets(plan, resolved)
        originals = self._store.snapshot(workspace, write_targets, resolved)
        try:
            with stage_timer("mutation_preconditions"):
                preconditions_ok = self.preconditions_hold(workspace, plan, resolved, self._store)
            if not preconditions_ok:
                return (), {}, "MUTATION_PRECONDITION_FAILED"
            with stage_timer("mutation_replay"):
                touched = self._applier.apply(workspace, plan, config)
            with stage_timer("replay_validation"):
                clean, output = self._ledger_validator.check(workspace, config)
            if not clean:
                self._store.restore(workspace, originals, resolved)
                return touched, {}, output or "LEDGER_INVALID"
            applied = self._store.snapshot(workspace, tuple(originals.files), resolved)
            changed_paths = tuple(
                path
                for path, original in originals.files.items()
                if applied.files[path] != original
            )
            if not changed_paths:
                return (
                    touched,
                    {
                        "ok": False,
                        "error": "No validated ledger changes to publish",
                        "push": None,
                    },
                    "",
                )
            try:
                with stage_timer("format"):
                    for rel_path in changed_paths:
                        self._formatter.format(workspace, _repo_path(workspace, rel_path))
            except LedgerFormatError:
                self._store.restore(workspace, originals, resolved)
                return touched, {}, "LEDGER_FORMAT_FAILED"
            # Formatting can rewrite files. Validate any changed bytes before Git sees them.
            formatted = self._store.snapshot(workspace, tuple(originals.files), resolved)
            if formatted.files != applied.files:
                Beancount.invalidate_workspace(workspace)
                with stage_timer("final_validation"):
                    clean, output = self._ledger_validator.check(workspace, config)
                if not clean:
                    self._store.restore(workspace, originals, resolved)
                    return touched, {}, output or "LEDGER_INVALID"
            if plan.output_digest and (
                output_digest(formatted.files) != plan.output_digest
                or not loaded_sources_cover(
                    workspace, Beancount.parsed_ledger(workspace, resolved), write_targets
                )
            ):
                self._store.restore(workspace, originals, resolved)
                return touched, {}, "MUTATION_PRECONDITION_FAILED"
            # Include an aggregator added with a new month. A formatter can
            # also restore a file to its exact original bytes.
            changed_paths = tuple(
                path for path, old in originals.files.items() if formatted.files[path] != old
            )
            if not changed_paths:
                return (), {}, "MUTATION_PRECONDITION_FAILED"
            with stage_timer("commit_and_publish"):
                git = git_service.commit_and_push(
                    workspace, plan.commit_message, repo_url, github_token, changed_paths
                )
            if not git.get("ok"):
                self._store.restore(workspace, originals, resolved)
                self._reset_index(workspace, tuple(originals.files))
            return changed_paths, git, ""
        except Exception:
            self._store.restore(workspace, originals, resolved)
            self._reset_index(workspace, tuple(originals.files))
            raise

    @staticmethod
    def _reset_index(workspace: str, paths: tuple[str, ...]) -> None:
        subprocess.run(
            ["git", "--literal-pathspecs", "reset", "--", *paths],
            cwd=workspace,
            env={"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
            capture_output=True,
            check=False,
        )

    @staticmethod
    def preconditions_hold(
        workspace: str,
        plan: MutationPlan,
        config: LedgerConfig | None = None,
        store: SidecarMutationStore | None = None,
    ) -> bool:
        active_store = store or FilesystemSidecarMutationStore()
        originals = active_store.snapshot(
            workspace,
            [condition.path for condition in plan.preconditions],
            config,
        )
        files_hold = all(
            FilePrecondition.from_content(condition.path, originals.files[condition.path]).digest
            == condition.digest
            for condition in plan.preconditions
        )
        return files_hold and (
            not plan.semantic_facts or semantic_facts_hold(workspace, plan.semantic_facts, config)
        )
