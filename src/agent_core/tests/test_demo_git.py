import os
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from agent_core.services.demo_git import DemoGitService
from agent_core.services.ledger import LedgerService
from agent_core.services.types import ApplyReceipt, PendingAction
from agent_core.services.workspace import RepoAuthFailedError, RepoUnreachableError


def test_demo_approval_is_local_and_isolated(tmp_path: Path):
    git = DemoGitService()
    one, two = "demo:" + "a" * 32, "demo:" + "b" * 32

    def head(url: str) -> bytes:
        origin = git.effective_repo_url(url, "")
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=origin)

    try:
        git.provision(one[5:])
        git.provision(two[5:])
        initial = head(one)
        assert initial == head(two)
        for url in ["demo:../seed", "/tmp", "https://example.invalid", "demo:"]:
            with pytest.raises(RepoAuthFailedError):
                git.effective_repo_url(url, "")
        with pytest.raises(RepoAuthFailedError):
            git.effective_repo_url(one, "invalid")
        path = str(tmp_path / "review")
        git.clone(path, one)
        ledger = LedgerService()
        txn = (
            '2026-11-30 * "Trip repayment" #trip\n'
            "  Assets:Bank  800 CNY\n  Assets:Receivable:Travel  -800 CNY"
        )
        proposal = ledger.prepare_commit(path, txn, "repayment")
        assert isinstance(proposal, PendingAction)
        assert head(one) == initial
        result = ledger.apply_pending_action(path, asdict(proposal), one, git)
        assert isinstance(result, ApplyReceipt)
        assert head(one) != initial == head(two)
        latest = tmp_path / "readback"
        git.clone(str(latest), one)
        assert any(
            "Trip repayment" in file.read_text()
            for file in (latest / "data/agent_inc").glob("*.beancount")
        )
        assert (latest / "data/history.beancount").read_bytes() == (
            Path(path) / "data/history.beancount"
        ).read_bytes()
        origin = Path(git.effective_repo_url(one, ""))
        assert not subprocess.check_output(["git", "remote"], cwd=origin)
        os.utime(origin / "HEAD", (0, 0))
        git.cleanup()
        assert not origin.exists()
        with pytest.raises(RepoUnreachableError):
            head(one)
        assert head(two) == initial
    finally:
        git.close()
    assert not git.root.exists()


def test_demo_tools_do_not_include_external_services(monkeypatch):
    from agent_core.agent import PersonalFinanceAgent

    monkeypatch.setenv("AGENT_MODE", "demo")
    names = {tool.name for tool in PersonalFinanceAgent().model_tools}
    assert not {"market_fetch_price", "attachment_read", "attachment_search"} & names
    assert {"ledger_query", "prepare_change_set"} <= names


def test_cache_sweep_does_not_interrupt_in_progress_clone(tmp_path: Path):
    from filelock import FileLock

    from agent_core.services.workspace import CachedWorkspaceManager

    git = DemoGitService()
    manager = CachedWorkspaceManager(git, ttl_seconds=3600)
    manager.CACHE_ROOT = str(tmp_path)
    try:
        directory = tmp_path / "cloning"
        directory.mkdir()
        with FileLock(str(directory) + ".lock"):
            manager.cleanup_expired()
            assert directory.exists()
        manager.cleanup_expired()
        assert not directory.exists()
    finally:
        manager.close()
        git.close()


def test_seeded_demo_approval_is_the_same_bound_native_candidate(tmp_path: Path):
    from agent_core.services.demo_git import prepare_example
    from agent_core.services.mutations.application import PendingActionApplicationService
    from agent_core.services.types import InvariantViolation

    git = DemoGitService()
    try:
        workspace_id = "c" * 32
        owner = "demo-owner"
        repo = "demo:" + workspace_id
        example = prepare_example(git, workspace_id, owner)
        action = example["pending_action"]
        assert isinstance(action, dict)
        assert action["action_type"] == "change_set"
        spec = action["execution_spec"]
        assert spec["runtime_binding"]["owner"] == owner
        assert spec["mutation_plan"]["output_digest"]
        assert action["display"]["items"][0]["kind"] == "transaction"
        path = str(tmp_path / "review")
        git.clone(path, repo)
        service = PendingActionApplicationService()
        from .runtime_fixtures import owner_proof

        proof = owner_proof(action, owner)
        rejected = service.apply_pending_action(
            path, action, repo, git, owner="other", approval_proof=proof
        )
        assert isinstance(rejected, InvariantViolation)
        receipt = service.apply_pending_action(
            path, action, repo, git, owner=owner, approval_proof=proof
        )
        assert isinstance(receipt, ApplyReceipt)
    finally:
        git.close()


def test_demo_template_has_fixed_local_writes_without_an_owner_grant(monkeypatch):
    from agent_core import main

    monkeypatch.setattr(main, "_demo", True)
    payload = main.LedgerPayload(entry_path="other.bean", sidecar_write_dir="other")
    config = main._ledger_config(payload)
    assert config.managed and config.entry_path == "data/main.beancount"
    assert config.sidecar_write_dir == "data/agent_inc"
