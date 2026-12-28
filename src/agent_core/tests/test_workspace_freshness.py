"""Behavioral checks for bounded snapshots and asynchronous refresh publication."""

from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from agent_core.services.workspace import CachedWorkspaceManager, GitServiceError, LocalGitService


def manager_for(tmp_path, bare_ledger_repo, monkeypatch, freshness=30):
    git = LocalGitService(str(bare_ledger_repo))
    manager = CachedWorkspaceManager(git, ttl_seconds=-1, read_freshness_seconds=freshness)
    monkeypatch.setattr(manager, "CACHE_ROOT", str(tmp_path / "cache"))
    manager.acquire("owner", "ignored")
    return manager


def test_recent_snapshot_does_not_wait_for_background_network(
    tmp_path, bare_ledger_repo, monkeypatch
):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    entered, release = Event(), Event()
    original = manager._refresh

    def slow_refresh(*args):
        entered.set()
        assert release.wait(5)
        original(*args)

    monkeypatch.setattr(manager, "_refresh", slow_refresh)
    try:
        manager.acquire_and_copy(
            "owner", "ignored", None, str(tmp_path / "first"), read_recent=True
        )
        assert entered.wait(2)
        manager.acquire_and_copy(
            "owner", "ignored", None, str(tmp_path / "second"), read_recent=True
        )
        assert (tmp_path / "second" / "data" / "main.beancount").exists()
    finally:
        release.set()
        manager.close()


def test_deadline_not_extended_by_snapshot_reads(tmp_path, bare_ledger_repo, monkeypatch):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    key = manager._cache_key("owner", str(bare_ledger_repo))
    observed = manager._state(key)["observed_at"]
    monkeypatch.setattr(manager, "_schedule_refresh", lambda *args: None)
    refresh = Mock(wraps=manager._refresh)
    monkeypatch.setattr(manager, "_refresh", refresh)
    monkeypatch.setattr("agent_core.services.workspace.time.time", lambda: observed + 20)
    manager.acquire_and_copy("owner", "ignored", None, str(tmp_path / "recent"), read_recent=True)
    assert manager._state(key)["observed_at"] == observed
    refresh.assert_not_called()
    monkeypatch.setattr("agent_core.services.workspace.time.time", lambda: observed + 31)
    manager.acquire_and_copy("owner", "ignored", None, str(tmp_path / "expired"), read_recent=True)
    refresh.assert_called_once()
    manager.close()


def test_invalidation_discards_old_background_candidate(tmp_path, bare_ledger_repo, monkeypatch):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    key = manager._cache_key("owner", str(bare_ledger_repo))
    entered, release = Event(), Event()
    original = manager._refresh

    def slow_refresh(*args):
        entered.set()
        assert release.wait(5)
        original(*args)

    monkeypatch.setattr(manager, "_refresh", slow_refresh)
    try:
        manager.acquire_and_copy(
            "owner", "ignored", None, str(tmp_path / "snapshot"), read_recent=True
        )
        assert entered.wait(2)
        manager.invalidate("owner", "ignored")
        generation = manager._state(key)["generation"]
    finally:
        release.set()
        manager.close()
    assert manager._state(key) == {"generation": generation, "observed_at": None}


def test_write_acquisition_never_reuses_recent_refresh(tmp_path, bare_ledger_repo, monkeypatch):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    refresh = Mock(wraps=manager._refresh)
    monkeypatch.setattr(manager, "_refresh", refresh)
    manager.acquire_and_copy("owner", "ignored", None, str(tmp_path / "confirm"))
    refresh.assert_called_once()
    manager.close()


def test_disabled_freshness_always_refreshes(tmp_path, bare_ledger_repo, monkeypatch):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch, freshness=0)
    refresh = Mock(wraps=manager._refresh)
    monkeypatch.setattr(manager, "_refresh", refresh)
    manager.acquire_and_copy(
        "owner", "ignored", None, str(tmp_path / "read"), read_recent=True, admitted_at=0
    )
    refresh.assert_called_once()
    manager.close()


def test_overlapping_read_shares_observation_without_refresh(
    tmp_path, bare_ledger_repo, monkeypatch
):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    key = manager._cache_key("owner", str(bare_ledger_repo))
    observed = manager._state(key)["observed_at"]
    monkeypatch.setattr("agent_core.services.workspace.time.time", lambda: observed + 31)
    monkeypatch.setattr(manager, "_schedule_refresh", lambda *args: None)
    refresh = Mock(wraps=manager._refresh)
    monkeypatch.setattr(manager, "_refresh", refresh)
    try:
        manager.acquire_and_copy(
            "owner",
            "ignored",
            None,
            str(tmp_path / "overlap"),
            read_recent=True,
            admitted_at=observed - 1,
        )
        refresh.assert_not_called()
    finally:
        manager.close()


def test_failed_required_refresh_invalidates_readiness(tmp_path, bare_ledger_repo, monkeypatch):
    import pytest

    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    key = manager._cache_key("owner", str(bare_ledger_repo))
    monkeypatch.setattr(manager, "_refresh", Mock(side_effect=RuntimeError("fixture")))
    try:
        with pytest.raises(RuntimeError):
            manager.acquire_and_copy("owner", "ignored", None, str(tmp_path / "strict"))
        assert manager._state(key)["observed_at"] is None
    finally:
        manager.close()


def test_background_failure_does_not_extend_deadline(tmp_path, bare_ledger_repo, monkeypatch):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    key = manager._cache_key("owner", str(bare_ledger_repo))
    before = manager._state(key)
    monkeypatch.setattr(manager, "_refresh", Mock(side_effect=RuntimeError("fixture")))
    try:
        manager.acquire_and_copy("owner", "ignored", None, str(tmp_path / "read"), read_recent=True)
        manager.close()
        assert manager._state(key) == before
    finally:
        manager.close()


def test_background_publish_never_changes_existing_snapshot(
    tmp_path, bare_ledger_repo, monkeypatch
):
    from pathlib import Path

    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    entered, release = Event(), Event()

    def changed_refresh(candidate, *args):
        entered.set()
        assert release.wait(5)
        (Path(candidate) / "fixture_marker").write_text("new generation")

    monkeypatch.setattr(manager, "_refresh", changed_refresh)
    snapshot = tmp_path / "snapshot"
    try:
        manager.acquire_and_copy("owner", "ignored", None, str(snapshot), read_recent=True)
        assert entered.wait(2)
        assert not (snapshot / "fixture_marker").exists()
    finally:
        release.set()
        manager.close()
    assert not (snapshot / "fixture_marker").exists()
    key = manager._cache_key("owner", str(bare_ledger_repo))
    assert (Path(manager._cache_path(key)) / "fixture_marker").exists()


def test_candidate_allocation_failure_releases_capacity(tmp_path, bare_ledger_repo, monkeypatch):
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    monkeypatch.setattr(
        "agent_core.services.workspace.tempfile.mkdtemp", Mock(side_effect=OSError("fixture"))
    )
    assert manager._background_capacity.acquire(blocking=False)
    key = manager._cache_key("owner", str(bare_ledger_repo))
    try:
        manager._refresh_candidate(key, "ignored", None, None)
        assert manager._background_capacity.acquire(blocking=False)
        manager._background_capacity.release()
    finally:
        manager.close()


def test_named_default_branch_cannot_reuse_implicit_default_cache(
    tmp_path, bare_ledger_repo, monkeypatch,
):
    from agent_core.tests.test_standalone_runtime import _git

    _git(bare_ledger_repo, "branch", "default", "HEAD")
    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    try:
        implicit = manager.acquire("owner", "ignored")
        named = manager.acquire("owner", "ignored", branch="default")
        assert implicit != named
        assert _git(Path(named), "branch", "--show-current") == "default"
        assert _git(Path(implicit), "branch", "--show-current") != "default"
    finally:
        manager.close()


def test_bound_checkout_requires_a_live_branch_not_a_tag(tmp_path, bare_ledger_repo, monkeypatch):
    from agent_core.tests.test_standalone_runtime import _git

    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    _git(bare_ledger_repo, "branch", "books/live", "HEAD")
    try:
        first = manager.acquire("owner", "ignored", branch="books/live")
        assert _git(Path(first), "branch", "--show-current") == "books/live"
        _git(bare_ledger_repo, "branch", "-D", "books/live")
        _git(bare_ledger_repo, "tag", "books/live", "HEAD")
        # A stale origin/<name> or a detached HEAD cannot replace the bound branch.
        with pytest.raises(GitServiceError):
            manager.acquire("owner", "ignored", branch="books/live")
        with pytest.raises(GitServiceError):
            manager.acquire("another", "ignored", branch="books/live")
    finally:
        manager.close()


def test_recreated_repository_does_not_inherit_recent_checkout(
    tmp_path, bare_ledger_repo, monkeypatch,
):
    from agent_core.tests.test_standalone_runtime import _git

    manager = manager_for(tmp_path, bare_ledger_repo, monkeypatch)
    _git(bare_ledger_repo, "branch", "books", "HEAD")
    args = ("owner", "ignored", None)
    try:
        cache = manager.acquire(*args, branch="books", github_repository_id="1001")
        # A marker that exists only in the first cached clone.
        (Path(cache) / "old").touch()
        other = tmp_path / "second"
        manager.acquire_and_copy(
            *args, str(other), branch="books", github_repository_id="1002", read_recent=True,
        )
        assert (other / "data/main.beancount").is_file() and not (other / "old").exists()
        assert Path(cache, "old").exists()
        manager.invalidate(*args, branch="books", github_repository_id="1001")
        keys = ("owner", str(bare_ledger_repo), "books")
        assert not manager._recent(manager._cache_key(*keys, "1001"))
        assert manager._recent(manager._cache_key(*keys, "1002"))
    finally:
        manager.close()
