"""Git publication coverage for runtime-configured sidecar layouts."""

import subprocess
from datetime import date
from pathlib import Path

import pytest

from agent_core.services.mutations import MutationExecutor, MutationPlanner
from agent_core.services.types import LedgerConfig
from agent_core.services.workspace import LocalGitService

TRANSACTION = (
    '2026-06-15 * "Dinner"\n  Expenses:Food:Dining  100 CNY\n  Assets:Cash          -100 CNY'
)


def _git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


class _CleanValidator:
    def check(self, workspace: str, config: LedgerConfig | None = None) -> tuple[bool, str]:
        return True, ""


class _NoopFormatter:
    def format(self, workspace: str, path: str) -> None:
        return None


class _RecordingFormatter:
    def __init__(self) -> None:
        self.paths: list[str] = []

    def format(self, workspace: str, path: str) -> None:
        self.paths.append(path)


def _custom_layout_remote(tmp_path: Path, *, include_current_month: bool = True) -> Path:
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    month = f"{date.today():%Y-%m}.beancount"
    _git(["init", "--bare", str(remote)], tmp_path)
    _git(["init", str(seed)], tmp_path)
    _git(["config", "user.email", "test@example.com"], seed)
    _git(["config", "user.name", "Test"], seed)
    sidecar = seed / "books" / "agent_sidecar"
    sidecar.mkdir(parents=True)
    (seed / "books" / "root.beancount").write_text('include "agent_sidecar/main.beancount"\n')
    main_text = "2020-01-01 open Assets:Cash CNY\n2020-01-01 open Expenses:Food:Dining CNY\n"
    if include_current_month:
        main_text += f'include "{month}"\n'
        (sidecar / month).write_text("; custom sidecar\n")
    (sidecar / "main.beancount").write_text(main_text)
    (seed / "notes.txt").write_text("seed note\n")
    _git(["add", "books", "notes.txt"], seed)
    _git(["commit", "-m", "seed custom ledger"], seed)
    _git(["remote", "add", "origin", str(remote)], seed)
    _git(["push", "origin", "HEAD"], seed)
    return remote


def test_executor_publishes_only_touched_custom_sidecar_paths(tmp_path: Path) -> None:
    remote = _custom_layout_remote(tmp_path)
    workspace = tmp_path / "workspace"
    service = LocalGitService(str(remote))
    service.clone(str(workspace), "ignored")
    config = LedgerConfig(
        entry_path="books/root.beancount",
        sidecar_main_path="books/agent_sidecar/main.beancount",
        sidecar_write_dir="books/agent_sidecar",
    )
    (workspace / "notes.txt").write_text("unrelated dirty note\n")

    touched, git, failure = MutationExecutor(
        ledger_validator=_CleanValidator(), formatter=_NoopFormatter()
    ).apply_and_publish(
        str(workspace),
        MutationPlanner.commit(TRANSACTION, "record dinner"),
        "ignored",
        service,
        config=config,
    )

    month_path = f"books/agent_sidecar/{date.today():%Y-%m}.beancount"
    assert touched == (month_path,)
    assert git["ok"] is True
    assert failure == ""
    assert TRANSACTION in _git(["show", f"HEAD:{month_path}"], workspace).stdout
    assert _git(["show", "HEAD:notes.txt"], workspace).stdout == "seed note\n"
    assert _git(["diff", "--cached", "--name-only"], workspace).stdout == ""
    assert _git(["diff", "--name-only"], workspace).stdout == "notes.txt\n"
    committed_paths = _git(
        ["diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"], workspace
    ).stdout.splitlines()
    assert committed_paths == [month_path]


def test_executor_publishes_all_changed_paths_when_append_creates_month(
    tmp_path: Path,
) -> None:
    remote = _custom_layout_remote(tmp_path, include_current_month=False)
    workspace = tmp_path / "workspace"
    service = LocalGitService(str(remote))
    service.clone(str(workspace), "ignored")
    config = LedgerConfig(
        entry_path="books/root.beancount",
        sidecar_main_path="books/agent_sidecar/main.beancount",
        sidecar_write_dir="books/agent_sidecar",
    )
    formatter = _RecordingFormatter()
    (workspace / "notes.txt").write_text("unrelated dirty note\n")

    touched, git, failure = MutationExecutor(
        ledger_validator=_CleanValidator(), formatter=formatter
    ).apply_and_publish(
        str(workspace),
        MutationPlanner.commit(TRANSACTION, "record dinner"),
        "ignored",
        service,
        config=config,
    )

    main_path = "books/agent_sidecar/main.beancount"
    month_path = f"books/agent_sidecar/{date.today():%Y-%m}.beancount"
    assert set(touched) == {main_path, month_path}
    assert git["ok"] is True
    assert failure == ""
    assert set(formatter.paths) == {
        str(workspace / main_path),
        str(workspace / month_path),
    }
    assert (
        f'include "{date.today():%Y-%m}.beancount"'
        in _git(["show", f"HEAD:{main_path}"], workspace).stdout
    )
    assert TRANSACTION in _git(["show", f"HEAD:{month_path}"], workspace).stdout
    assert set(
        _git(
            ["diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
            workspace,
        ).stdout.splitlines()
    ) == {main_path, month_path}
    assert _git(["show", "HEAD:notes.txt"], workspace).stdout == "seed note\n"
    assert _git(["diff", "--cached", "--name-only"], workspace).stdout == ""
    assert _git(["diff", "--name-only"], workspace).stdout == "notes.txt\n"


@pytest.mark.parametrize(
    "paths",
    [[], [""], ["/absolute.beancount"], ["../escape.beancount"], ["."]],
)
def test_git_service_rejects_unsafe_explicit_stage_paths(tmp_path: Path, paths: list[str]) -> None:
    workspace = tmp_path / "workspace"
    _git(["init", str(workspace)], tmp_path)

    with pytest.raises(ValueError):
        LocalGitService(str(workspace)).commit_and_push(
            str(workspace), "unsafe", "ignored", paths=paths
        )


@pytest.mark.parametrize("mismatch", ["other_staged", "line_endings", "ident"])
def test_publication_requires_exact_staged_bytes_and_paths(tmp_path, mismatch):
    remote = _custom_layout_remote(tmp_path)
    workspace = tmp_path / "workspace"
    service = LocalGitService(str(remote))
    service.clone(str(workspace), "ignored")
    config = LedgerConfig(
        entry_path="books/root.beancount", sidecar_write_dir="books/agent_sidecar"
    )
    before = _git(["rev-parse", "HEAD"], remote).stdout
    text = TRANSACTION
    if mismatch == "other_staged":
        (workspace / "notes.txt").write_text("staged note\n")
        _git(["add", "notes.txt"], workspace)
    elif mismatch == "line_endings":
        (workspace / ".gitattributes").write_text("*.beancount text eol=lf\n")
        text = text.replace("\n", "\r\n")
    else:
        (workspace / ".gitattributes").write_text("*.beancount ident\n")
        text = text.replace("Dinner", "$Id: synthetic $")
    path = workspace / "books" / "agent_sidecar" / f"{date.today():%Y-%m}.beancount"
    original = path.read_bytes()
    _, git, validation = MutationExecutor(
        ledger_validator=_CleanValidator(), formatter=_NoopFormatter()
    ).apply_and_publish(
        str(workspace), MutationPlanner.commit(text, "fixture"), "ignored", service, config=config
    )
    assert not validation and git["failure_code"] == "LOCAL_COMMIT_FAILED"
    assert not git["ok"] and not git["push"]
    assert path.read_bytes() == original
    assert _git(["rev-parse", "HEAD"], workspace).stdout == before
    assert _git(["rev-parse", "HEAD"], remote).stdout == before
    expected = "notes.txt\n" if mismatch == "other_staged" else ""
    assert _git(["diff", "--cached", "--name-only"], workspace).stdout == expected


@pytest.mark.parametrize("race", ["delete", "rewind", "advance"])
def test_reviewed_push_requires_exact_parent_even_for_remote_rewind(tmp_path, race, monkeypatch):
    remote = _custom_layout_remote(tmp_path)
    seed = tmp_path / "seed"
    ref = _git(["symbolic-ref", "HEAD"], seed).stdout.strip()
    first = _git(["rev-parse", "HEAD"], remote).stdout.strip()
    _git(["commit", "--allow-empty", "-m", "second"], seed)
    _git(["push", "origin", "HEAD"], seed)
    workspace = tmp_path / "review"
    service = LocalGitService(str(remote))
    service.clone(str(workspace), "ignored")
    name = f"books/agent_sidecar/{date.today():%Y-%m}.beancount"
    (workspace / name).write_text("; reviewed fixture\n")
    push = service.push
    attempted = []

    def competing_update(*args):
        attempted.append(True)
        if race == "delete":
            _git(["update-ref", "-d", ref], remote)
        elif race == "rewind":
            _git(["update-ref", ref, first], remote)
        else:
            _git(["commit", "--allow-empty", "-m", "third"], seed)
            _git(["push", "origin", "HEAD"], seed)
        return push(*args)

    monkeypatch.setattr(service, "push", competing_update)
    result = service.commit_and_push(str(workspace), "synthetic", "ignored", paths=[name])
    assert attempted == [True]
    assert result["failure_code"] == "PUBLICATION_CONFLICT"
    actual = _git(["for-each-ref", "--format=%(objectname)", ref], remote).stdout.strip()
    expected = {
        "delete": "",
        "rewind": first,
        "advance": _git(["rev-parse", "HEAD"], seed).stdout.strip(),
    }
    assert actual == expected[race]
