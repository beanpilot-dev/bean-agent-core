"""Focused contract coverage for the deterministic private runtime."""

import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_core.services.plugin_policy import (
    RepositoryPluginRejectedError,
    enforce_plugin_policy,
)
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
)
from agent_core.services.types import LedgerConfig

from .conftest import MANAGED_LEDGER, mark_managed_files


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_private_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        RuntimeExecuteRequest(
            execution_id="exec_1",
            operation="preflight",
            repo={"url": "https://example.invalid/repo", "token": "token"},
            user_id="user_1",
            branch="main",
            unexpected="nope",
        )


def test_plugin_policy_rejects_before_parser(tmp_path: Path) -> None:
    ledger = tmp_path / "data"
    ledger.mkdir()
    (ledger / "main.beancount").write_text(
        'plugin "untrusted.module"\noption "title" "x"\n', encoding="utf-8"
    )
    with pytest.raises(RepositoryPluginRejectedError):
        enforce_plugin_policy(str(tmp_path), LedgerConfig())


def test_plugin_policy_scans_non_beancount_includes(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "main.beancount").write_text('include "included.bean"\n', encoding="utf-8")
    (data / "included.bean").write_text('plugin "untrusted.module"\n', encoding="utf-8")
    with pytest.raises(RepositoryPluginRejectedError):
        enforce_plugin_policy(str(tmp_path), LedgerConfig())


@pytest.mark.parametrize("pattern", ["*/ledger.bean", "**/ledger.bean", "books/*/*.bean"])
def test_scans_every_glob_component_before_loading(tmp_path: Path, pattern: str) -> None:
    data = tmp_path / "data"
    book = data / "books" / "2026" if pattern.startswith("books") else data / "books"
    book.mkdir(parents=True)
    (data / "main.beancount").write_text(f'include "{pattern}"\n')
    (book / "ledger.bean").write_text('; plugin "disabled by comment"\n')
    enforce_plugin_policy(str(tmp_path), LedgerConfig(management_id=None))
    (book / "ledger.bean").write_text('plugin "untrusted.module"\n')
    with pytest.raises(RepositoryPluginRejectedError):
        enforce_plugin_policy(str(tmp_path), LedgerConfig(management_id=None))


def test_rejects_symlink_ancestors_in_entry_and_globs(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "main.beancount").write_text('include "*/*.bean"\n')
    (data / "books").symlink_to(tmp_path)
    (tmp_path / "plain.bean").write_text("; ledger\n")
    for path in ["data/main.beancount", "data/books/plain.bean"]:
        with pytest.raises(RepositoryPluginRejectedError):
            enforce_plugin_policy(str(tmp_path), LedgerConfig(path, management_id=None))


def _initialize_runtime_repo(workspace: Path) -> None:
    mark_managed_files(workspace)
    _git(["init", "-b", "main"], workspace)
    _git(["config", "user.email", "test@example.com"], workspace)
    _git(["config", "user.name", "Test"], workspace)
    _git(["add", "data"], workspace)
    _git(["commit", "-m", "seed"], workspace)


def _hosted(workspace):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    lifecycle = Mock()
    lifecycle.open.return_value = nullcontext(
        SimpleNamespace(
            path=str(workspace),
            preflight=SimpleNamespace(status="CLEAN", balance_errors_only=False, ledger_meta=None),
        )
    )
    runtime = PrivateLedgerRuntime(lifecycle)

    def invoke(operation, *, sealed_action=None, **arguments):
        return runtime._execute_sync(
            RuntimeExecuteRequest.model_validate(
                {
                    "execution_id": "fixture",
                    "operation": operation,
                    "repo": {"url": "https://example.invalid/repo", "token": "token"},
                    "ledger": MANAGED_LEDGER,
                    "user_id": "owner",
                    "branch": "main",
                    "arguments": arguments,
                    "sealed_action": sealed_action,
                    "expected_head_sha": sealed_action["base_head_sha"] if sealed_action else None,
                }
            )
        )

    return invoke


def test_private_runtime_tools_are_model_independent(ledger_workspace):
    from agent_core.services.ledger_tools.service import LedgerSession

    _initialize_runtime_repo(ledger_workspace)
    call = _hosted(ledger_workspace)
    session = LedgerSession.from_checkout(
        str(ledger_workspace), LedgerConfig(management_id="a" * 32), None, True
    )
    head = call("ledger_status")["head_sha"]
    assert session.head_sha == head
    ref = call("ledger_directives", text="Lunch")["rows"][0]["ref"]
    for name, args in [
        ("ledger_accounts", {"query": "Cash"}),
        ("ledger_directives", {"kind": "transaction", "limit": 1}),
        ("ledger_get_directive", {"ref": ref}),
        ("ledger_query", {"bql": "SELECT account, sum(position) GROUP BY account"}),
        ("ledger_inventory", {"account": "Assets:Cash", "before": "2026-05-12"}),
        (
            "ledger_simulate",
            {
                "operations": [
                    {"op": "insert", "directive": "2026-05-12 balance Assets:Cash 9999 CNY"}
                ]
            },
        ),
    ]:
        args["expected_head_sha"] = head
        direct = session.invoke(name, args)
        assert isinstance(direct, dict)
        assert call(name, **args) == {**direct, "branch": "main"}


@pytest.mark.parametrize("reverse", [True, False])
def test_whole_candidate_seals_original_state_and_replays(ledger_workspace, reverse):
    from agent_core.services.beancount import Beancount
    from agent_core.services.mutations.applier import MutationApplier
    from agent_core.services.mutations.coordinator import MutationCoordinator
    from agent_core.services.mutations.plans import MutationPlan

    from .test_standalone_runtime import OPERATIONS

    _initialize_runtime_repo(ledger_workspace)
    call = _hosted(ledger_workspace)
    head = call("ledger_status")["head_sha"]
    before = {p: p.read_bytes() for p in (ledger_workspace / "data").rglob("*.beancount")}
    result = call(
        "prepare_change_set",
        operations=OPERATIONS[::-1] if reverse else OPERATIONS,
        expected_head_sha=head,
    )
    assert result["status"] == "approval_required"
    assert result["review"]["base_head_sha"] == head
    assert "Synthetic expense" in result["review"]["diff"]
    assert {p: p.read_bytes() for p in before} == before
    plan = MutationPlan.from_spec(result["action"]["execution_spec"]["mutation_plan"])
    assert MutationCoordinator._preconditions_hold(str(ledger_workspace), plan, LedgerConfig())
    MutationApplier().apply(str(ledger_workspace), plan, LedgerConfig())
    assert Beancount.bean_check(str(ledger_workspace), LedgerConfig())[0]


def test_private_runtime_rejects_host_fields_and_closed_account(ledger_workspace):
    from .test_standalone_runtime import OPERATIONS

    _initialize_runtime_repo(ledger_workspace)
    call = _hosted(ledger_workspace)
    head = call("ledger_status")["head_sha"]
    for name in ("whitelist", "commit_message", "path", "repo", "action", "model"):
        with pytest.raises(RuntimeProtocolError) as err:
            call(
                "prepare_change_set",
                expected_head_sha=head,
                operations=OPERATIONS,
                **{name: "host-only field"},
            )
        assert err.value.code == "INVALID_ARGUMENTS"
        assert "host-only" not in str(err.value)
    with pytest.raises(RuntimeProtocolError) as err:
        call(
            "prepare_change_set",
            expected_head_sha=head,
            operations=[
                *OPERATIONS,
                {"op": "insert", "directive": "2026-05-10 close Expenses:Review"},
            ],
        )
    assert err.value.code == "VALIDATION_FAILED"


def test_hosted_publication_never_guesses_or_retries_ambiguous_push(ledger_workspace, monkeypatch):
    from agent_core.services.approvals.contracts import digest_payload
    from agent_core.services.mutations.executor import MutationExecutor

    from .test_standalone_runtime import OPERATIONS

    _initialize_runtime_repo(ledger_workspace)
    call = _hosted(ledger_workspace)
    head = call("ledger_status")["head_sha"]
    action = call("prepare_change_set", operations=OPERATIONS, expected_head_sha=head)["action"]
    sealed = {
        "owner_user_id": "owner",
        "branch": "main",
        "base_head_sha": head,
        "payload_digest": "sha256:" + digest_payload(action),
        "canonical_action": action,
    }

    def apply(publication):
        monkeypatch.setattr(
            MutationExecutor, "apply_and_publish", lambda *_args: ((), publication, "")
        )
        return call("apply_sealed_plan", sealed_action=sealed)

    commit = "d" * 40
    success = {"ok": True, "push": "PUSHED: ok", "commit_sha": commit}
    assert apply(success)["receipt"]["commit_sha"] == commit
    for result in [
        {"ok": False},
        {**success, "push": "PUSH_FAILED: private error"},
        {**success, "push": None},
        {**success, "push": "PUSHED_UNKNOWN"},
        {**success, "failure_code": "PUBLICATION_UNCONFIRMED"},
        {**success, "failure_code": "PUBLICATION_CONFLICT"},
        {**success, "publication_outcome": "not_published"},
        {**success, "error": "private error"},
        {**success, "commit_sha": None},
        {**success, "commit_sha": head},
        {**success, "commit_sha": "invalid-sha"},
    ]:
        response = apply(result)
        assert response["error"]["code"] == "PUBLICATION_UNCONFIRMED"
        assert not response["error"]["retryable"]
        assert "private error" not in str(response)
    for code in ["LOCAL_COMMIT_FAILED", "PUSH_REJECTED", "PUBLICATION_CONFLICT"]:
        response = apply({"ok": False, "failure_code": code})
        assert response["error"]["code"] == code
        assert not response["error"]["retryable"]


@pytest.mark.parametrize("directory, main", [
    ("data/agent_inc", None),
    ("data/agent_inc", "other/main.beancount"),
    ("data/agent_inc", "data/agent_inc/other.beancount"),
    (".", "./main.beancount"),
    (".git", ".git/main.beancount"),
    ("data", "data/main.beancount"),
    ("data//inc", "data/inc/main.beancount"),
])
def test_explicit_scope_is_never_inferred_or_corrected(directory, main):
    with pytest.raises(ValueError):
        LedgerConfig(
            management_id="b" * 32, sidecar_write_dir=directory, sidecar_main_path=main,
        )
