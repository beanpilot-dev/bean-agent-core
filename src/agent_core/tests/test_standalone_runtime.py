"""The standalone host can assert only the identity assigned by its deployment."""

import asyncio
import copy
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
from filelock import FileLock
from pydantic import ValidationError

from agent_core.services.approvals.contracts import digest_payload
from agent_core.services.beancount import Beancount
from agent_core.services.onboarding.management import manage_ledger
from agent_core.services.operations.lifecycle import RequestWorkspaceLifecycle
from agent_core.services.runtime import (
    PrivateLedgerRuntime,
    RuntimeExecuteRequest,
    RuntimeProtocolError,
    StandaloneExecuteRequest,
)
from agent_core.services.standalone_git import StandaloneGitService
from agent_core.services.workspace import CachedWorkspaceManager, RepoAuthFailedError

BRANCH = "books/live"
BASE = {"execution_id": "test-command", "user_id": "owner"}
PRIVATE = "/ledger/v1/execute"
OPERATIONS = [
    {"op": "insert", "directive": "2026-05-01 open Expenses:Review CNY"},
    {
        "op": "insert",
        "directive": '2026-05-12 * "Synthetic expense"\n'
                     '  Expenses:Review  10 CNY\n  Assets:Cash  -10 CNY',
    },
]


def _git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=path, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def origin(bare_ledger_repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    source_id = str(uuid4())
    _git(bare_ledger_repo, "config", "--local", "beanpilot.sourceId", source_id)
    _git(bare_ledger_repo, "branch", BRANCH)
    monkeypatch.setenv("AGENT_MODE", "standalone")
    monkeypatch.setenv("STANDALONE_REPO_PATH", str(bare_ledger_repo))
    monkeypatch.setenv("STANDALONE_BRANCH", BRANCH)
    monkeypatch.setenv("STANDALONE_SOURCE_ID", source_id)
    for name in ("ENTRY_PATH", "SIDECAR_MAIN_PATH", "SIDECAR_WRITE_DIR"):
        monkeypatch.delenv("STANDALONE_" + name, raising=False)
    return bare_ledger_repo


@pytest.fixture
def runtime_factory(tmp_path: Path, request: pytest.FixtureRequest):
    def make() -> PrivateLedgerRuntime:
        git = StandaloneGitService.from_deployment()
        cache = CachedWorkspaceManager(git, ttl_seconds=900, read_freshness_seconds=900)
        cache.CACHE_ROOT = str(tmp_path / "cache")
        request.addfinalizer(cache.close)
        return PrivateLedgerRuntime(
            RequestWorkspaceLifecycle(
                cache, git, lambda prefix: tempfile.mkdtemp(prefix=prefix, dir=tmp_path)
            )
        )

    return make


def _command(operation: str, **kwargs: object) -> StandaloneExecuteRequest:
    return StandaloneExecuteRequest.model_validate(
        {**BASE, "operation": operation, "management_id": "a" * 32, **kwargs}
    )


async def _prepare(runtime: PrivateLedgerRuntime) -> tuple[dict[str, Any], dict[str, Any]]:
    info = await runtime.execute(_command("identify_binding"))
    assert set(info) == {"status", "binding", "preflight", "capabilities", "source"}
    assert info["status"] == "ok" and info["preflight"] == {"status": "CLEAN"}
    assert set(info["binding"]) == {"source_id", "branch", "config_version"}
    assert "apply_sealed_plan" in info["capabilities"]
    assert "inspect_publication_marker" not in info["capabilities"]
    binding = info["binding"]
    status = await runtime.execute(_command("ledger_status", binding=binding))
    preview = await runtime.execute(
        _command(
            "prepare_change_set",
            binding=binding,
            arguments={
                "operations": OPERATIONS,
                "expected_head_sha": status["head_sha"],
            },
        )
    )
    assert preview["status"] == "approval_required"
    assert preview["action"]["execution_spec"]["runtime_binding"]["deployment"] == binding
    assert preview["action"]["display"]["review"] == preview["review"]
    return binding, preview


def _approved(
    binding: dict[str, Any],
    preview: dict[str, Any],
    **kwargs: object,
) -> StandaloneExecuteRequest:
    action = preview["action"]
    return _command(
        "apply_sealed_plan",
        binding=binding,
        expected_head_sha=preview["base_head_sha"],
        sealed_action={
            "canonical_action": action,
            "owner_user_id": BASE["user_id"],
            "branch": binding["branch"],
            "base_head_sha": preview["base_head_sha"],
            "payload_digest": "sha256:" + digest_payload(action),
        },
        **kwargs,
    )


@pytest.mark.parametrize("name", ["bean-check", "bean-format"])
def test_ledger_cli_uses_only_runtime_tools(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    call = Mock()
    monkeypatch.setattr(subprocess, "run", call)
    monkeypatch.setenv("LEDGER_RUNTIME_SECRET", "fixture")
    monkeypatch.setenv("SSH_AUTH_SOCK", "fixture")
    Beancount._run_cli(str(tmp_path), name, "fixture.bean")
    args, kwargs = call.call_args
    assert args[0] == [str(Path(sys.executable).with_name(name)), "fixture.bean"]
    assert set(kwargs["env"]) == {"PATH", "PYTHONSAFEPATH", "PYTHONNOUSERSITE", "PYTHONUTF8"}
    assert kwargs["env"]["PATH"] == os.defpath
    assert kwargs["stdin"] == subprocess.DEVNULL


async def test_standalone_rejects_unreviewed_commit_text(origin: Path, runtime_factory) -> None:
    runtime = runtime_factory()
    binding = (await runtime.execute(_command("identify_binding")))["binding"]
    with pytest.raises(RuntimeProtocolError) as caught:
        await runtime.execute(
            _command(
                "prepare_change_set",
                binding=binding,
                arguments={
                    "operations": OPERATIONS,
                    "expected_head_sha": _git(origin, "rev-parse", BRANCH),
                    "commit_message": "unreviewed",
                },
            )
        )
    assert caught.value.code == "INVALID_ARGUMENTS"


async def test_custom_layout_preview_approved_publication_and_replay(
    origin: Path, runtime_factory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed = tmp_path / "seed"
    (seed / "data").rename(seed / "books")
    (seed / "books/agent_inc").rename(seed / "books/sidecar")
    (seed / "books/main.beancount").rename(seed / "books/root.beancount")
    (seed / "books/root.beancount").write_text('include "sidecar/main.beancount"\n')
    _git(seed, "add", "-A")
    _git(seed, "commit", "-m", "custom layout")
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    monkeypatch.setenv("STANDALONE_ENTRY_PATH", "books/root.beancount")
    monkeypatch.setenv("STANDALONE_SIDECAR_WRITE_DIR", "books/sidecar")
    runtime = runtime_factory()
    before = _git(origin, "rev-parse", BRANCH)
    default = _git(origin, "rev-parse", "HEAD")
    binding, preview = await _prepare(runtime)
    assert binding["branch"] == BRANCH
    assert before == preview["base_head_sha"] == _git(origin, "rev-parse", BRANCH)
    assert str(origin) not in json.dumps(preview)
    report = await runtime.execute(
        _command(
            "ledger_query",
            binding=binding,
            arguments={"bql": "SELECT account, sum(position) GROUP BY account"},
        )
    )
    assert report["status"] == "ok" and report["count"] > 0
    assert report["head_sha"] == before
    approved = _approved(binding, preview)
    result = await runtime.execute(approved)
    assert result["status"] == "ok"
    sha = _git(origin, "rev-parse", BRANCH)
    assert result["receipt"]["commit_sha"] == sha
    assert _git(origin, "rev-parse", BRANCH + "^") == before
    assert _git(origin, "rev-parse", "HEAD") == default
    paths = _git(origin, "diff", "--name-only", before, sha).splitlines()
    assert paths and all(path.startswith("books/sidecar/") for path in paths)
    assert preview["review"]["target_files"] == sorted(paths)
    assert preview["review"]["diff"].strip() == _git(
        origin, "diff", "--text", "--full-index", "--no-renames", before, sha
    )
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-b", BRANCH, str(origin), str(checkout))
    assert Beancount.bean_check(str(checkout), runtime._standalone.config)[0]
    assert (await runtime.execute(approved))["error"]["code"] == "CONCURRENT_REVISION"
    assert _git(origin, "rev-parse", BRANCH) == sha
    current = await runtime.execute(_command("preflight", binding=binding))
    assert current["binding"] == binding and current["head_sha"] == sha
    assert current["review_diff"] is True
    assert (await runtime.execute(_command("identify_binding")))["binding"] == binding
    assert not list(tmp_path.glob("bean_*"))


async def test_update_warning_and_validation_index(
    origin: Path, runtime_factory, tmp_path: Path
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    assert (await runtime.execute(_approved(binding, preview)))["status"] == "ok"

    async def call(name, **args):
        return await runtime.execute(_command(name, binding=binding, arguments=args))

    rows = await call("ledger_directives", kind="transaction", text="Synthetic expense")
    head = rows["head_sha"]
    target = (await call("ledger_get_directive", ref=rows["rows"][0]["ref"]))["entry"]
    with pytest.raises(RuntimeProtocolError) as caught:
        await call("prepare_change_set", expected_head_sha=head, operations=OPERATIONS)
    assert caught.value.code == "VALIDATION_FAILED"
    assert caught.value.details["validation"]["status"] == "failed"
    operation = {
        "op": "replace",
        "ref": target["ref"],
        "revision": target["revision"],
        "directive": target["directive"].replace("10 CNY", "20 CNY"),
        "reason": "Changed on statement",
    }
    change = await call("prepare_change_set", expected_head_sha=head, operations=[operation])
    item = change["review"]["operations"][0]
    assert item["risk"] == "high" and item["old_directive"] == target["directive"]
    assert item["review_reason"] == operation["reason"]
    assert change["review"]["impact"]["positions"]["total"] == 2
    assert change["action"]["display"]["review"] == change["review"]
    operation["revision"] = "sha256:" + "0" * 64
    with pytest.raises(RuntimeProtocolError) as stale:
        await call("prepare_change_set", expected_head_sha=head, operations=[operation])
    assert stale.value.code == "STALE_REVISION"
    assert stale.value.details["operation_index"] == 0


@pytest.mark.parametrize("stage", ["add", "commit"])
async def test_no_push_on_local_failure(
    origin: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    run = subprocess.run
    resets = []

    def fail_local(args, *rest, **kwargs):
        if args[:2] == ["git", stage] or (stage == "commit" and args[:2] == ["git", "-c"]
                and args[3:4] == ["commit"]):
            return subprocess.CompletedProcess(args, 1, "", "fixture")
        if args[:3] == ["git", "--literal-pathspecs", "reset"]:
            resets.append(kwargs["env"])
        return run(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_local)
    result = await runtime.execute(_approved(binding, preview))
    assert result["error"]["code"] == "LOCAL_COMMIT_FAILED"
    assert len(resets) == 1
    assert set(resets[0]) == {"PATH", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL"}
    assert _git(origin, "rev-parse", BRANCH) == preview["base_head_sha"]


async def test_formatter_drift_cannot_publish_unreviewed_bytes(
    origin: Path,
    runtime_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    formatter = Beancount.bean_format

    def changed_format(workspace: str, file_path: str) -> None:
        formatter(workspace, file_path)
        with open(file_path, "a", encoding="utf-8") as handle:
            handle.write("\n; unreviewed output\n")

    monkeypatch.setattr(Beancount, "bean_format", changed_format)
    with pytest.raises(RuntimeProtocolError) as failure:
        await runtime.execute(_approved(binding, preview))
    assert failure.value.code == "PROPOSAL_INTEGRITY_FAILED"
    assert _git(origin, "rev-parse", BRANCH) == preview["base_head_sha"]


async def test_physical_copy_same_head_same_path_requires_rebind(
    origin: Path,
    runtime_factory,
    tmp_path: Path,
) -> None:
    old = runtime_factory()
    binding, preview = await _prepare(old)
    approved = _approved(binding, preview)
    original = origin.rename(tmp_path / "original.git")
    shutil.copytree(original, origin)
    for request in (_command("preflight", binding=binding), approved):
        assert (await old.execute(request))["error"]["code"] == "BINDING_MISMATCH"
    replacement = runtime_factory()
    new = (await replacement.execute(_command("identify_binding")))["binding"]
    assert new["source_id"] != binding["source_id"]
    assert new["config_version"] == binding["config_version"]
    with pytest.raises(RuntimeProtocolError) as caught:
        await replacement.execute(approved)
    assert caught.value.code == "BINDING_MISMATCH"
    with pytest.raises(RuntimeProtocolError) as caught:
        await replacement.execute(_approved(new, preview))
    assert caught.value.code == "PROPOSAL_BINDING_MISMATCH"
    assert len(list((tmp_path / "cache").glob("*/.git"))) == 2
    for target in (origin, original):
        assert _git(target, "rev-parse", BRANCH) == preview["base_head_sha"]


async def test_rotation_layout_and_other_branch_reject_pending_action(
    origin: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    assert binding == (await runtime_factory().execute(_command("identify_binding")))["binding"]
    with pytest.raises(RuntimeProtocolError) as caught:
        await runtime_factory().execute(_approved(binding, preview))
    assert caught.value.code == "PROPOSAL_INTEGRITY_FAILED"
    _git(origin, "branch", "other")
    with monkeypatch.context() as settings:
        settings.setenv("STANDALONE_BRANCH", "other")
        other = runtime_factory()
        with pytest.raises(RuntimeProtocolError) as caught:
            await other.execute(_approved(binding, preview))
        assert caught.value.code == "BINDING_MISMATCH"
        alt = (await other.execute(_command("identify_binding")))["binding"]
        with pytest.raises(RuntimeProtocolError) as caught:
            await other.execute(_approved(alt, preview))
        assert caught.value.code == "PROPOSAL_BINDING_MISMATCH"
    with monkeypatch.context() as settings:
        settings.setenv("STANDALONE_ENTRY_PATH", "books/other.beancount")
        other = runtime_factory()
        alt = other._standalone.binding.model_dump()
        assert alt["source_id"] == binding["source_id"]
        assert alt["config_version"] != binding["config_version"]
        with pytest.raises(RuntimeProtocolError) as caught:
            await other.execute(_approved(alt, preview))
        assert caught.value.code == "PROPOSAL_BINDING_MISMATCH"
    replacement_id = str(uuid4())
    _git(origin, "config", "--local", "beanpilot.sourceId", replacement_id)
    result = await runtime.execute(_approved(binding, preview))
    assert result["error"]["code"] == "BINDING_MISMATCH"
    with pytest.raises(ValueError):
        runtime_factory()
    monkeypatch.setenv("STANDALONE_SOURCE_ID", replacement_id)
    assert runtime_factory()._standalone.binding.source_id != binding["source_id"]
    for branch in ("other", BRANCH):
        assert _git(origin, "rev-parse", branch) == preview["base_head_sha"]


async def test_exact_action_rejects_recomputed_digests_wrong_owner_and_expiry(
    origin: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    forged = copy.deepcopy(preview)
    action = forged["action"]
    action["execution_spec"]["mutation_plan"]["commit_message"] = "tampered"
    action["digest"] = digest_payload(
        {
            k: v
            for k, v in action.items()
            if k not in {"runtime_seal", "status", "message", "digest", "signature"}
        }
    )
    action["signature"] = "sha256:" + action["digest"]
    with pytest.raises(RuntimeProtocolError) as caught:
        await runtime.execute(_approved(binding, forged))
    assert caught.value.code == "PROPOSAL_INTEGRITY_FAILED"
    with pytest.raises(RuntimeProtocolError) as caught:
        await runtime.execute(_approved(binding, preview, user_id="other"))
    assert caught.value.code == "PROPOSAL_BINDING_MISMATCH"
    monkeypatch.setattr("agent_core.services.approvals.contracts._PENDING_ACTION_TTL_MINUTES", -1)
    binding, expired = await _prepare(runtime)
    with pytest.raises(RuntimeProtocolError) as caught:
        await runtime.execute(_approved(binding, expired))
    assert caught.value.code == "PROPOSAL_INTEGRITY_FAILED"
    assert _git(origin, "rev-parse", BRANCH) == preview["base_head_sha"]


def test_invalid_deployment_fails_closed(origin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    symlink = origin.parent / "symlink"
    symlink.symlink_to(origin)
    _git(origin, "symbolic-ref", "refs/heads/alias", "refs/heads/" + BRANCH)
    for name, value in (
        ("REPO_PATH", "relative.git"),
        ("REPO_PATH", str(origin.parent / "missing")),
        ("REPO_PATH", str(origin.parent / "seed")),
        ("REPO_PATH", str(symlink)),
        ("SOURCE_ID", ""),
        ("SOURCE_ID", str(uuid4())),
        ("BRANCH", "alias"),
        ("BRANCH", "refs/heads/" + BRANCH),
        ("BRANCH", "--upload-pack=bad"),
        ("ENTRY_PATH", "/denied"),
        ("ENTRY_PATH", "data/agent_inc/main.beancount"),
        ("SIDECAR_WRITE_DIR", "."),
        ("SIDECAR_WRITE_DIR", "data/../denied"),
        ("SIDECAR_WRITE_DIR", ".git/hooks"),
        ("SIDECAR_MAIN_PATH", "books/wrong.beancount"),
    ):
        with monkeypatch.context() as settings:
            settings.setenv("STANDALONE_" + name, value)
            with pytest.raises(ValueError) as caught:
                StandaloneGitService.from_deployment()
            assert str(origin.parent) not in str(caught.value)
    _git(origin, "config", "--unset", "beanpilot.sourceId")
    with pytest.raises(ValueError):
        StandaloneGitService.from_deployment()


@pytest.mark.parametrize("has_child", [False, True])
async def test_missing_branch_is_identifiable_but_never_created(
    origin: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch, has_child: bool
) -> None:
    if has_child:
        _git(origin, "branch", "absent/child", BRANCH)
    monkeypatch.setenv("STANDALONE_BRANCH", "absent")
    runtime = runtime_factory()
    result = await runtime.execute(_command("identify_binding"))
    assert result["error"]["code"] == "BRANCH_UNAVAILABLE"
    binding = result["binding"]
    assert binding["branch"] == "absent"
    assert result["capabilities"] == []
    for operation in ("preflight", "ledger_accounts", "prepare_change_set"):
        failed = await runtime.execute(_command(operation, binding=binding))
        assert failed["error"]["code"] == "BRANCH_UNAVAILABLE"
        assert "head_sha" not in failed
    assert not _git(origin, "branch", "--list", "absent")
    if has_child:
        _git(origin, "branch", "-D", "absent/child")
    _git(origin, "branch", "absent", BRANCH)
    repaired = await runtime.execute(_command("preflight", binding=binding))
    assert repaired["status"] == "ok" and repaired["binding"] == binding


@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("entry", "LAYOUT_INVALID"),
        ("symbolic", "LAYOUT_INVALID"),
        ("sidecar", "LEDGER_SETUP_REQUIRED"),
        ("include", "LEDGER_SETUP_REQUIRED"),
        ("syntax", "LEDGER_INVALID"),
    ],
)
async def test_owner_checks_classify_repairable_failures_without_ledger_data(
    origin: Path, runtime_factory, issue: str, code: str
) -> None:
    seed = origin.parent / "seed"
    entry = seed / "data/main.beancount"
    sidecar = seed / "data/agent_inc/main.beancount"
    if issue == "entry":
        entry.unlink()
    elif issue == "symbolic":
        entry.unlink()
        entry.symlink_to("agent_inc/main.beancount")
    elif issue == "sidecar":
        sidecar.unlink()
    elif issue == "include":
        entry.write_text("; missing include\n")
    else:
        entry.write_text(entry.read_text() + "\nprivate-fixture-syntax-error\n")
    _git(seed, "commit", "-am", "needs owner repair")
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    before = _git(origin, "rev-parse", BRANCH)
    runtime = runtime_factory()
    identified = await runtime.execute(_command("identify_binding"))
    checked = await runtime.execute(_command("preflight", binding=identified["binding"]))
    assert identified == checked
    assert checked["status"] == "error" and checked["error"]["code"] == code
    assert checked["capabilities"] == [] and checked["preflight"] == {"status": "ERROR"}
    for private in (str(origin), "main.beancount", "private-fixture", before):
        assert private not in json.dumps(checked)
    assert _git(origin, "rev-parse", BRANCH) == before


async def test_mode_separation_and_binding_only_inputs(origin: Path, runtime_factory) -> None:
    runtime = runtime_factory()
    binding = (await runtime.execute(_command("identify_binding")))["binding"]
    hosted: dict[str, Any] = {
        **BASE,
        "operation": "preflight",
        "branch": BRANCH,
        "repo": {"url": "https://example.invalid/repo", "token": "test-token"},
    }
    with pytest.raises(RuntimeProtocolError) as caught:
        await runtime.execute(RuntimeExecuteRequest.model_validate(hosted))
    assert caught.value.code == "INVALID_REQUEST"
    other = PrivateLedgerRuntime(Mock(spec=RequestWorkspaceLifecycle))
    with pytest.raises(RuntimeProtocolError) as caught:
        await other.execute(_command("identify_binding"))
    assert caught.value.code == "INVALID_REQUEST"
    for extra in (
        {"repo": hosted["repo"]},
        {"repo_url": str(origin)},
        {"token": "token"},
        {"branch": BRANCH},
        {"ledger": asdict(runtime._standalone.config)},
        {"binding": {**binding, "path": str(origin)}},
        {"arguments": {"repo": hosted["repo"]}},
        {"arguments": {"ledger": {"entry_path": "other"}}},
        {"sealed_action": {}},
    ):
        with pytest.raises(ValidationError):
            _command("preflight", **{"binding": binding, **extra})
    with pytest.raises(ValidationError):
        _command("identify_binding", binding=binding)
    with pytest.raises(ValidationError):
        _command("ledger_query")
    for credentials in ((str(origin), None), (runtime._standalone.cache_identity, "token")):
        with pytest.raises(RepoAuthFailedError):
            runtime._standalone.validate_request_credentials(*credentials)
    for token in ("", None):
        with pytest.raises(ValidationError):
            RuntimeExecuteRequest.model_validate(
                {
                    **hosted,
                    "repo": {**hosted["repo"], "token": token},
                }
            )


@pytest.mark.parametrize("ttl", [0, 900])
async def test_idle_sweep_keeps_active_snapshots_and_busy_clones(
    origin: Path, monkeypatch: pytest.MonkeyPatch, ttl: int
) -> None:
    monkeypatch.setattr("agent_core.config.WORKSPACE_TTL_SECONDS", ttl)
    service = runpy.run_path(str(Path(__file__).parents[1] / "main.py"))
    app = service["app"]
    async with app.router.lifespan_context(app):
        snapshot = Path(service["_ledger_workspace"]("active_"))
        cache = Path(service["_cache_manager"].CACHE_ROOT)
        busy, idle = cache / "busy", cache / "idle"
        busy.mkdir(parents=True)
        idle.mkdir()
        meta = cache / "idle.meta"
        meta.touch()
        os.utime(meta, (0, 0))
        with FileLock(str(busy) + ".lock"):
            sweep = asyncio.create_task(service["_prune_workspaces"](interval=0.01))
            try:
                async with asyncio.timeout(10):
                    while meta.exists():
                        await asyncio.sleep(0.01)
                assert not idle.exists()
                assert snapshot.is_dir() and busy.is_dir()
            finally:
                sweep.cancel()
                await asyncio.gather(sweep, return_exceptions=True)
    assert not snapshot.exists() and not cache.exists()


def test_standalone_refuses_unbounded_cache(origin: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent_core.config.WORKSPACE_TTL_SECONDS", -1)
    with pytest.raises(ValueError, match="finite workspace TTL"):
        runpy.run_path(str(Path(__file__).parents[1] / "main.py"))


async def test_private_http_auth_routes_and_redaction(
    origin: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.delenv("LEDGER_RUNTIME_SECRET", raising=False)
    monkeypatch.setenv("AGENT_CORE_PRIVATE_SHARED_SECRET", "legacy")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    service = runpy.run_path(str(Path(__file__).parents[1] / "main.py"))
    app = service["app"]
    root = Path(service["_standalone_cache"].name)
    copied: list[Path] = []
    original_copy = StandaloneGitService.copy

    def checked_copy(source: str, target: str) -> None:
        destination = Path(target)
        assert destination.parent == root and root.stat().st_mode & 0o077 == 0
        original_copy(source, target)
        assert (destination / ".git").is_dir()
        assert destination.stat().st_mode & 0o077 == 0
        copied.append(destination)

    monkeypatch.setattr(StandaloneGitService, "copy", staticmethod(checked_copy))
    secret = str(uuid4())
    headers = {"x-agent-core-secret": secret}
    command = {**BASE, "operation": "identify_binding"}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        assert (await client.get("/health")).status_code == 200
        assert (await client.get("/openapi.json")).status_code == 404
        for route in ("/agent/chat", "/agent/actions/apply", "/agent/onboarding/setup/confirm"):
            assert (await client.post(route, json={})).status_code == 404
        assert (await client.post(PRIVATE, json=command)).status_code == 503
        monkeypatch.setenv("LEDGER_RUNTIME_SECRET", secret)
        assert (await client.post(PRIVATE, json=command)).status_code == 401
        result = await client.post(PRIVATE, headers=headers, json=command)
        assert result.status_code == 200 and result.json()["status"] == "ok"
        assert copied and not copied[0].exists()
        assert "prepare_change_set" not in result.json()["capabilities"]
        assert result.json()["source"]["sidecar_write_dir"] is None
        for private in (str(origin), "Expenses:", "agent_inc", "head_sha", secret):
            assert private not in result.text
        for body in (
            {**command, "repo": {"url": str(origin), "token": secret}},
            {
                **BASE,
                "operation": "preflight",
                "branch": BRANCH,
                "repo": {"url": str(origin), "token": secret},
            },
            {**command, "request_id": str(origin)},
            {**command, "arguments": {"path": str(origin)}},
            {
                **BASE,
                "operation": "ledger_query",
                "binding": result.json()["binding"],
                "arguments": {secret: str(origin)},
            },
        ):
            rejected = await client.post(PRIVATE, headers=headers, json=body)
            assert rejected.status_code in {400, 422}
            assert str(origin) not in rejected.text and secret not in rejected.text
    assert not root.exists()
    assert str(origin) not in caplog.text and secret not in caplog.text


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ('plugin "disabled.module"\n', "PLUGIN_REJECTED"),
        ("; incomplete\n", "LEDGER_SETUP_REQUIRED"),
    ],
)
async def test_identification_never_installs_a_sidecar_or_runs_plugins(
    origin: Path, runtime_factory, text: str, code: str
) -> None:
    seed = origin.parent / "seed"
    (seed / "data/main.beancount").write_text(text)
    _git(seed, "commit", "-am", "broken ledger")
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    before = _git(origin, "rev-parse", BRANCH)
    result = await runtime_factory().execute(_command("identify_binding"))
    assert result["error"]["code"] == code
    assert "disabled.module" not in json.dumps(result)
    assert _git(origin, "rev-parse", BRANCH) == before


async def test_publication_rechecks_mount_after_validation(
    origin: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    original_push = runtime._standalone.push
    moved = origin.parent / "moved.git"

    def swap_then_push(*args):
        origin.rename(moved)
        shutil.copytree(moved, origin)
        return original_push(*args)

    monkeypatch.setattr(runtime._standalone, "push", swap_then_push)
    result = await runtime.execute(_approved(binding, preview))
    assert result["error"]["code"] == "BINDING_MISMATCH"
    for target in (origin, moved):
        assert _git(target, "rev-parse", BRANCH) == preview["base_head_sha"]


async def test_branch_deleted_during_publish_is_never_recreated(
    origin: Path, runtime_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    git = runtime._standalone
    original = git._git

    def delete_before_transport(cwd, *args):
        if args[0] == "push":
            _git(origin, "branch", "-D", BRANCH)
        return original(cwd, *args)

    monkeypatch.setattr(git, "_git", delete_before_transport)
    result = await runtime.execute(_approved(binding, preview))
    assert result["error"]["code"] == "PUBLICATION_CONFLICT"
    assert not _git(origin, "branch", "--list", BRANCH)


async def test_origin_rejection_never_returns_a_local_commit_as_published(
    origin: Path, runtime_factory, caplog: pytest.LogCaptureFixture
) -> None:
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    hook = origin / "hooks/pre-receive"
    hook.write_text("#!/bin/sh\necho private-rejection >&2\nexit 1\n")
    hook.chmod(0o700)
    result = await runtime.execute(_approved(binding, preview))
    assert result["error"]["code"] == "PUSH_REJECTED"
    assert "receipt" not in result
    assert "private-rejection" not in json.dumps(result) + caplog.text
    assert _git(origin, "rev-parse", BRANCH) == preview["base_head_sha"]


def _management(runtime: PrivateLedgerRuntime, approved=None):
    git = runtime._standalone
    assert git
    return manage_ledger(
        runtime._lifecycle, owner="owner", branch=BRANCH, repo_url=git.cache_identity,
        token=None, repository_id=None, entry=git.config.entry_path, approved=approved,
    )


async def test_native_then_explicit_install_and_zero_commit_adoption(
    origin: Path, runtime_factory,
) -> None:
    seed = origin.parent / "seed"
    entry = seed / "data/main.beancount"
    original = b'option "title" "Native"\r\n2020-01-01 open Assets:Cash CNY\r\n'
    entry.write_bytes(original)
    shutil.rmtree(seed / "data/agent_inc")
    _git(seed, "commit", "-am", "native")
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    before = _git(origin, "rev-parse", BRANCH)
    runtime = runtime_factory()
    info = await runtime.execute(_command("identify_binding", management_id=None))
    binding = info["binding"]
    assert info["preflight"]["status"] == "CLEAN"
    assert info["source"]["sidecar_write_dir"] is None
    assert "ledger_query" in info["capabilities"]
    assert "prepare_change_set" not in info["capabilities"]
    common = {"binding": binding, "management_id": None}
    result = await runtime.execute(_command(
        "ledger_query", **common, arguments={"bql": "SELECT account FROM #accounts"},
    ))
    assert result["status"] == "ok" and result["count"] > 0
    status = await runtime.execute(_command("ledger_status", **common))
    assert status["status"] == "ok"
    for name in ("ledger_simulate", "prepare_guide_change", "prepare_change_set"):
        blocked = await runtime.execute(_command(name, **common))
        assert blocked["error"]["code"] == "WRITE_DISABLED"
    plan = _management(runtime)
    assert plan["kind"] == "install" and plan["existing_files"] == []
    assert _git(origin, "rev-parse", BRANCH) == before == plan["head_sha"]
    with pytest.raises(RuntimeProtocolError, match="Recheck"):
        _management(runtime, "0" * 64)
    assert _git(origin, "rev-parse", BRANCH) == before
    published = _management(runtime, plan["digest"])
    after = _git(origin, "rev-parse", BRANCH)
    assert after == published["head_sha"] and before == _git(origin, "rev-parse", BRANCH + "^")
    actual = subprocess.check_output(["git", "show", BRANCH + ":data/main.beancount"], cwd=origin)
    assert actual == original + b'include "agent_inc/main.beancount"\r\n'
    existing = _management(runtime)
    assert existing["kind"] == "adopt" and len(existing["existing_files"]) == 1
    assert _management(runtime, existing["digest"])["head_sha"] == after
    assert _git(origin, "rev-parse", BRANCH) == after
    assert (await runtime.execute(_command(
        "identify_binding", management_id="a" * 32,
    )))["binding"] == binding


@pytest.mark.parametrize("kind", [
    "indirect", "unrelated", "wildcard", "guide", "authored_main", "authored_month",
])
async def test_native_never_claims_an_unrelated_layout(origin, runtime_factory, kind) -> None:
    seed = origin.parent / "seed"
    entry = seed / "data/main.beancount"
    folder = seed / "data/agent_inc"
    if kind.startswith("authored"):
        path = (
            folder / "main.beancount" if kind == "authored_main"
            else next(folder.glob("20*.beancount"))
        )
        path.write_text(path.read_text().split("\n", 1)[1])
    elif kind == "unrelated":
        (folder / "personal.bean").write_text("; private\n")
    elif kind == "guide":
        (folder / "LEDGER.md").write_text("private\n")
    elif kind == "indirect":
        (seed / "data/child.bean").write_bytes(entry.read_bytes())
        entry.write_text('include "child.bean"\n')
    else:
        entry.write_text('include "agent_inc/main*.beancount"\n')
    _git(seed, "add", "data")
    _git(seed, "commit", "-m", "ambiguous")
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    runtime = runtime_factory()
    before = _git(origin, "rev-parse", BRANCH)
    info = await runtime.execute(_command("identify_binding", management_id=None))
    assert info["status"] == "ok" and "guide" not in info
    with pytest.raises(RuntimeProtocolError) as exc:
        _management(runtime)
    assert exc.value.code == "LAYOUT_CONFLICT"
    assert _git(origin, "rev-parse", BRANCH) == before


async def test_reopening_does_not_restore_an_old_approval(origin, runtime_factory) -> None:
    runtime = runtime_factory()
    binding = (await runtime.execute(_command("identify_binding", management_id=None)))["binding"]
    before = _git(origin, "rev-parse", BRANCH)
    preview = await runtime.execute(_command(
        "prepare_change_set", binding=binding, management_id="1" * 32,
        arguments={"operations": OPERATIONS, "expected_head_sha": before},
    ))
    assert preview["action"]["execution_spec"]["runtime_binding"]["management_id"] == "1" * 32
    denied = await runtime.execute(_approved(binding, preview, management_id=None))
    assert denied["error"]["code"] == "WRITE_DISABLED"
    with pytest.raises(RuntimeProtocolError):
        await runtime.execute(_approved(binding, preview, management_id="2" * 32))
    assert _git(origin, "rev-parse", BRANCH) == before


def test_handwritten_files_added_after_activation_are_read_only(ledger_workspace: Path) -> None:
    from agent_core.services.ledger_tools.source import SourceIndex
    from agent_core.services.mutations.sidecar import append, splice
    from agent_core.services.types import LedgerConfig

    config = LedgerConfig(management_id="1" * 32)
    folder = ledger_workspace / "data/agent_inc"
    target = next(folder.glob("20*.beancount"))
    original = target.read_bytes()
    main = folder / "main.beancount"
    main.write_text("; Agent sidecar - auto-managed\n" + main.read_text())
    path = target.relative_to(ledger_workspace).as_posix()
    workspace = str(ledger_workspace)
    index = SourceIndex(workspace, config)
    item = next(i for i in index._table.newest if i.path == path)
    assert not index.get(item.ref).editable
    with pytest.raises(ValueError, match="not marked"):
        append(workspace, "; blocked", config)
    with pytest.raises(ValueError, match="not marked"):
        splice(workspace, path, [(item.start, item.text, "")], config)
    assert target.read_bytes() == original
