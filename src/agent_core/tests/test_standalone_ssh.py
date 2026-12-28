"""Pin OpenSSH end to end using only loopback, disposable keys and test ledgers."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_core.services.beancount import Beancount
from agent_core.services.runtime import RuntimeProtocolError
from agent_core.services.standalone_git import StandaloneGitService
from agent_core.services.workspace import RepoAuthFailedError, RepoUnreachableError

from . import test_standalone_runtime as local
from .ssh_fixture import ssh_origin
from .test_standalone_runtime import BRANCH, _approved, _command, _git, _prepare

origin = local.origin
runtime_factory = local.runtime_factory


@pytest.fixture
def peer(origin: Path, monkeypatch: pytest.MonkeyPatch):
    if not (shutil.which("sshd") or Path("/usr/sbin/sshd").is_file()):
        pytest.skip("OpenSSH server is required for loopback integration tests")
    with ssh_origin(origin) as remote:
        monkeypatch.delenv("STANDALONE_REPO_PATH")
        for key, value in remote.env.items():
            monkeypatch.setenv(key, value)
        yield remote


def test_endpoint_is_selected_only_by_deployment(origin: Path, monkeypatch: pytest.MonkeyPatch):
    for value in [
        "https://git.example.test/a.git",
        "git@git.example.test:a.git",
        "ssh://-wrong@git.example.test/a.git",
        "ssh://git@git.example.test:65536/a.git",
        "ssh://git@git.example.test/a/../b.git",
        "ssh://git@git.example.test/a.git?ref=other",
        "ssh://git@git.example.test/a%20b.git",
        "ssh://git@git.example.test//a.git",
        "ssh://git@git.example.test/a\nb.git",
        "ssh://git@git.example.test/a.git",
    ]:
        with monkeypatch.context() as settings:
            settings.setenv("STANDALONE_SSH_URL", value)
            with pytest.raises(ValueError, match="exactly one"):
                StandaloneGitService.from_deployment()
            settings.delenv("STANDALONE_REPO_PATH")
            with pytest.raises(ValueError, match="SSH configuration"):
                StandaloneGitService.from_deployment()


async def test_parity_and_pinned_target(
    peer, origin: Path, tmp_path: Path, runtime_factory, monkeypatch, caplog
):
    with monkeypatch.context() as settings:
        for key in peer.env:
            settings.delenv(key)
        settings.setenv("STANDALONE_REPO_PATH", str(origin))
        local_binding, local_preview = await _prepare(runtime_factory())

    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.ssh.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "never")
    monkeypatch.setenv("GIT_SSH_COMMAND", "false")
    monkeypatch.setenv("SSH_AUTH_SOCK", str(tmp_path / "unrelated"))
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    assert binding["source_id"] != local_binding["source_id"]
    assert preview["review"] == local_preview["review"]
    before = _git(origin, "rev-parse", BRANCH)
    assert before == local_preview["base_head_sha"] == preview["base_head_sha"]
    report = await runtime.execute(
        _command(
            "ledger_query",
            binding=binding,
            arguments={"bql": "SELECT account, sum(position) GROUP BY account"},
        )
    )
    assert report["status"] == "ok" and report["count"] > 0
    with pytest.raises(RuntimeProtocolError, match="binding changed"):
        await runtime.execute(_approved(local_binding, local_preview))

    approved = _approved(binding, preview)
    result = await runtime.execute(approved)
    assert result["status"] == "ok", result.get("error", {}).get("code")
    after = _git(origin, "rev-parse", BRANCH)
    assert result["receipt"]["commit_sha"] == after
    assert _git(origin, "rev-parse", BRANCH + "^") == before
    assert preview["review"]["diff"].strip() == _git(
        origin, "diff", "--text", "--full-index", "--no-renames", before, after
    )
    checkout = tmp_path / "checkout"
    _git(tmp_path, "clone", "-b", BRANCH, str(origin), str(checkout))
    assert Beancount.bean_check(str(checkout), runtime._standalone.config)[0]
    assert (await runtime.execute(approved))["error"]["code"] == "CONCURRENT_REVISION"
    assert after == _git(origin, "rev-parse", BRANCH)
    for private in peer.env.values():
        assert private not in json.dumps([preview, result, binding]) + caplog.text
    for cache in (tmp_path / "cache").rglob(".git"):
        assert not _git(cache.parent, "remote")


async def test_host_key_pinning_and_grant_rotation(
    peer, origin: Path, runtime_factory, monkeypatch, caplog
):
    initial = runtime_factory()
    binding, preview = await _prepare(initial)
    with monkeypatch.context() as config:
        config.setenv("STANDALONE_SSH_HOST_KEY", str(peer.add_key("other")))
        unknown = runtime_factory()
        assert unknown._standalone.binding.source_id != binding["source_id"]
        response = await unknown.execute(_command("identify_binding"))
        assert response["error"]["code"] == "REPO_UNREACHABLE"
        with pytest.raises(RuntimeProtocolError):
            await unknown.execute(_approved(binding, preview))
    with monkeypatch.context() as config:
        config.setenv("STANDALONE_SSH_URL", peer.env["STANDALONE_SSH_URL"] + ".other")
        other = runtime_factory()
        assert other._standalone.binding.source_id != binding["source_id"]
        assert (await other.execute(_command("identify_binding")))["status"] == "error"
    with monkeypatch.context() as config:
        config.setenv("SSH_AUTH_SOCK", peer.env["STANDALONE_SSH_AGENT_SOCKET"])
        with pytest.raises(ValueError):
            runtime_factory()

    (peer.directory / "authorized").write_text("")
    denied = await initial.execute(_command("preflight", binding=binding))
    assert denied["error"]["code"] == "REPO_AUTH_FAILED"
    peer.rotate("replacement")
    denied = await initial.execute(_approved(binding, preview))
    assert denied["error"]["code"] == "REPO_AUTH_FAILED"
    monkeypatch.setenv("STANDALONE_SSH_PUBLIC_KEY", peer.env["STANDALONE_SSH_PUBLIC_KEY"])
    replacement = runtime_factory()
    current = await replacement.execute(_command("preflight", binding=binding))
    assert current["binding"] == binding
    assert current["head_sha"] == _git(origin, "rev-parse", BRANCH) == preview["base_head_sha"]
    with pytest.raises(RuntimeProtocolError) as caught:
        await replacement.execute(_approved(binding, preview))
    assert caught.value.code == "PROPOSAL_INTEGRITY_FAILED"
    assert str(peer.directory) not in json.dumps([response, denied]) + caplog.text

    peer.add_key("unrelated")
    subprocess.run(
        ["ssh-add", str(peer.directory / "unrelated")],
        check=True,
        env={"SSH_AUTH_SOCK": peer.env["STANDALONE_SSH_AGENT_SOCKET"]},
        capture_output=True,
    )
    with pytest.raises(RepoAuthFailedError):
        replacement._standalone.fetch_reset(
            "/unused", replacement._standalone.cache_identity, branch=BRANCH
        )


@pytest.mark.parametrize("reason", ["readonly", "hook", "branch"])
async def test_refusals_never_publish_cached_work(
    peer, origin: Path, runtime_factory, monkeypatch, reason: str, caplog
):
    runtime = runtime_factory()
    if reason == "readonly":
        (peer.directory / "readonly").touch()
    if reason == "hook":
        hook = origin / "hooks/pre-receive"
        hook.write_text("#!/bin/sh\necho private-rejection >&2\nexit 1\n")
        hook.chmod(0o700)
    binding, preview = await _prepare(runtime)
    published = preview["base_head_sha"]
    if reason == "branch":
        transport = runtime._standalone._git

        def advance(cwd, *args):
            nonlocal published
            if args[0] == "push":
                seed = origin.parent / "seed"
                _git(seed, "commit", "--allow-empty", "-m", "other writer")
                _git(seed, "push", "origin", "HEAD:" + BRANCH)
                published = _git(origin, "rev-parse", BRANCH)
            return transport(cwd, *args)

        monkeypatch.setattr(runtime._standalone, "_git", advance)
    failure = await runtime.execute(_approved(binding, preview))
    expected = "PUBLICATION_CONFLICT" if reason == "branch" else "PUSH_REJECTED"
    assert failure["error"]["code"] == expected
    assert not failure["error"]["retryable"]
    assert "private-rejection" not in json.dumps(failure) + caplog.text
    assert "receipt" not in failure and _git(origin, "rev-parse", BRANCH) == published


@pytest.mark.parametrize("outcome", ["visible", "disconnected", "not_published"])
async def test_lost_push_response_gets_one_read_only_check(
    peer, origin: Path, runtime_factory, monkeypatch, outcome: str
):
    runtime = runtime_factory()
    binding, preview = await _prepare(runtime)
    transport = runtime._standalone._git
    attempts = []

    def interrupted(cwd, *args):
        if args[0] in {"push", "ls-remote"}:
            attempts.append(args[0])
        if args[0] == "push":
            if outcome != "not_published":
                transport(cwd, *args)
            if outcome == "disconnected":
                (peer.directory / "authorized").write_text("")
            raise RepoUnreachableError("Lost connection")
        return transport(cwd, *args)

    monkeypatch.setattr(runtime._standalone, "_git", interrupted)
    result = await runtime.execute(_approved(binding, preview))
    assert attempts == ["push", "ls-remote"]
    sha = _git(origin, "rev-parse", BRANCH)
    assert (sha == preview["base_head_sha"]) is (outcome == "not_published")
    if outcome == "visible":
        assert result["receipt"]["commit_sha"] == sha
    else:
        assert result["error"]["code"] == "PUBLICATION_UNCONFIRMED"
        assert not result["error"]["retryable"]
        assert "receipt" not in result


async def test_read_first_ssh_never_probes_with_a_push(peer, origin, runtime_factory):
    seed = origin.parent / "seed"
    (seed / "data/main.beancount").write_text("2025-01-01 open Assets:Cash CNY\n")
    shutil.rmtree(seed / "data/agent_inc")
    _git(seed, "commit", "-am", "native")
    _git(seed, "push", "origin", "HEAD:" + BRANCH)
    (peer.directory / "readonly").touch()
    before = _git(origin, "rev-parse", BRANCH)
    runtime = runtime_factory()
    for _ in range(2):
        info = await runtime.execute(_command("identify_binding", management_id=None))
        assert info["status"] == "ok" and info["source"]["kind"] == "ssh"
        assert info["source"]["write_access"] == "unknown"
        assert "prepare_change_set" not in info["capabilities"]
        result = await runtime.execute(_command(
            "ledger_query", binding=info["binding"], management_id=None,
            arguments={"bql": "SELECT account FROM #accounts"},
        ))
        assert result["count"] > 0
    preview = local._management(runtime)
    assert preview["kind"] == "install" and preview["head_sha"] == before
    assert _git(origin, "rev-parse", BRANCH) == before
    with pytest.raises(RuntimeProtocolError) as failure:
        local._management(runtime, preview["digest"])
    assert failure.value.code in {"PUSH_REJECTED", "REPO_AUTH_FAILED", "PUBLICATION_UNCONFIRMED"}
    assert _git(origin, "rev-parse", BRANCH) == before
    (peer.directory / "readonly").unlink()
    configured = local._management(runtime, preview["digest"])
    assert configured["head_sha"] == _git(origin, "rev-parse", BRANCH)
    assert _git(origin, "rev-parse", BRANCH + "^") == before
    (peer.directory / "readonly").touch()
    adopted = local._management(runtime)
    assert adopted["kind"] == "adopt"
    assert local._management(runtime, adopted["digest"])["head_sha"] == configured["head_sha"]
