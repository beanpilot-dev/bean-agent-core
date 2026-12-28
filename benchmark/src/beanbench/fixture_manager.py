"""Run local agent workers in isolated process environments and disposable Git fixtures."""

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import httpx


def _git(directory: Path, *args: str) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=directory,
        capture_output=True,
        check=True,
        timeout=10,
        env={"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "HOME": str(directory.parent)},
    ).stdout


@dataclass
class Fixture:
    port: int
    path: Path
    original: bytes
    channel: socket.socket
    timings: dict
    sidecars: dict[str, str]

    def unchanged(self) -> bool:
        return _git(self.path, "rev-parse", "HEAD") == self.original and not _git(
            self.path, "status", "--porcelain", "--untracked-files=all", "--ignored"
        )

    def observe(self) -> dict:
        evidence = json.loads(self.channel.recv(65536))
        if evidence.get("approvals"):
            # Never persist these files or trust a path from model output.
            evidence["originals"] = self.sidecars
            evidence["head"] = self.original.decode().strip()
        return evidence


def stop_agent_core(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=2)


@contextlib.contextmanager
def fixture_context(
    fixture_dir: Path,
    env: dict[str, str],
    *,
    root: Path,
    python: Path,
    fixed_clock: str,
    expected: dict | None = None,
    guide: Path | None = None,
) -> Iterator[Fixture]:
    if not python.is_absolute() or not root.is_absolute():
        raise ValueError("absolute runtime paths required")
    start = time.monotonic()
    with (
        tempfile.TemporaryDirectory(prefix="beanbench-") as directory,
        socket.socket() as listener,
        contextlib.ExitStack() as stack,
    ):
        path = Path(directory) / "ledger"
        shutil.copytree(fixture_dir, path)
        if guide is not None:
            # Only the selected document is visible in the fixture's initial Git tree.
            shutil.copyfile(guide, path / "data/agent_inc/LEDGER.md")
        _git(path, "init", "-q", "-b", "main")
        _git(path, "add", ".")
        _git(
            path,
            "-c",
            "user.name=BeanBench",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "fixture",
        )
        channel, child = socket.socketpair(type=socket.SOCK_DGRAM)
        stack.enter_context(channel)
        stack.enter_context(child)
        listener.bind(("127.0.0.1", 0))
        fixture = Fixture(
            listener.getsockname()[1], path, _git(path, "rev-parse", "HEAD"), channel, {},
            {
                str(file.relative_to(path)): file.read_text()
                for file in (path / "data/agent_inc").glob("*.beancount")
                if file.is_file() and not file.is_symlink()
            },
        )
        worker_env = {
            "PATH": f"{python.parent}:{os.defpath}",
            "HOME": directory,
            "TMPDIR": directory,
            "AGENT_MODE": "local",
            "LOCAL_REPO_URL": str(path),
            "PYTHON_DOTENV_DISABLED": "1",
            "LANGFUSE_ENABLED": "false",
            **env,
        }
        launched = time.monotonic()
        fixture.timings["fixture_ms"] = round((launched - start) * 1000)
        proc = subprocess.Popen(
            [
                str(python),
                "-I",
                "-B",
                str(Path(__file__).with_name("agent_probe.py")),
                str(root.resolve()),
                str(child.fileno()),
                str(listener.fileno()),
                fixed_clock,
                "paired" if expected else "single",
            ],
            cwd=directory,
            env=worker_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            pass_fds=(child.fileno(), listener.fileno()),
            start_new_session=True,
        )
        stack.callback(stop_agent_core, proc)
        child.close()
        listener.close()
        channel.settimeout(0.2)
        while True:
            if proc.poll() is not None or time.monotonic() - launched > 30:
                raise RuntimeError("worker startup failed")
            try:
                hello = fixture.observe()
                break
            except TimeoutError:
                continue
        channel.settimeout(2)
        if expected and hello.get("identity") != expected:
            raise ValueError("runtime identity mismatch")
        if not hello.get("ready"):
            raise RuntimeError("bad worker handshake")
        with httpx.Client(trust_env=False) as client:
            while time.monotonic() - launched < 30 and proc.poll() is None:
                try:
                    if (
                        client.get(f"http://127.0.0.1:{fixture.port}/health", timeout=1).status_code
                        == 200
                    ):
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.05)
            else:
                raise RuntimeError("worker unavailable")
        fixture.timings["startup_ms"] = round((time.monotonic() - launched) * 1000)
        yield fixture
        cleanup = time.monotonic()
    fixture.timings["cleanup_ms"] = round((time.monotonic() - cleanup) * 1000)
