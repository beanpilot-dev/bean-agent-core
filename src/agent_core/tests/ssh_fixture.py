"""Disposable OpenSSH server restricted to a single synthetic bare origin."""

from __future__ import annotations

import os
import pwd
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path


def _serve(directory: Path, origin: Path) -> None:
    services = {
        "git-upload-pack '/fixture.git'": "upload-pack",
        "git-receive-pack '/fixture.git'": "receive-pack",
    }
    service = services.get(os.environ.get("SSH_ORIGINAL_COMMAND", ""))
    if not service:
        sys.exit(1)
    if service == "receive-pack" and (directory / "readonly").exists():
        # Simulate a server that explicitly refuses this key for pushes.
        print("Permission denied (publickey).", file=sys.stderr)
        sys.exit(1)
    os.execvpe(
        "git",
        ["git", service, str(origin)],
        {
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        },
    )


@dataclass
class TestRemote:
    env: dict[str, str]
    directory: Path

    def add_key(self, name: str) -> Path:
        path = self.directory / name
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)],
            capture_output=True,
            check=True,
        )
        return path.with_suffix(".pub")

    def rotate(self, name: str) -> None:
        public = self.add_key(name)
        env = {"PATH": os.defpath, "SSH_AUTH_SOCK": self.env["STANDALONE_SSH_AGENT_SOCKET"]}
        subprocess.run(["ssh-add", "-D"], env=env, capture_output=True, check=True)
        subprocess.run(
            ["ssh-add", str(self.directory / name)], env=env, capture_output=True, check=True
        )
        self.env["STANDALONE_SSH_PUBLIC_KEY"] = str(public)
        (self.directory / "authorized").write_text("restrict " + public.read_text())


def _stop(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    process.wait(timeout=5)


@contextmanager
def ssh_origin(origin: Path) -> Iterator[TestRemote]:
    """Supply deployment env for a loopback server and a disposable signing agent."""
    sshd = shutil.which("sshd") or "/usr/sbin/sshd"
    with ExitStack() as stack:
        directory = Path(
            stack.enter_context(tempfile.TemporaryDirectory(dir="/tmp", prefix="bean-ssh-"))
        )
        sock = directory / "agent"
        user = pwd.getpwuid(os.getuid()).pw_name
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        remote = TestRemote(
            {
                "STANDALONE_SSH_URL": f"ssh://{user}@127.0.0.1:{port}/fixture.git",
                "STANDALONE_SSH_HOST_KEY": str(directory / "host.pub"),
                "STANDALONE_SSH_AGENT_SOCKET": str(sock),
            },
            directory,
        )
        remote.add_key("host")
        command = shlex.join(
            [
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                str(directory),
                str(origin.resolve(strict=True)),
            ]
        )
        # The private 0700 fixture directory lives under sticky /tmp, outside
        # the user's home. sshd would otherwise reject that shared ancestor.
        config = directory / "sshd_config"
        config.write_text(f"""\
ListenAddress 127.0.0.1
Port {port}
HostKey {directory}/host
PidFile {directory}/pid
AuthorizedKeysFile {directory}/authorized
StrictModes no
AllowUsers {user}
AuthenticationMethods publickey
PasswordAuthentication no
KbdInteractiveAuthentication no
DisableForwarding yes
PermitTTY no
PermitUserRC no
ForceCommand {command}
""")
        env = {"PATH": os.defpath, "HOME": str(directory)}
        for args in (["ssh-agent", "-D", "-a", str(sock)], [sshd, "-D", "-e", "-f", str(config)]):
            proc = subprocess.Popen(
                args,
                env=env,
                cwd=directory,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            stack.callback(_stop, proc)
            for _ in range(150):
                if proc.poll() is not None:
                    raise RuntimeError(f"{Path(args[0]).name} failed to start")
                if args[0] == "ssh-agent":
                    if sock.is_socket():
                        remote.rotate("deploy")
                        break
                else:
                    with socket.socket() as probe:
                        if probe.connect_ex(("127.0.0.1", port)) == 0:
                            break
                time.sleep(0.02)
            else:
                raise RuntimeError("OpenSSH fixture timed out")
        yield remote


if __name__ == "__main__":
    _serve(Path(sys.argv[1]), Path(sys.argv[2]))
