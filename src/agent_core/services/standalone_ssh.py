"""Deployment-only OpenSSH transport for a single Git source."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .workspace import RepoAuthFailedError

# Require the full scheme, user, host and literal path. In particular there
# are no scp shortcuts, aliases, URL escapes, query strings or shell syntax.
_ENDPOINT = re.compile(
    r"ssh://[A-Za-z0-9_][A-Za-z0-9_.-]*@"
    r"[A-Za-z0-9][A-Za-z0-9.-]*(?::([1-9][0-9]{0,4}))?"
    r"((?:/[A-Za-z0-9_.-]+)+)"
)
_PUBLIC = re.compile(
    rb"(ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa) ([a-zA-Z0-9+/]+=*)"
    rb"(?: [^\r\n]*)?\r?\n?"
)


def _public_key(variable: str) -> bytes:
    path = Path(os.environ.get(variable, ""))
    if not path.is_absolute() or not path.is_file() or path.stat().st_size > 16384:
        raise ValueError("An OpenSSH public key file is required")
    match = _PUBLIC.fullmatch(path.read_bytes())
    if not match:
        raise ValueError("Invalid OpenSSH public key")
    key = b" ".join(match.groups())
    checked = subprocess.run(
        ["ssh-keygen", "-l", "-f", "-"],
        input=key + b"\n",
        capture_output=True,
        env={"PATH": os.defpath},
        timeout=5,
    )
    if checked.returncode:
        raise ValueError("Invalid OpenSSH public key")
    return key


@dataclass(frozen=True, repr=False)
class SshOrigin:
    endpoint: str
    host_key: bytes
    public_key: bytes
    socket: Path
    socket_identity: os.stat_result

    @classmethod
    def from_deployment(cls) -> SshOrigin:
        url = os.environ.get("STANDALONE_SSH_URL", "")
        match = _ENDPOINT.fullmatch(url)
        if (
            not match
            or len(url) > 1024
            or int(match[1] or "22") > 65535
            or any(part in {".", ".."} for part in match[2].split("/"))
        ):
            raise ValueError("A fixed SSH origin is required")
        socket = Path(os.environ.get("STANDALONE_SSH_AGENT_SOCKET", ""))
        if (
            not socket.is_absolute()
            or not socket.is_socket()
            or socket.resolve(strict=True) != socket
            or socket.stat().st_mode & 0o077
            or os.environ.get("SSH_AUTH_SOCK") == str(socket)
        ):
            raise ValueError("A dedicated agent socket is required")
        return cls(
            url,
            _public_key("STANDALONE_SSH_HOST_KEY"),
            _public_key("STANDALONE_SSH_PUBLIC_KEY"),
            socket,
            socket.stat(),
        )

    def _verify_agent(self) -> None:
        # Keep the key selection explicit even during rotations. No default
        # agent, additional identities, or arbitrary replacement of the socket.
        try:
            if not os.path.samestat(self.socket_identity, self.socket.stat()):
                raise ValueError
            result = subprocess.run(
                ["ssh-add", "-L"],
                env={"PATH": os.defpath, "SSH_AUTH_SOCK": str(self.socket)},
                capture_output=True,
                check=True,
                timeout=5,
            )
            keys = result.stdout.splitlines()
            if len(keys) != 1 or keys[0].split()[:2] != self.public_key.split():
                raise ValueError
        except (ValueError, OSError, subprocess.SubprocessError):
            raise RepoAuthFailedError("Dedicated signing agent unavailable") from None

    @contextmanager
    def environment(self, local: dict[str, str]) -> Iterator[dict[str, str]]:
        self._verify_agent()
        # OpenSSH can select an agent-held identity using only its public file.
        # Both files use the exact bytes captured when the binding was built.
        with tempfile.TemporaryDirectory(prefix="bean-ssh-", dir="/tmp") as directory:
            identity = Path(directory) / "identity.pub"
            hosts = Path(directory) / "known_hosts"
            identity.write_bytes(self.public_key + b"\n")
            hosts.write_bytes(b"beanpilot-origin " + self.host_key + b"\n")
            options = [
                "ssh",
                "-F",
                os.devnull,
                "-T",
                "-i",
                str(identity),
                "-oBatchMode=yes",
                "-oIdentitiesOnly=yes",
                "-oIdentityAgent=SSH_AUTH_SOCK",
                "-oPreferredAuthentications=publickey",
                "-oForwardAgent=no",
                "-oClearAllForwardings=yes",
                "-oConnectTimeout=10",
                "-oHostKeyAlias=beanpilot-origin",
                "-oStrictHostKeyChecking=yes",
                "-oUserKnownHostsFile=" + str(hosts),
                "-oGlobalKnownHostsFile=" + os.devnull,
                "-oUpdateHostKeys=no",
            ]
            yield {
                **local,
                "GIT_ALLOW_PROTOCOL": "ssh",
                "GIT_SSH_VARIANT": "ssh",
                "GIT_SSH_COMMAND": shlex.join(options),
                "SSH_AUTH_SOCK": str(self.socket),
            }
