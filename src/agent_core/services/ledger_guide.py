"""One bounded, opt-in Markdown document in the configured sidecar.

All reads use the verified Git tree. The working copy is only used to stage
an exact change in an isolated runtime workspace.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .approvals.contracts import PendingActionService
from .beancount import Beancount
from .mutations.sidecar import _require_sidecar_path
from .runtime_protocol import RuntimeProtocolError
from .standalone_review import StandaloneReview
from .types import LedgerConfig

MARKER = "<!-- BeanPilot guide v1 -->"
MAX_BYTES = 8192
MAX_RULE = 500
_LOCAL_ENV = {
    "PATH": os.defpath,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_NO_REPLACE_OBJECTS": "1",
    "GIT_ALLOW_PROTOCOL": "",
    "GIT_TERMINAL_PROMPT": "0",
}


class _GuideError(Exception):
    """Fixed reasons only. Do not copy repository text into errors."""


def _target(workspace: str, config: LedgerConfig) -> str:
    path = f"{config.sidecar_write_dir}/LEDGER.md"
    if (
        config.sidecar_write_dir == "."
        or path == config.entry_path
        or ".git" in path.lower().split("/")
        or "\\" in path
        or any(ord(char) < 32 for char in path)
    ):
        raise _GuideError("invalid_file")
    try:
        return _require_sidecar_path(workspace, path, config, guide=True)
    except (ValueError, OSError):
        raise _GuideError("invalid_file") from None


def _git(workspace: str, env: dict[str, str] | None, *args: str) -> bytes:
    try:
        return subprocess.run(
            ["git", "--literal-pathspecs", *args],
            cwd=workspace,
            env=env or _LOCAL_ENV,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        raise _GuideError("invalid_file") from None


def hosted_chat_binding(
    workspace: str, owner: str | None, repo_url: str, config: LedgerConfig | None,
) -> dict[str, Any] | None:
    """Bind the entire snapshot, including preferences outside the transaction write set."""
    if not owner or not repo_url:
        return None
    try:
        head, ref = _git(
            workspace, None, "rev-parse", "HEAD", "--symbolic-full-name", "HEAD"
        ).decode().splitlines()
    except (_GuideError, ValueError):
        return None
    if not re.fullmatch(r"[a-f0-9]{40}", head) or not ref.startswith("refs/heads/"):
        return None
    return {
        "owner": owner,
        "branch": ref.removeprefix("refs/heads/"),
        "base_head_sha": head,
        "ledger": asdict(config or LedgerConfig()),
        "source_digest": hashlib.sha256(repo_url.encode()).hexdigest(),
    }


def bind_hosted_preview(
    action: dict[str, Any], binding: dict[str, Any],
) -> dict[str, Any]:
    """Issue a final approval contract before the original tool output leaves Core."""
    if PendingActionService.verify_pending_action(action):
        raise ValueError("Invalid chat preview")
    return asdict(PendingActionService.create_pending_action(
        action_type=action["action_type"],
        execution_spec={**action["execution_spec"], "guide_binding": binding},
        display=action["display"],
        validation=action["validation"],
        continue_after_approval=action["continue_after_approval"],
        continuation_reason=action["continuation_reason"],
        next_intent_summary=action["next_intent_summary"],
    ))


def _blob(
    workspace: str, target: str, head_sha: str, env: dict[str, str] | None
) -> bytes | None:
    if not re.fullmatch(r"[a-f0-9]{40}", head_sha):
        raise _GuideError("invalid_file")
    # Consult only the freshly checked-out index. Never invoke a clean or
    # smudge filter, including for a first creation under a wildcard rule.
    attr = _git(workspace, env, "check-attr", "--cached", "-z", "filter", "--", target)
    if attr.split(b"\0")[2:3] not in ([b"unspecified"], [b"unset"]):
        raise _GuideError("invalid_file")
    entry = _git(workspace, env, "ls-tree", "-z", "-l", head_sha, "--", target)
    if not entry:
        return None
    meta, _, name = entry.partition(b"\t")
    fields = meta.split()
    if (
        len(fields) != 4
        or fields[:2] != [b"100644", b"blob"]
        or name != target.encode() + b"\0"
    ):
        raise _GuideError("invalid_file")
    if int(fields[3]) > MAX_BYTES:
        raise _GuideError("too_large")
    return _git(workspace, env, "cat-file", "blob", fields[2].decode("ascii"))


def _safe_char(char: str) -> bool:
    return unicodedata.category(char) not in {"Cc", "Cs", "Zl", "Zp"} and (
        unicodedata.bidirectional(char)
        not in {"LRE", "RLE", "LRO", "RLO", "PDF", "LRI", "RLI", "FSI", "PDI"}
    )


def _body(raw: bytes) -> str:
    marker, _, rest = raw.partition(b"\n")
    if marker.removesuffix(b"\r") != MARKER.encode():
        if marker.startswith(b"<!-- BeanPilot guide "):
            raise _GuideError("unsupported_version")
        raise _GuideError("unmarked")
    try:
        text = rest.decode("utf-8")
    except UnicodeError:
        raise _GuideError("invalid_text") from None
    if not all(c in "\n\t" or _safe_char(c) for c in text.replace("\r\n", "\n")):
        raise _GuideError("invalid_text")
    return text


def _digest(raw: bytes | None) -> str | None:
    return hashlib.sha256(raw).hexdigest() if raw is not None else None


def read_guide(
    workspace: str,
    config: LedgerConfig,
    head_sha: str,
    *,
    include: bool = False,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Explicit reads distinguish a free target from a read-only document."""
    absent: dict[str, Any] = {"version": 1, "state": "absent"}
    try:
        target = _target(workspace, config)
        raw = _blob(workspace, target, head_sha, env)
        if raw is None:
            if include:
                path = Path(workspace, target)
                absent["editable"] = path.parent.is_dir() and not path.exists()
            return absent
        text = _body(raw)
    except _GuideError as error:
        unavailable = absent if str(error) == "unmarked" else {
            "version": 1, "state": "rejected", "reason": str(error),
        }
        if include:
            unavailable["editable"] = False
        return unavailable
    result: dict[str, Any] = {
        "version": 1,
        "state": "available",
        "digest": _digest(raw),
    }
    if include:
        result["text"] = text
        result["editable"] = _rule_index(text.splitlines()) is not None
    return result


def _rule(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_RULE
        and value == value.strip()
        and not value.startswith("- ")
        and all(_safe_char(c) for c in value)
    )


def parse_change(arguments: dict[str, Any]) -> dict[str, str]:
    fields = {
        "add": {"after"},
        "replace": {"before", "after"},
        "remove": {"before"},
        "clear": set(),
    }
    action = arguments.get("action")
    if (
        not isinstance(action, str)
        or action not in fields
        or set(arguments) != {"action"} | fields[action]
        or not all(_rule(arguments[k]) for k in fields[action])
    ):
        raise RuntimeProtocolError("INVALID_ARGUMENTS", "invalid ledger memory change")
    return dict(arguments)


def _rule_index(body_lines: list[str]) -> dict[str, int] | None:
    """Map unique bullets to their line in the full v1 document (marker at 0)."""
    rules: dict[str, int] = {}
    for index, line in enumerate(body_lines, 1):
        content = line.rstrip("\r\n")
        if not content or re.match(r"^#{1,6} .+", content):
            continue
        if not content.startswith("- ") or not _rule(content[2:]) or content[2:] in rules:
            return None
        rules[content[2:]] = index
    return rules


def _edit(raw: bytes | None, command: dict[str, str]) -> bytes | None:
    """Replace only an exact bullet and preserve other bytes and line endings."""
    action = command["action"]
    before, after = command.get("before"), command.get("after")
    if raw is not None:
        _body(raw)
    text = raw.decode("utf-8") if raw is not None else f"{MARKER}\n# Ledger preferences\n\n"
    newline = "\r\n" if "\r\n" in text else "\n"
    lines: list[str] = list(text.splitlines(keepends=True))
    rules = _rule_index(lines[1:])
    if rules is None:
        raise RuntimeProtocolError("GUIDE_CONFLICT", "ledger memory is ambiguous")

    if action == "clear":
        return None
    if before is not None and before not in rules:
        raise RuntimeProtocolError("GUIDE_CONFLICT", "original rule was not found")
    if after in rules:
        if before is None or before == after:
            return raw
        raise RuntimeProtocolError("GUIDE_CONFLICT", "the replacement rule already exists")
    if before is None:
        # A document can have dedicated sections for exceptions and missing
        # data. Never silently place a new convention in the final section.
        index = next(
            (i for i, line in enumerate(lines[1:], 1) if line.startswith("##")),
            len(lines),
        )
        if index == len(lines) and not text.endswith("\n"):
            lines[-1] += newline
        lines.insert(index, f"- {after}{newline}")
    elif after is None:
        if len(rules) == 1:
            return None
        lines.pop(rules[before])
    else:
        index = rules[before]
        lines[index] = "- " + after + lines[index][len(before) + 2:]
    result = "".join(lines).encode()
    if len(result) > MAX_BYTES:
        raise RuntimeProtocolError("INPUT_TOO_LARGE", "ledger memory exceeds size limit")
    _body(result)
    return result


def is_guide_draft(text: str | None, command: dict[str, str]) -> bool:
    """Check a parsed suggestion against the turn's body without any Git access.

    Preparation repeats the edit on the actual blob, including its original
    marker line ending, before sealing the exact bytes and size.
    """
    raw = None if text is None else f"{MARKER}\n{text}".encode()
    try:
        return _edit(raw, command) != raw
    except (_GuideError, RuntimeProtocolError):
        return False


def _write(path: Path, raw: bytes | None) -> None:
    # Never follow or truncate an existing target, including hard links.
    if raw is None:
        path.unlink(missing_ok=True)
        return
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        scratch = Path(temp, "guide")
        scratch.write_bytes(raw)
        scratch.replace(path)


@dataclass(frozen=True)
class GuideChange:
    target: str
    command: dict[str, str]
    old: bytes | None
    new: bytes | None
    undo_parent_sha: str | None = None

    @property
    def plan(self) -> dict[str, Any]:
        return {
            "kind": "guide_change",
            "target_file": self.target,
            **({"undo_parent_sha": self.undo_parent_sha} if self.undo_parent_sha else {}),
            **self.command,
            "old_digest": _digest(self.old),
            "new_digest": _digest(self.new),
        }

    @property
    def summary(self) -> dict[str, Any]:
        return {
            **self.command,
            "old_digest": _digest(self.old),
            "new_digest": _digest(self.new),
            "created": self.old is None,
            "deleted": self.new is None,
        }

    def apply(
        self,
        workspace: str,
        config: LedgerConfig,
        head: str,
        review: StandaloneReview,
        env: dict[str, str] | None,
        repo_url: str = "",
        token: str | None = None,
    ) -> dict[str, Any]:
        """Run the same final checks for ephemeral preview and approved publication."""
        try:
            path = Path(workspace, _target(workspace, config))
            if (
                self.target != path.relative_to(workspace).as_posix()
                or not path.parent.is_dir()
                or _git(workspace, env, "rev-parse", "HEAD").strip() != head.encode()
            ):
                raise _GuideError("invalid_file")
            # A pre-staged change would enlarge the approved write set.
            _git(workspace, env, "diff", "--cached", "--quiet", head)
            if self.old is None:
                if path.exists():
                    raise _GuideError("invalid_file")
            elif (
                not path.is_file()
                or path.stat().st_size != len(self.old)
                or path.read_bytes() != self.old
            ):
                raise _GuideError("invalid_file")
            published = False
            _write(path, self.new)
            try:
                Beancount.invalidate_workspace(workspace)
                clean, _ = Beancount.bean_check(workspace, config)
                if not clean:
                    raise RuntimeProtocolError("LEDGER_INVALID", "ledger validation failed")
                if _target(workspace, config) != self.target or (
                    path.exists() if self.new is None else path.read_bytes() != self.new
                ):
                    raise _GuideError("invalid_file")
                result = review.commit_and_push(
                    workspace, "Update ledger preferences", repo_url, token, [self.target]
                )
                published = bool(
                    result.get("ok")
                    and result.get("commit_sha")
                    and not str(result.get("push")).startswith("PUSH_FAILED")
                )
                return result
            finally:
                # Restore previews and failed attempts only. A successful
                # publication must not be masked by a local cleanup failure.
                if not published and _target(workspace, config) == self.target:
                    _write(path, self.old)
                Beancount.invalidate_workspace(workspace)
        except (OSError, _GuideError):
            raise RuntimeProtocolError(
                "VALIDATION_FAILED", "ledger memory could not be validated"
            ) from None


def prepare_guide(
    workspace: str,
    config: LedgerConfig,
    head: str,
    arguments: dict[str, Any],
    env: dict[str, str] | None,
) -> GuideChange | None:
    args = arguments.copy()
    undo_parent = args.pop("undo_parent_sha", None)
    command = parse_change(args)
    try:
        target = _target(workspace, config)
        original = _blob(workspace, target, head, env)
        if "undo_parent_sha" not in arguments:
            updated = _edit(original, command)
        else:
            # Only the immediate parent may be restored. Replaying the original
            # one-rule edit must reproduce today's file byte for byte. A normal
            # add would move a removed exception to the general rules section.
            if (
                not isinstance(undo_parent, str)
                or not re.fullmatch(r"[a-f0-9]{40}", undo_parent)
                or command["action"] == "clear"
                or _git(workspace, env, "rev-list", "--parents", "-1", head).split()
                != [head.encode(), undo_parent.encode()]
            ):
                raise _GuideError("invalid_file")
            updated = _blob(workspace, target, undo_parent, env)
            inverse = {"action": {"add": "remove", "remove": "add", "replace": "replace"}[
                command["action"]
            ]}
            if "after" in command:
                inverse["before"] = command["after"]
            if "before" in command:
                inverse["after"] = command["before"]
            if _edit(updated, inverse) != original:
                raise _GuideError("invalid_file")
    except _GuideError:
        raise RuntimeProtocolError(
            "GUIDE_UNAVAILABLE", "ledger memory cannot be edited"
        ) from None
    if updated == original:
        return None
    return GuideChange(target, command, original, updated, undo_parent)


def guide_review(
    change: GuideChange, env: dict[str, str] | None, **kwargs: Any
) -> StandaloneReview:
    return StandaloneReview(
        env or _LOCAL_ENV,
        deleted_path=change.target if change.new is None else None,
        **kwargs,
    )
