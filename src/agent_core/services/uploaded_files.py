"""Validate bounded attachments and manage request-scoped ephemeral attachment files."""

from __future__ import annotations

import base64
import binascii
import io
import os
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_ATTACHMENT_COUNT = 5
MAX_ATTACHMENT_BYTES = 2 * 1024 * 1024
MAX_TOTAL_ATTACHMENT_BYTES = 10 * 1024 * 1024
TEXT_EXTENSIONS = {".txt", ".json", ".xml", ".csv", ".md"}
IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

MANIFEST_PREVIEW_MAX_LINES = 20
MANIFEST_PREVIEW_MAX_CHARS = 2_000
READ_DEFAULT_LIMIT_LINES = 100
READ_MAX_LIMIT_LINES = 200
READ_MAX_CHARS = 16_000
SEARCH_DEFAULT_MAX_MATCHES = 20
SEARCH_MAX_MATCHES = 50
SEARCH_MAX_SNIPPET_CHARS = 300


@dataclass(frozen=True)
class UploadedFile:
    filename: str
    content: bytes


@dataclass(frozen=True)
class _TextAttachmentRecord:
    attachment_id: str
    filename: str
    extension: str
    byte_size: int
    line_count: int
    file_path: Path


def _split_lines(text: str) -> list[str]:
    return [line.rstrip("\r\n") for line in io.StringIO(text, newline=None)]


def _validate_uploaded_file(file: UploadedFile) -> tuple[str, str, str]:
    """Validate one uploaded file and return (kind, decoded_text_or_mime, suffix)."""
    suffix = Path(file.filename).suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        text = file.content.decode("utf-8-sig", errors="strict")
        if "\x00" in text:
            raise ValueError("Invalid text attachment")
        return "text", text, suffix
    mime = IMAGE_TYPES.get(suffix)
    valid = (
        suffix == ".png"
        and file.content.startswith(b"\x89PNG\r\n\x1a\n")
        or suffix in {".jpg", ".jpeg"}
        and file.content.startswith(b"\xff\xd8\xff")
        or suffix == ".webp"
        and file.content.startswith(b"RIFF")
        and file.content[8:12] == b"WEBP"
    )
    if not mime or not valid:
        raise ValueError("Unsupported attachment format")
    return "image", mime, suffix


def _build_head_preview(lines: list[str]) -> tuple[str, int, bool]:
    preview_lines: list[str] = []
    char_count = 0
    truncated = False
    for line in lines[:MANIFEST_PREVIEW_MAX_LINES]:
        sep = 1 if preview_lines else 0
        remaining = MANIFEST_PREVIEW_MAX_CHARS - char_count - sep
        if remaining <= 0:
            truncated = True
            break
        if len(line) > remaining:
            preview_lines.append(line[:remaining])
            truncated = True
            break
        preview_lines.append(line)
        char_count += sep + len(line)
    if len(lines) > len(preview_lines):
        truncated = True
    return "\n".join(preview_lines), len(preview_lines), truncated


def _format_text_manifest_block(
    *,
    attachment_id: str,
    label: str,
    suffix: str,
    byte_size: int,
    lines: list[str],
) -> dict[str, str]:
    preview, shown_lines, truncated = _build_head_preview(lines)
    total_lines = len(lines)
    if total_lines == 0:
        preview_summary = "0 lines (empty)"
    elif truncated:
        preview_summary = (
            f"lines 1-{shown_lines} of {total_lines} "
            f'(truncated; use attachment_read or attachment_search with '
            f'attachment_id="{attachment_id}" to inspect more)'
        )
    else:
        preview_summary = (
            f"lines 1-{shown_lines} of {total_lines} "
            f'(complete; attachment_read and attachment_search also accept '
            f'attachment_id="{attachment_id}")'
        )
    body = f"{preview}\n" if preview else ""
    return {
        "type": "text",
        "text": (
            "[Attachment manifest]\n"
            f"attachment_id: {attachment_id}\n"
            f"filename: {label}\n"
            f"extension: {suffix}\n"
            f"size_bytes: {byte_size}\n"
            f"total_lines: {total_lines}\n"
            f"preview: {preview_summary}\n"
            "--- head preview ---\n"
            f"{body}"
            "[End attachment manifest]"
        ),
    }


def _snippet_for_match(line: str, needle_folded: str) -> str:
    if len(line) <= SEARCH_MAX_SNIPPET_CHARS:
        return line
    idx = line.casefold().find(needle_folded)
    if idx < 0:
        idx = 0
    else:
        idx = min(idx, len(line) - 1)
    half = SEARCH_MAX_SNIPPET_CHARS // 2
    start = max(0, idx - half)
    end = min(len(line), start + SEARCH_MAX_SNIPPET_CHARS)
    start = max(0, end - SEARCH_MAX_SNIPPET_CHARS)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(line) else ""
    budget = SEARCH_MAX_SNIPPET_CHARS - len(prefix) - len(suffix)
    if end == len(line):
        inner_start = max(0, len(line) - budget)
        inner_end = len(line)
    else:
        inner_start = start
        inner_end = min(len(line), start + budget)
    return f"{prefix}{line[inner_start:inner_end]}{suffix}"


def _not_found_error(attachment_id: Any) -> dict[str, Any]:
    return {
        "status": "ERROR",
        "error_code": "ATTACHMENT_NOT_FOUND",
        "error": "Attachment was not found for this turn",
        "attachment_id": attachment_id if isinstance(attachment_id, str) else "",
    }


def attachment_block(file: UploadedFile, index: int) -> dict[str, Any]:
    """Treat text as data, returning a compact manifest block or image data URL."""
    kind, value, suffix = _validate_uploaded_file(file)
    label = f"attachment-{index}{suffix}"
    if kind == "text":
        return _format_text_manifest_block(
            attachment_id=f"att_{index}",
            label=label,
            suffix=suffix,
            byte_size=len(file.content),
            lines=_split_lines(value),
        )
    encoded = base64.b64encode(file.content).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{value};base64,{encoded}"}}


def decode_uploaded_files(files: list[dict[str, str]]) -> list[UploadedFile]:
    """Reject unsupported/corrupt inputs before starting an agent stream."""
    if len(files) > MAX_ATTACHMENT_COUNT:
        raise ValueError("Too many uploaded files")
    decoded: list[UploadedFile] = []
    total_bytes = 0
    for item in files:
        encoded = item.get("content_base64", "")
        filename = item.get("filename", "")
        if not isinstance(encoded, str) or not isinstance(filename, str) or not filename:
            raise ValueError("Invalid uploaded file")
        # Bound the encoded representation before allocating decoded bytes.
        if len(encoded) > 4 * ((MAX_ATTACHMENT_BYTES + 2) // 3):
            raise ValueError("Uploaded file exceeds size limit")
        try:
            content = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("Invalid uploaded file") from error
        if len(content) > MAX_ATTACHMENT_BYTES:
            raise ValueError("Uploaded file exceeds size limit")
        total_bytes += len(content)
        if total_bytes > MAX_TOTAL_ATTACHMENT_BYTES:
            raise ValueError("Uploaded files exceed size limit")
        file = UploadedFile(filename=filename, content=content)
        _validate_uploaded_file(file)
        decoded.append(file)
    return decoded


def attachment_blocks(files: Sequence[UploadedFile]) -> list[dict[str, Any]]:
    return [attachment_block(file, index) for index, file in enumerate(files)]


class AttachmentStore:
    """Request-scoped ephemeral storage for decoded chat attachments.

    Text attachments are materialized into a dedicated temporary directory
    outside the Git repository workspace (directory mode 0o700, file mode
    0o400) and addressed only through opaque IDs (``att_0``, ``att_1``, ...).
    Host filesystem paths are never returned in manifests, tool outputs, or
    error responses.
    """

    def __init__(self, files: Sequence[UploadedFile] = ()) -> None:
        self._root_dir: Path | None = None
        self._closed = False
        self._text_records: dict[str, _TextAttachmentRecord] = {}
        self._blocks: list[dict[str, Any]] = []
        try:
            for index, file in enumerate(files):
                kind, value, suffix = _validate_uploaded_file(file)
                attachment_id = f"att_{index}"
                label = f"attachment-{index}{suffix}"
                if kind == "text":
                    root = self._ensure_root_dir()
                    file_path = root / f"{attachment_id}{suffix}"
                    fd = os.open(file_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    try:
                        handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
                    except Exception:
                        os.close(fd)
                        raise
                    with handle:
                        handle.write(value)
                    os.chmod(file_path, 0o400)
                    lines = _split_lines(value)
                    self._text_records[attachment_id] = _TextAttachmentRecord(
                        attachment_id=attachment_id,
                        filename=label,
                        extension=suffix,
                        byte_size=len(file.content),
                        line_count=len(lines),
                        file_path=file_path,
                    )
                    self._blocks.append(
                        _format_text_manifest_block(
                            attachment_id=attachment_id,
                            label=label,
                            suffix=suffix,
                            byte_size=len(file.content),
                            lines=lines,
                        )
                    )
                else:
                    encoded = base64.b64encode(file.content).decode("ascii")
                    self._blocks.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{value};base64,{encoded}"},
                        }
                    )
        except Exception:
            self.cleanup()
            raise

    def _ensure_root_dir(self) -> Path:
        if self._root_dir is None:
            root = Path(tempfile.mkdtemp(prefix="bean_attachments_"))
            os.chmod(root, 0o700)
            self._root_dir = root
        return self._root_dir

    def __enter__(self) -> AttachmentStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.cleanup()

    @property
    def has_attachments(self) -> bool:
        return bool(self._blocks)

    @property
    def attachment_ids(self) -> tuple[str, ...]:
        return tuple(self._text_records.keys())

    def manifest_blocks(self) -> list[dict[str, Any]]:
        return list(self._blocks)

    def attachment_blocks(self) -> list[dict[str, Any]]:
        return self.manifest_blocks()

    def read_lines(
        self,
        attachment_id: str,
        offset_line: int = 1,
        limit_lines: int = READ_DEFAULT_LIMIT_LINES,
    ) -> dict[str, Any]:
        if self._closed or not isinstance(attachment_id, str):
            return _not_found_error(attachment_id)
        record = self._text_records.get(attachment_id)
        if record is None:
            return _not_found_error(attachment_id)
        if not isinstance(offset_line, int) or isinstance(offset_line, bool) or offset_line < 1:
            return {
                "status": "ERROR",
                "error_code": "INVALID_OFFSET",
                "error": "offset_line must be an integer >= 1",
                "attachment_id": record.attachment_id,
            }
        if not isinstance(limit_lines, int) or isinstance(limit_lines, bool):
            return {
                "status": "ERROR",
                "error_code": "INVALID_LIMIT",
                "error": "limit_lines must be an integer",
                "attachment_id": record.attachment_id,
            }

        effective_limit = min(max(limit_lines, 1), READ_MAX_LIMIT_LINES)
        selected: list[str] = []
        char_count = 0
        end_line = offset_line - 1
        truncated = False
        try:
            with open(record.file_path, "r", encoding="utf-8", newline=None) as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    if line_no < offset_line:
                        continue
                    if len(selected) >= effective_limit:
                        truncated = True
                        break
                    line = raw_line.rstrip("\r\n")
                    sep = 1 if selected else 0
                    if char_count + sep + len(line) > READ_MAX_CHARS:
                        if not selected:
                            selected.append(line[:READ_MAX_CHARS])
                            end_line = line_no
                        truncated = True
                        break
                    selected.append(line)
                    char_count += sep + len(line)
                    end_line = line_no
        except OSError:
            return {
                "status": "ERROR",
                "error_code": "ATTACHMENT_UNAVAILABLE",
                "error": "Attachment content could not be read",
                "attachment_id": record.attachment_id,
            }

        if not selected:
            end_line = 0
        if not truncated and selected and end_line < record.line_count:
            truncated = True
        return {
            "status": "SUCCESS",
            "attachment_id": record.attachment_id,
            "filename": record.filename,
            "offset_line": offset_line,
            "end_line": end_line,
            "total_lines": record.line_count,
            "truncated": truncated,
            "content": "\n".join(selected),
        }

    def search(
        self,
        attachment_id: str,
        query: str,
        max_matches: int = SEARCH_DEFAULT_MAX_MATCHES,
    ) -> dict[str, Any]:
        if self._closed or not isinstance(attachment_id, str):
            return _not_found_error(attachment_id)
        record = self._text_records.get(attachment_id)
        if record is None:
            return _not_found_error(attachment_id)
        if not isinstance(query, str) or not query.strip():
            return {
                "status": "ERROR",
                "error_code": "INVALID_QUERY",
                "error": "query must be a non-empty string",
                "attachment_id": record.attachment_id,
            }
        if not isinstance(max_matches, int) or isinstance(max_matches, bool):
            return {
                "status": "ERROR",
                "error_code": "INVALID_LIMIT",
                "error": "max_matches must be an integer",
                "attachment_id": record.attachment_id,
            }

        effective_max = min(max(max_matches, 1), SEARCH_MAX_MATCHES)
        needle = query.casefold()
        matches: list[dict[str, Any]] = []
        truncated = False
        try:
            with open(record.file_path, "r", encoding="utf-8", newline=None) as handle:
                for line_no, raw_line in enumerate(handle, start=1):
                    line = raw_line.rstrip("\r\n")
                    if needle not in line.casefold():
                        continue
                    if len(matches) >= effective_max:
                        truncated = True
                        break
                    matches.append({"line": line_no, "text": _snippet_for_match(line, needle)})
        except OSError:
            return {
                "status": "ERROR",
                "error_code": "ATTACHMENT_UNAVAILABLE",
                "error": "Attachment content could not be read",
                "attachment_id": record.attachment_id,
            }

        return {
            "status": "SUCCESS",
            "attachment_id": record.attachment_id,
            "filename": record.filename,
            "query": query,
            "match_count": len(matches),
            "truncated": truncated,
            "matches": matches,
        }

    def cleanup(self) -> None:
        if self._root_dir is not None:
            root = self._root_dir
            self._root_dir = None
            if root.is_dir():
                for child in list(root.iterdir()):
                    try:
                        os.chmod(child, 0o600)
                    except OSError:
                        pass
            shutil.rmtree(root, ignore_errors=True)
        self._text_records.clear()
        self._closed = True
