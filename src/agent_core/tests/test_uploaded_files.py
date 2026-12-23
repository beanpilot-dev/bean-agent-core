import base64
import json
import stat
from pathlib import Path

import pytest

from agent_core.services.uploaded_files import (
    MANIFEST_PREVIEW_MAX_CHARS,
    MAX_ATTACHMENT_BYTES,
    READ_MAX_CHARS,
    READ_MAX_LIMIT_LINES,
    SEARCH_MAX_MATCHES,
    SEARCH_MAX_SNIPPET_CHARS,
    AttachmentStore,
    attachment_blocks,
    decode_uploaded_files,
)


def payload(filename: str = "statement.txt", content: bytes = b"date,amount\n"):
    return [{"filename": filename, "content_base64": base64.b64encode(content).decode()}]


def test_decode_uploaded_files_enforces_count_size_and_base64() -> None:
    assert decode_uploaded_files(payload())[0].content == b"date,amount\n"
    for value in [
        payload(content=b"x" * (MAX_ATTACHMENT_BYTES + 1)),
        [{"filename": "a.txt", "content_base64": "***"}],
        payload() * 6,
    ]:
        with pytest.raises(ValueError):
            decode_uploaded_files(value)


@pytest.mark.parametrize("extension", ["txt", "JSON", "xml", "csv", "MD"])
def test_text_returns_bounded_manifest_without_parsing(extension: str) -> None:
    text = '<!DOCTYPE x SYSTEM "file:///etc/passwd">\n' + "你好\n" * 5000
    files = decode_uploaded_files(payload(f"../../private.{extension}", text.encode()))
    blocks = attachment_blocks(files)

    assert len(blocks) == 1
    assert blocks[0]["type"] == "text"
    manifest = blocks[0]["text"]
    assert "attachment_id: att_0" in manifest
    assert f"filename: attachment-0.{extension.lower()}" in manifest
    assert f"extension: .{extension.lower()}" in manifest
    assert "total_lines: 5001" in manifest
    assert '<!DOCTYPE x SYSTEM "file:///etc/passwd">' in manifest
    assert "attachment_read" in manifest
    assert "attachment_search" in manifest
    assert "private" not in manifest
    assert len(manifest) < len(text)


@pytest.mark.parametrize(
    "name,content,mime",
    [
        ("image.png", b"\x89PNG\r\n\x1a\nsynthetic", "image/png"),
        ("image.jpeg", b"\xff\xd8\xffsynthetic", "image/jpeg"),
        ("image.webp", b"RIFF0000WEBPsynthetic", "image/webp"),
    ],
)
def test_image_is_a_multimodal_data_url(name, content, mime) -> None:
    block = attachment_blocks(decode_uploaded_files(payload(name, content)))[0]
    assert block == {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64,{base64.b64encode(content).decode()}"},
    }


@pytest.mark.parametrize(
    "name,content",
    [
        ("input.py", b"print(1)"),
        ("input.pdf", b"%PDF-1.7"),
        ("input.txt", b"\xff"),
        ("input.csv", b"\xff\xfe"),
        ("input.md", b"heading\x00body"),
        ("input.txt", b"nul\x00"),
        ("input.png", b"not an image"),
    ],
)
def test_rejects_unsupported_or_corrupt_attachment(name, content) -> None:
    with pytest.raises(ValueError):
        decode_uploaded_files(payload(name, content))


def test_attachment_store_materializes_read_only_outside_workspace_and_cleans_up(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "git_workspace"
    workspace.mkdir()
    csv_rows = ["date,merchant,amount"] + [f"2026-03-{i:02d},Coffee,{i}.00" for i in range(1, 31)]
    csv_bytes = "\n".join(csv_rows).encode()
    png_bytes = b"\x89PNG\r\n\x1a\nsynthetic"
    files = decode_uploaded_files(
        [
            {
                "filename": "../../bank-export.csv",
                "content_base64": base64.b64encode(csv_bytes).decode(),
            },
            {"filename": "receipt.png", "content_base64": base64.b64encode(png_bytes).decode()},
        ]
    )

    with AttachmentStore(files) as store:
        root_dir = store._root_dir
        assert root_dir is not None
        assert root_dir.is_dir()
        assert workspace not in root_dir.parents and root_dir != workspace
        assert stat.S_IMODE(root_dir.stat().st_mode) == 0o700

        materialized = root_dir / "att_0.csv"
        assert materialized.is_file()
        assert stat.S_IMODE(materialized.stat().st_mode) == 0o400

        blocks = store.manifest_blocks()
        assert len(blocks) == 2
        assert blocks[0]["type"] == "text"
        assert blocks[1]["type"] == "image_url"
        assert str(root_dir) not in blocks[0]["text"]
        assert "bank-export" not in blocks[0]["text"]

        read_result = store.read_lines("att_0", offset_line=21, limit_lines=5)
        assert read_result["status"] == "SUCCESS"
        assert read_result["attachment_id"] == "att_0"
        assert read_result["filename"] == "attachment-0.csv"
        assert read_result["offset_line"] == 21
        assert read_result["end_line"] == 25
        assert read_result["total_lines"] == 31
        assert read_result["truncated"] is True
        assert "2026-03-20,Coffee,20.00" in read_result["content"]
        assert str(root_dir) not in json.dumps(read_result)

        search_result = store.search("att_0", "coffee", max_matches=5)
        assert search_result["status"] == "SUCCESS"
        assert search_result["match_count"] == 5
        assert search_result["truncated"] is True
        assert search_result["matches"][0]["line"] == 2
        assert str(root_dir) not in json.dumps(search_result)

    assert not root_dir.exists()
    after_cleanup = store.read_lines("att_0")
    assert after_cleanup["status"] == "ERROR"
    assert after_cleanup["error_code"] == "ATTACHMENT_NOT_FOUND"


def test_attachment_store_enforces_manifest_read_and_search_bounds() -> None:
    long_line = "prefix_" + ("A" * 20_000) + "_NEEDLE_" + ("B" * 1_000)
    many_lines = [f"row-{i:03d} (a+)+$ match" for i in range(1, 260)]
    files = decode_uploaded_files(
        [
            {
                "filename": "wide.md",
                "content_base64": base64.b64encode(long_line.encode()).decode(),
            },
            {
                "filename": "many.csv",
                "content_base64": base64.b64encode("\n".join(many_lines).encode()).decode(),
            },
        ]
    )

    with AttachmentStore(files) as store:
        wide_manifest = store.manifest_blocks()[0]["text"]
        assert len(wide_manifest) < MANIFEST_PREVIEW_MAX_CHARS + 500
        assert "truncated" in wide_manifest

        wide_read = store.read_lines("att_0", offset_line=1, limit_lines=10)
        assert wide_read["status"] == "SUCCESS"
        assert wide_read["truncated"] is True
        assert len(wide_read["content"]) == READ_MAX_CHARS

        wide_search = store.search("att_0", "needle")
        assert wide_search["status"] == "SUCCESS"
        assert wide_search["match_count"] == 1
        snippet = wide_search["matches"][0]["text"]
        assert "NEEDLE" in snippet
        assert len(snippet) <= SEARCH_MAX_SNIPPET_CHARS

        many_read = store.read_lines("att_1", offset_line=1, limit_lines=999)
        assert many_read["status"] == "SUCCESS"
        assert many_read["end_line"] == READ_MAX_LIMIT_LINES
        assert many_read["truncated"] is True

        # Regex metacharacters match literally (case-insensitive) and cap at SEARCH_MAX_MATCHES.
        many_search = store.search("att_1", "(A+)+$", max_matches=999)
        assert many_search["status"] == "SUCCESS"
        assert many_search["match_count"] == SEARCH_MAX_MATCHES
        assert many_search["truncated"] is True

        eof_read = store.read_lines("att_1", offset_line=500, limit_lines=10)
        assert eof_read["status"] == "SUCCESS"
        assert eof_read["content"] == ""
        assert eof_read["truncated"] is False


def test_attachment_store_returns_clean_domain_errors_for_invalid_inputs() -> None:
    files = decode_uploaded_files(payload("notes.md", b"# Heading\nLine 2\n"))
    with AttachmentStore(files) as store:
        missing = store.read_lines("att_99")
        assert missing["status"] == "ERROR"
        assert missing["error_code"] == "ATTACHMENT_NOT_FOUND"
        assert store._root_dir is not None
        assert str(store._root_dir) not in json.dumps(missing)

        bad_offset = store.read_lines("att_0", offset_line=0)
        assert bad_offset["status"] == "ERROR"
        assert bad_offset["error_code"] == "INVALID_OFFSET"

        bad_query = store.search("att_0", "   ")
        assert bad_query["status"] == "ERROR"
        assert bad_query["error_code"] == "INVALID_QUERY"

        missing_search = store.search("unknown", "Heading")
        assert missing_search["status"] == "ERROR"
        assert missing_search["error_code"] == "ATTACHMENT_NOT_FOUND"


async def test_attachment_tools_are_transient_and_current_turn_only(monkeypatch, tmp_path):
    from agent_core.agent import PersonalFinanceAgent
    from agent_core.tests.test_runtime_contract import Provider, calls

    def reply(n, body):
        if n in {1, 3}:
            return calls(
                ("attachment_read", {"attachment_id": "att_0"}),
                ("attachment_search", {"attachment_id": "att_0", "query": "SecretPayee"}),
            )
        return {"content": "Summarized."}

    provider = Provider(monkeypatch, reply)
    agent = PersonalFinanceAgent()
    files = decode_uploaded_files(payload(content=b"date,SecretPayee"))
    with AttachmentStore(files) as store:
        events = [
            c
            async for c in agent.stream(
                "Summarize",
                [],
                workspace=str(tmp_path),
                api_key="dummy",
                conversation_meta={
                    "attachment_store": store,
                    "attachment_blocks": store.manifest_blocks(),
                },
            )
        ]
    history = events[-1]["messages"]
    assert history == [
        {"role": "user", "content": "Summarize"},
        {"role": "assistant", "content": "Summarized."},
    ]
    outputs = [m["content"] for m in provider.sent[1]["messages"] if m["role"] == "tool"]
    assert len(outputs) == 2 and all("SecretPayee" in x for x in outputs)
    events = [
        c
        async for c in agent.stream(
            "Follow-up",
            history,
            workspace=str(tmp_path),
            api_key="dummy",
        )
    ]
    assert events[-1]["type"] == "history_snapshot"
    outputs = [m["content"] for m in provider.sent[3]["messages"] if m["role"] == "tool"]
    assert len(outputs) == 2 and all("ATTACHMENT_NOT_FOUND" in x for x in outputs)
    assert "SecretPayee" not in json.dumps(events)


def test_file_import_is_rejected_without_opening_path(monkeypatch) -> None:
    from agent_core.services.mutations.handlers.bulk_commit import BulkCommitPreparationHandler

    monkeypatch.setattr(
        "builtins.open", lambda *args, **kwargs: pytest.fail("File input must never be opened")
    )
    result = BulkCommitPreparationHandler().build("/unavailable", transactions_file="/etc/passwd")
    from agent_core.services.types import InvariantViolation

    assert isinstance(result, InvariantViolation)
    assert result.invariant == "UNSUPPORTED_FILE_INPUT"


async def test_multimodal_wire_does_not_replay_private_blocks(monkeypatch):
    from agent_core.agent import PersonalFinanceAgent
    from agent_core.tests.test_runtime_contract import Provider

    agent = PersonalFinanceAgent()
    provider = Provider(monkeypatch, lambda *_: {"content": "done"})
    history = [
        {"role": "system", "content": "context"},
        {"role": "user", "content": "prior question"},
        {"role": "assistant", "content": "prior answer"},
    ]
    image = "data:image/png;base64," + base64.b64encode(b"synthetic").decode()
    meta = {
        "tag": "sample-tag",
        "account_whitelist": ["Assets:Fixture"],
        "attachment_blocks": [
            {"type": "text", "text": "private-manifest"},
            {"type": "image_url", "image_url": {"url": image}},
        ],
    }
    first = [e async for e in agent.stream("查看附件", history, meta, api_key="dummy")]
    assert first[-1]["messages"] == [
        *history,
        {"role": "user", "content": "查看附件"},
        {"role": "assistant", "content": "done"},
    ]
    wire = provider.sent[0]["messages"]
    assert "sample-tag" in wire[0]["content"] and "Assets:Fixture" in wire[0]["content"]
    assert [m["role"] for m in wire[-3:]] == ["user", "assistant", "user"]
    assert wire[-1]["content"][-1]["image_url"]["url"] == image
    assert "private-manifest" in str(wire[-1])
    second = [e async for e in agent.stream("next", first[-1]["messages"], api_key="dummy")]
    for private in (image, "private-manifest"):
        assert private not in str((first, second, provider.sent[1]))
    assert second[-1]["type"] == "history_snapshot"


def test_history_rejects_remote_image_urls():
    from agent_core.workflow.history import model_input

    with pytest.raises(ValueError):
        model_input("query", [{"type": "image_url", "image_url": {"url": "https://invalid/"}}])
