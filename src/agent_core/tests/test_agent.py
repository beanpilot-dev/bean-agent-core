"""Tests for PersonalFinanceAgent response classification."""

import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from agent_core.agent import (
    SYSTEM_PROMPT,
    PersonalFinanceAgent,
    _build_single_loop_prompt,
    _format_ledger_context,
    _pending_actions,
    _serialize_history,
    _single_agent_node,
    message_token_count,
    normalize_conversation_title,
    supports_stream_usage,
)
from agent_core.services.activity import ActivityCallbackHandler, ActivityEmitter
from agent_core.workflow.language import (
    detect_preferred_language,
    response_language_instruction,
)


def test_uploaded_file_tool_output_is_not_persisted_in_conversation_history() -> None:
    messages = [
        HumanMessage(content="Review the uploaded synthetic CSV."),
        ToolMessage(
            content='{"content":"synthetic,private,financial,data","file_path":"/tmp/beanpilot_uploads_x/attachment-0.csv"}',
            name="ledger_ingest_file",
            tool_call_id="call-upload",
        ),
        ToolMessage(
            content='{"result":"parsed synthetic,private,financial,data"}',
            name="ledger_run_python",
            tool_call_id="call-python",
        ),
        AIMessage(content="I prepared the requested review."),
    ]

    serialized = _serialize_history(messages, omit_attachment_tool_output=True)
    persisted = json.dumps(serialized)

    assert len(serialized) == 2
    assert "synthetic,private,financial,data" not in persisted
    assert "/tmp/beanpilot_uploads_" not in persisted


@pytest.mark.parametrize(
    "content",
    [
        "Please confirm the transaction looks right.",
        "I cannot approve that account.",
        "Shall I record an explanation instead?",
        "Confirm this code block is valid.",
        "Do you want me to proceed with the analysis?",
    ],
)
def test_requires_user_input_ignores_confirmation_phrases(content):
    result = {"messages": [AIMessage(content=content)]}

    assert PersonalFinanceAgent._requires_user_input(result) is False


def test_requires_user_input_returns_false_without_messages():
    assert PersonalFinanceAgent._requires_user_input({}) is False


def test_message_token_count_reads_standard_usage_metadata():
    message = AIMessage(
        content="response",
        usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
    )

    assert message_token_count(message) == 150


def test_message_token_count_reads_legacy_response_metadata():
    message = AIMessage(
        content="response",
        response_metadata={"token_usage": {"prompt_tokens": 80, "completion_tokens": 20}},
    )

    assert message_token_count(message) == 100


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        (None, True),
        ("https://api.deepseek.com", True),
        ("https://proxy.example.com/v1", False),
    ],
)
def test_supports_stream_usage_only_for_known_custom_provider(base_url, expected):
    assert supports_stream_usage(base_url) is expected


class FailingGraph:
    async def ainvoke(self, _input, config=None):
        callbacks = (config or {}).get("callbacks", [])
        for callback in callbacks:
            if isinstance(callback, ActivityCallbackHandler):
                run_id = uuid4()
                callback._run_context[run_id] = {
                    "name": "ledger_commit",
                    "actor": "bookkeeper",
                    "kind": "tool",
                }
                callback.on_tool_error(RuntimeError("raw failure"), run_id=run_id)
        raise RuntimeError("graph failed")


class FakeLLM:
    def bind_tools(self, _tools):
        return self

    def with_structured_output(self, _schema, method=None):
        return self


class CapturingLLM:
    bound_tool_names: list[str] = []

    def bind_tools(self, tools):
        CapturingLLM.bound_tool_names = [tool.name for tool in tools]
        return self

    async def ainvoke(self, _messages, config=None):
        return AIMessage(content="single loop response")


class PromptCapturingLLM:
    messages: list | None = None

    async def ainvoke(self, messages, config=None):
        self.messages = messages
        return AIMessage(content="node response")


class StreamingLLM:
    async def astream(self, _messages, config=None):
        yield AIMessageChunk(content="streamed ")
        yield AIMessageChunk(content="response")

    async def ainvoke(self, _messages, config=None):
        raise AssertionError("streaming path should not fall back to ainvoke")


class CapturingGraph:
    captured_input: dict | None = None
    captured_config: dict | None = None

    async def ainvoke(self, graph_input, config=None):
        self.captured_input = graph_input
        self.captured_config = config
        return {
            "messages": graph_input["messages"] + [AIMessage(content="captured response")],
        }


class PendingActionGraph:
    async def ainvoke(self, graph_input, config=None):
        raw = json.dumps(
            {
                "status": "approval_required",
                "pending_action": {
                    "status": "PENDING_ACTION",
                    "pending_action_id": "pa_1",
                    "action_type": "commit_transaction",
                },
            }
        )
        return {
            "messages": graph_input["messages"]
            + [
                ToolMessage(
                    content=[{"type": "text", "text": raw}],
                    tool_call_id="pending-action-1",
                ),
                AIMessage(content="The prepared change is ready for review."),
            ],
        }


class StreamingUsageLLM:
    def bind_tools(self, _tools):
        return self

    async def astream(self, _messages, config=None):
        yield AIMessageChunk(content="usage ")
        yield AIMessageChunk(
            content="response",
            usage_metadata={
                "input_tokens": 90,
                "output_tokens": 10,
                "total_tokens": 100,
            },
        )


class UsageGraph:
    async def ainvoke(self, graph_input, config=None):
        return {
            "messages": graph_input["messages"]
            + [
                AIMessage(
                    content="usage response",
                    usage_metadata={
                        "input_tokens": 90,
                        "output_tokens": 10,
                        "total_tokens": 100,
                    },
                )
            ],
        }


class CapturingTracingManager:
    enabled = False

    def __init__(self):
        self.trace_kwargs: dict | None = None
        self.root_output = None

    @contextmanager
    def trace(self, **kwargs):
        self.trace_kwargs = kwargs
        yield object()

    def update_root_observation(self, *, output):
        self.root_output = output

    def get_trace_id(self):
        return None

    def get_trace_url(self):
        return None


@pytest.mark.asyncio
async def test_stream_drains_activity_queue_when_graph_fails(monkeypatch):
    async def fake_sleep(_delay):
        return None

    agent = PersonalFinanceAgent()
    agent.graph = FailingGraph()
    emitter = ActivityEmitter(run_id="run_test")
    chunks = []

    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: FakeLLM())
    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async for chunk in agent.stream(
        query="fail",
        prior=[],
        api_key="key",
        model="scripted",
        activity_emitter=emitter,
    ):
        chunks.append(chunk)

    assert any(
        chunk.get("type") == "activity"
        and chunk.get("category") == "tool"
        and chunk.get("state") == "failed"
        for chunk in chunks
    )
    assert any(
        chunk.get("type") == "activity"
        and chunk.get("category") == "node"
        and chunk.get("state") == "failed"
        for chunk in chunks
    )


@pytest.mark.asyncio
async def test_single_agent_node_streams_content_to_queue():
    queue: asyncio.Queue[str] = asyncio.Queue()

    result = await _single_agent_node(
        {
            "messages": [HumanMessage(content="Summarize cash")],
            "preferred_language": "en",
        },
        {
            "configurable": {
                "single_loop_llm": StreamingLLM(),
                "content_stream_queue": queue,
                "today": "2026-07-01",
            }
        },
    )

    assert result["messages"][0].content == "streamed response"
    assert queue.get_nowait() == "streamed "
    assert queue.get_nowait() == "response"


def test_requires_user_input_ignores_legacy_preview_string_content():
    result = {
        "messages": [
            ToolMessage(
                content='{"status": "PREVIEW", "proposed": "transaction"}',
                tool_call_id="preview-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is False


def test_requires_user_input_detects_pending_action_string_content():
    result = {
        "messages": [
            ToolMessage(
                content='{"status": "PENDING_ACTION", "proposed": "transaction"}',
                tool_call_id="pending-action-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is True


def test_requires_user_input_detects_gateway_approval_required_string_content():
    result = {
        "messages": [
            ToolMessage(
                content=(
                    '{"status": "approval_required", '
                    '"pending_action": {"status": "PENDING_ACTION", "pending_action_id": "pa_1"}}'
                ),
                tool_call_id="pending-action-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is True


def test_gateway_approval_required_streams_inner_pending_action() -> None:
    result = {
        "messages": [
            ToolMessage(
                content=(
                    '{"status": "approval_required", '
                    '"pending_action": {"status": "PENDING_ACTION", "pending_action_id": "pa_1"}}'
                ),
                tool_call_id="pending-action-1",
            )
        ]
    }

    assert _pending_actions(result) == [{"status": "PENDING_ACTION", "pending_action_id": "pa_1"}]


def test_gateway_approval_required_streams_inner_pending_action_from_text_block() -> None:
    result = {
        "messages": [
            ToolMessage(
                content=[
                    {
                        "type": "text",
                        "text": (
                            '{"status": "approval_required", '
                            '"pending_action": '
                            '{"status": "PENDING_ACTION", "pending_action_id": "pa_1"}}'
                        ),
                    }
                ],
                tool_call_id="pending-action-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is True
    assert _pending_actions(result) == [{"status": "PENDING_ACTION", "pending_action_id": "pa_1"}]


@pytest.mark.parametrize(
    "part",
    [
        {"status": "PREVIEW", "proposed": "transaction"},
        {
            "type": "text",
            "text": '{"status": "PREVIEW", "proposed": "transaction"}',
        },
    ],
)
def test_requires_user_input_ignores_legacy_preview_list_content(part):
    result = {
        "messages": [
            ToolMessage(
                content=[part],
                tool_call_id="preview-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is False


@pytest.mark.parametrize(
    "part",
    [
        {"status": "PENDING_ACTION", "proposed": "transaction"},
        {
            "status": "approval_required",
            "pending_action": {"status": "PENDING_ACTION", "pending_action_id": "pa_1"},
        },
        {
            "type": "text",
            "text": '{"status": "PENDING_ACTION", "proposed": "transaction"}',
        },
        {
            "type": "text",
            "text": (
                '{"status": "approval_required", '
                '"pending_action": {"status": "PENDING_ACTION", "pending_action_id": "pa_1"}}'
            ),
        },
    ],
)
def test_requires_user_input_detects_pending_action_list_content(part):
    result = {
        "messages": [
            ToolMessage(
                content=[part],
                tool_call_id="pending-action-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is True


def test_requires_user_input_ignores_non_preview_structured_content():
    result = {
        "messages": [
            ToolMessage(
                content=[
                    {
                        "status": "SUCCESS",
                        "message": "Please confirm receipt.",
                    }
                ],
                tool_call_id="confirm-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is False


def test_requires_user_input_ignores_quoted_preview_in_assistant_text():
    result = {
        "messages": [
            AIMessage(content='A preview response uses: {"status": "PREVIEW"}'),
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is False


@pytest.mark.parametrize(
    "text",
    [
        'A preview response uses: {"status": "PREVIEW"}',
        '```json\n{"status": "PREVIEW"}\n```',
    ],
)
def test_requires_user_input_ignores_quoted_preview_in_tool_text_block(text):
    result = {
        "messages": [
            ToolMessage(
                content=[{"type": "text", "text": text}],
                tool_call_id="example-1",
            )
        ]
    }

    assert PersonalFinanceAgent._requires_user_input(result) is False


def test_response_language_instruction_preserves_ledger_literals():
    instruction = response_language_instruction("zh-CN")

    assert "Simplified Chinese" in instruction
    assert "Beancount syntax" in instruction
    assert "account names" in instruction
    assert "machine-readable codes" in instruction


def test_pending_action_prompt_avoids_duplicate_preview_code_blocks():
    assert "do not reproduce proposal-card contents" in SYSTEM_PROMPT
    assert "do not repeat its directives, postings, accounts, amounts" in SYSTEM_PROMPT
    assert "do not use Markdown code fences to restate a pending mutation" in SYSTEM_PROMPT
    assert "include the exact Beancount" not in SYSTEM_PROMPT


def test_single_loop_prompt_uses_ledger_as_of_as_its_only_current_date():
    prompt = _build_single_loop_prompt(
        conversation_context="",
        ledger_context={"ledger_meta": {"as_of": "2026-07-17"}},
        preferred_language="en",
    )

    assert '"as_of":"2026-07-17"' in prompt
    assert "TODAY:" not in prompt
    assert "RUNTIME POLICY:" not in prompt


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("How much cash can I spend from Assets:现金 and Assets:Bank:Checking?", "en"),
        ("帮我看看 Assets:Bank:Checking 还有多少钱可以花", "zh-CN"),
        (
            "请用 Expenses:Food:Dining 记录 2026-06-29 coffee 12.50 USD",
            "zh-CN",
        ),
        ("Assets:现金 USD 2026-06-29", "auto"),
    ],
)
def test_detect_preferred_language_uses_latest_user_prose_not_ledger_literals(
    prompt,
    expected,
):
    assert detect_preferred_language(prompt) == expected


@pytest.mark.asyncio
async def test_stream_sets_preferred_language_before_graph_invocation(monkeypatch):
    graph = CapturingGraph()
    agent = PersonalFinanceAgent()
    agent.graph = graph
    chunks = []

    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    CapturingLLM.bound_tool_names = []
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())

    async for chunk in agent.stream(
        query="请查询 Assets:Bank:Checking 的可用现金",
        prior=[],
        api_key="key",
        model="scripted",
    ):
        chunks.append(chunk)

    assert graph.captured_input is not None
    assert graph.captured_input["preferred_language"] == "zh-CN"
    assert chunks[-2]["content"] == "captured response"


@pytest.mark.asyncio
async def test_stream_delivers_multimodal_attachments_without_history_or_trace_payload(monkeypatch):
    graph = CapturingGraph()
    tracing = CapturingTracingManager()
    agent = PersonalFinanceAgent()
    agent.graph = graph
    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())
    monkeypatch.setattr("agent_core.agent.get_tracing_manager", lambda: tracing)
    blocks = [
        {"type": "text", "text": "private attachment content"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,cHJpdmF0ZQ=="}},
    ]
    chunks = [
        chunk
        async for chunk in agent.stream(
            query="Read attachments",
            prior=[],
            api_key="key",
            model="scripted",
            conversation_meta={"attachment_blocks": blocks},
        )
    ]
    assert graph.captured_input["messages"][-1].content == [
        {"type": "text", "text": "Read attachments"},
        *blocks,
    ]
    history = next(chunk for chunk in chunks if chunk.get("type") == "history_snapshot")
    assert history["messages"][0] == {"role": "user", "content": "Read attachments"}
    assert "private attachment content" not in json.dumps(history)
    assert "data:image" not in json.dumps(history)
    assert tracing.trace_kwargs["input"] is None
    assert tracing.root_output is None
    assert "ledger_run_python" not in CapturingLLM.bound_tool_names
    assert "ledger_ingest_file" not in CapturingLLM.bound_tool_names


@pytest.mark.asyncio
async def test_stream_records_meaningful_root_trace_input_and_output(monkeypatch):
    graph = CapturingGraph()
    tracing = CapturingTracingManager()
    agent = PersonalFinanceAgent()
    agent.graph = graph

    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())
    monkeypatch.setattr("agent_core.agent.get_tracing_manager", lambda: tracing)

    async for _chunk in agent.stream(
        query="Summarize this ledger",
        prior=[],
        api_key="key",
        model="scripted",
    ):
        pass

    assert tracing.trace_kwargs is not None
    assert tracing.trace_kwargs["input"] == "Summarize this ledger"
    assert tracing.root_output == "captured response"


@pytest.mark.asyncio
async def test_stream_emits_structured_approval_event_for_text_block_tool_result(monkeypatch):
    agent = PersonalFinanceAgent()
    agent.graph = PendingActionGraph()

    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())

    chunks = [
        chunk
        async for chunk in agent.stream(
            query="Prepare this ledger change",
            prior=[],
            api_key="key",
            model="scripted",
        )
    ]

    approval = next(chunk for chunk in chunks if chunk.get("type") == "approval_required")
    assert approval["require_user_input"] is True
    assert approval["pending_action"]["pending_action_id"] == "pa_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["open", "reconcile", "duplicate_checkpoint"])
async def test_stream_coordinates_prepared_actions_before_review(
    monkeypatch, ledger_workspace, scenario
):
    from dataclasses import asdict

    from agent_core.services.ledger import LedgerService
    from agent_core.services.pending_actions import PendingActionService

    ledger = LedgerService()
    path = str(ledger_workspace)
    if scenario == "open":
        actions = [
            asdict(ledger.prepare_open(path, name, "CNY", "2020-01-01"))
            for name in ["Assets:Test:One", "Assets:Test:Two"]
        ]
    else:
        targets = [("Assets:Cash", "9900"), ("Assets:Bank:Checking", "5100")]
        if scenario == "duplicate_checkpoint":
            targets = [("Assets:Bank:Checking", "5000")] * 2
        actions = [
            asdict(ledger.prepare_balance_reconciliation(
                path, "2026-05-31", account, amount, "CNY", "Equity:Opening-Balances"
            ))
            for account, amount in targets
        ]

    class Graph:
        async def ainvoke(self, graph_input, config):
            return {
                "messages": [
                    *graph_input["messages"],
                    *[
                        ToolMessage(content=json.dumps(action), tool_call_id=f"call-{index}")
                        for index, action in enumerate(actions)
                    ],
                    AIMessage(content="Review both changes."),
                ]
            }

    agent = PersonalFinanceAgent()
    agent.graph = Graph()
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())
    chunks = [
        chunk
        async for chunk in agent.stream(
            query="Prepare two changes", prior=[], model="scripted", workspace=path
        )
    ]
    approvals = [
        chunk["pending_action"] for chunk in chunks if chunk.get("type") == "approval_required"
    ]
    if scenario == "duplicate_checkpoint":
        assert not approvals
        history = next(chunk for chunk in chunks if chunk.get("type") == "history_snapshot")
        assert history["messages"][-1]["role"] == "assistant"
        assert "failed validation together" in history["messages"][-1]["content"]
        assert chunks[-2]["require_user_input"] is False
        return
    assert len(approvals) == 1
    assert approvals[0]["action_type"] == "change_set"
    assert len(approvals[0]["display"]["items"]) == 2
    assert PendingActionService.verify_pending_action(approvals[0]) is None


@pytest.mark.asyncio
async def test_single_agent_node_preserves_streamed_token_usage():
    result = await _single_agent_node(
        {
            "messages": [HumanMessage(content="Summarize this ledger")],
            "preferred_language": "en",
        },
        {"configurable": {"single_loop_llm": StreamingUsageLLM()}},
    )

    assert result["messages"][0].content == "usage response"
    assert message_token_count(result["messages"][0]) == 100


@pytest.mark.asyncio
async def test_stream_publishes_token_usage_in_history_snapshot(monkeypatch):
    agent = PersonalFinanceAgent()
    agent.graph = UsageGraph()

    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())

    chunks = [
        chunk
        async for chunk in agent.stream(
            query="Summarize this ledger",
            prior=[],
            api_key="key",
            model="scripted",
        )
    ]

    snapshot = next(chunk for chunk in chunks if chunk.get("type") == "history_snapshot")
    assert snapshot["usage"]["tokens"] == 100


@pytest.mark.asyncio
async def test_stream_requests_usage_for_deepseek_custom_endpoint(monkeypatch):
    agent = PersonalFinanceAgent()
    agent.graph = CapturingGraph()
    captured_kwargs = {}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr(
        "agent_core.agent.ChatOpenAI",
        lambda **kwargs: captured_kwargs.update(kwargs) or CapturingLLM(),
    )

    async for _chunk in agent.stream(
        query="Summarize this ledger",
        prior=[],
        api_key="key",
        model="scripted",
    ):
        pass

    assert captured_kwargs["stream_usage"] is True


@pytest.mark.asyncio
async def test_stream_omits_usage_request_for_unsupported_custom_endpoint(monkeypatch):
    agent = PersonalFinanceAgent()
    agent.graph = CapturingGraph()
    captured_kwargs = {}

    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1")
    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr(
        "agent_core.agent.ChatOpenAI",
        lambda **kwargs: captured_kwargs.update(kwargs) or CapturingLLM(),
    )

    async for _chunk in agent.stream(
        query="Summarize this ledger",
        prior=[],
        api_key="key",
        model="scripted",
    ):
        pass

    assert "stream_usage" not in captured_kwargs


@pytest.mark.asyncio
async def test_stream_includes_preflight_ledger_context_in_system_prompt(monkeypatch):
    graph = CapturingGraph()
    agent = PersonalFinanceAgent()
    agent.graph = graph
    ledger_context = {
        "status": "CLEAN",
        "target": "data/agent_inc/2026-06.beancount",
        "ledger_meta": {"as_of": "2026-07-17"},
        "accounts": ["Assets:Liquid:Bank:Checking"],
        "recent": "",
        "errors": None,
    }

    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    CapturingLLM.bound_tool_names = []
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", lambda **_kwargs: CapturingLLM())

    async for _chunk in agent.stream(
        query="How much cash is available?",
        prior=[],
        api_key="key",
        model="scripted",
        ledger_context=ledger_context,
    ):
        pass

    assert graph.captured_config is not None
    assert graph.captured_config["configurable"]["ledger_context"] == ledger_context
    assert "today" not in graph.captured_config["configurable"]
    assert graph.captured_input is not None
    system_prompt = graph.captured_input["messages"][0].content
    assert '"as_of":"2026-07-17"' in system_prompt
    assert "TODAY:" not in system_prompt
    assert "ledger_preflight" not in CapturingLLM.bound_tool_names
    assert "ledger_open_account" in CapturingLLM.bound_tool_names


@pytest.mark.asyncio
async def test_single_agent_node_adds_ledger_context_to_system_prompt():
    llm = PromptCapturingLLM()
    state = {
        "messages": [
            SystemMessage(content="old"),
            HumanMessage(content="How much cash is available?"),
        ],
        "preferred_language": "en",
    }
    config = {
        "configurable": {
            "single_loop_llm": llm,
            "ledger_context": {
                "status": "CLEAN",
                "target": "data/agent_inc/2026-06.beancount",
                "ledger_meta": {"as_of": "2026-06-29"},
                "accounts": ["Expenses:Food"],
            },
        }
    }

    await _single_agent_node(state, config)

    assert llm.messages is not None
    system_prompt = llm.messages[0].content
    assert "LEDGER CONTEXT" in system_prompt
    assert '"as_of":"2026-06-29"' in system_prompt
    assert "TODAY:" not in system_prompt
    assert "Expenses:Food" in system_prompt


def test_ledger_context_prompt_preserves_false_zero_and_empty_values():
    prompt = _format_ledger_context(
        {
            "status": "CLEAN",
            "ledger_meta": {
                "current_month_is_partial": False,
                "account_counts": {"Assets": 0},
            },
            "accounts_by_type": {"Income": [], "Expenses": []},
            "accounts_scope": "income_expense",
            "accounts_complete": True,
            "accounts_truncated": False,
            "accounts_omitted": 0,
            "balance_snapshot": {
                "scope": "nonzero_assets_liabilities_equity",
                "complete": True,
                "accounts": [],
            },
            "flow_summary": {"current_partial_month": {"income": [], "expenses": []}},
            "recent_activity": {"transactions": []},
            "recent_ledger_text": {"text": ""},
            "context_truncated": False,
        }
    )

    assert '"current_month_is_partial":false' in prompt
    assert '"transactions":[]' in prompt
    assert '"accounts_complete":true' in prompt
    assert '"scope":"nonzero_assets_liabilities_equity"' in prompt
    assert '"accounts":{"Income":[],"Expenses":[]}' in prompt
    assert '"Assets":[]' not in prompt
    assert "recent_ledger_text" not in prompt
    assert '"accounts_omitted":0' not in prompt


def test_ledger_context_prompt_filters_legacy_flat_account_catalog():
    prompt = _format_ledger_context(
        {
            "ledger_meta": {"as_of": "2026-07-18"},
            "accounts": ["Assets:Cash", "Expenses:Food", "Income:Salary"],
            "accounts_complete": True,
        }
    )

    assert "Assets:Cash" not in prompt
    assert "Expenses:Food" in prompt
    assert "Income:Salary" in prompt


def test_ledger_context_prompt_omits_unavailable_optional_context():
    prompt = _format_ledger_context(
        {
            "status": "CLEAN",
            "accounts_scope": "income_expense",
            "accounts_complete": False,
            "prompt_accounts": {},
        }
    )

    assert prompt == ""


def test_single_loop_prompt_analysis_contract_has_no_global_cny_default():
    prompt_path = Path(__file__).parents[1] / "ledger" / "prompt.md"
    prompt = prompt_path.read_text()

    assert "There is no global default currency" in prompt
    assert "Always use primary currency CNY" not in prompt
    assert "spendable cash separate from net worth" in prompt
    assert "do not silently combine cash, credit capacity, investments" in prompt


def test_normalize_conversation_title_strips_markup_and_punctuation():
    title = normalize_conversation_title(' "**Trip budget planning!**" ')

    assert title == "Trip budget planning"


def test_normalize_conversation_title_rejects_table_like_output():
    assert normalize_conversation_title("| title |") == ""


def test_default_model_manifest_excludes_confirm_tools():
    agent = PersonalFinanceAgent()
    tool_names = [tool.name for tool in agent.model_tools]

    assert "ledger_preflight" not in tool_names
    assert "confirm_commit" not in tool_names
    assert "confirm_open" not in tool_names
    assert "confirm_update" not in tool_names
    assert "confirm_bulk" not in tool_names
    assert "ledger_commit_transaction" not in tool_names
    assert "ledger_prepare_transaction_update" in tool_names
    assert "ledger_update_transaction" not in tool_names
    assert "ledger_import_transactions" in tool_names
    assert "ledger_open_account" in tool_names
    assert "ledger_prepare_balance_reconciliation" in tool_names
    assert "ledger_prepare_reconciliation" not in tool_names
    assert "prepare_commit" not in tool_names


def test_default_graph_has_no_planner_nodes():
    agent = PersonalFinanceAgent()
    graph = agent.graph.get_graph()
    node_names = set(graph.nodes.keys())
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert node_names == {"__start__", "agent", "tools", "__end__"}
    assert ("__start__", "agent") in edges
    assert ("tools", "agent") in edges
    assert "planner" not in node_names
    assert "synthesizer" not in node_names


def test_system_prompt_documents_reference_based_attachments() -> None:
    assert "## Attachments" in SYSTEM_PROMPT
    assert "attachment_read" in SYSTEM_PROMPT
    assert "attachment_search" in SYSTEM_PROMPT
    assert "unread sections" in SYSTEM_PROMPT
