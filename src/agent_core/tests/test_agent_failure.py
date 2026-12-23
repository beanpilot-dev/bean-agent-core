"""Graph failures terminate the turn without replaying previous assistant prose."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_core.agent import PersonalFinanceAgent
from agent_core.services.activity import ActivityEmitter


@pytest.mark.asyncio
async def test_graph_failure_sends_only_sanitized_fatal_after_activities(monkeypatch):
    agent = PersonalFinanceAgent()
    agent.graph = AsyncMock()
    agent.graph.ainvoke.side_effect = RuntimeError("private failure")
    monkeypatch.setattr("agent_core.agent.validate_model_name", lambda model: model)
    monkeypatch.setattr("agent_core.agent.ChatOpenAI", MagicMock())

    chunks = [
        chunk
        async for chunk in agent.stream(
            query="new question",
            prior=[{"role": "assistant", "content": "previous answer"}],
            api_key="test",
            model="scripted",
            activity_emitter=ActivityEmitter(run_id="run_test"),
        )
    ]

    agent.graph.ainvoke.assert_awaited_once()
    assert chunks[-1]["type"] == "fatal"
    assert chunks[-1]["code"] == "INTERNAL_ERROR"
    assert sum(chunk.get("type") == "fatal" for chunk in chunks) == 1
    assert all(chunk.get("type") != "history_snapshot" for chunk in chunks)
    assert "previous answer" not in str(chunks)
    assert "private failure" not in str(chunks)
