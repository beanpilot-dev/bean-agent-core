from agent_core.services.activity import ActivityEmitter


def test_activity_emitter_builds_ordered_safe_chunks() -> None:
    emitter = ActivityEmitter(run_id="run_123")

    chunk = emitter.emit(
        category="git",
        state="started",
        phase="sync",
        actor="orchestrator",
        visibility="details",
        display_key="agent.git.sync_started",
        display_args={
            "duration_ms": 12.3456,
            "repo_url": "https://example.invalid/private.git",
            "token": "ghs_secret",
            "safe_count": 2,
        },
        fallback_text=" Preparing the ledger workspace\n",
        safe_detail_summary="Setup is incomplete",
    )

    assert chunk["type"] == "activity"
    assert chunk["run_id"] == "run_123"
    assert chunk["sequence"] == 1
    assert chunk["visibility"] == "details"
    assert chunk["display_key"] == "agent.git.sync_started"
    assert chunk["display_args"] == {"duration_ms": 12.346}
    assert chunk["fallback_text"] == "Preparing the ledger workspace"
    assert chunk["safe_detail_summary"] == "Setup is incomplete"


def test_activity_emitter_downgrades_invalid_visibility() -> None:
    emitter = ActivityEmitter(run_id="run_123")

    chunk = emitter.emit(
        category="run",
        state="started",
        phase="dispatch",
        actor="orchestrator",
        visibility="unsafe",  # pyright: ignore[reportArgumentType]
    )

    assert chunk["visibility"] == "internal"


def test_activity_emitter_drops_sensitive_free_text() -> None:
    emitter = ActivityEmitter(run_id="run_123")

    chunk = emitter.emit(
        category="run",
        state="failed",
        phase="dispatch",
        actor="orchestrator",
        visibility="timeline",
        fallback_text='Traceback File "/tmp/private/main.beancount"',
        safe_detail_summary="ledger/main.beancount",
        display_args={
            "safe": "ok",
            "note": "git clone https://example.invalid/private.git",
            "relative": "./books/main.beancount",
        },
    )

    assert chunk["fallback_text"] is None
    assert chunk["safe_detail_summary"] is None
    assert chunk["display_args"] == {}


def test_activity_emitter_allows_only_safe_numeric_display_args() -> None:
    emitter = ActivityEmitter(run_id="run_123")

    chunk = emitter.emit(
        category="planning",
        state="completed",
        phase="planning",
        actor="planner",
        display_args={
            "task_count": 2,
            "tool_count": 3,
            "duration_ms": 1.2345,
            "balance": 1234.56,
            "total": 25,
            "nested": {"total": 10, "count": 1},
        },
    )

    assert chunk["display_args"] == {
        "task_count": 2,
        "tool_count": 3,
        "duration_ms": 1.234,
    }


def test_tool_and_node_events_are_ordered_and_only_reveal_public_names() -> None:
    emitter = ActivityEmitter(run_id="run_123")
    events = [
        emitter.node("agent", "started"),
        emitter.tool("ledger_open_account", "started"),
        emitter.tool("ledger_open_account", "completed"),
        emitter.tool("attachment_read", "started"),
        emitter.tool("attachment_search", "completed"),
        emitter.node("agent", "failed"),
    ]
    assert [chunk["sequence"] for chunk in events] == list(range(1, 7))
    assert len({chunk["event_id"] for chunk in events}) == len(events)
    assert events[1]["actor"] == "bookkeeper"
    assert events[2]["task_id"] == events[1]["task_id"] == "tool_ledger_open_account"
    assert events[3]["actor"] == "importer"
    assert events[3]["fallback_text"] == "Reading attachment"
    assert events[4]["fallback_text"] == "Finished searching attachment"
    assert events[5]["visibility"] == "timeline"


def test_model_supplied_names_and_nested_arguments_cannot_leak() -> None:
    emitter = ActivityEmitter(run_id="run_123")
    events = [
        emitter.tool("ledger_privatecanary", "started"),
        emitter.node("privatecanary", "failed"),
        emitter.emit(
            category="tool",
            state="failed",
            phase="execution",
            actor="agent",
            fallback_text="privatecanary",
            safe_detail_summary="privatecanary",
            display_args={
                "usage": {"count": 7},
                "extra": {"nested": "privatecanary"},
                "count": True,
                "duration_ms": float("nan"),
                "tool_count": "privatecanary",
            },
        ),
    ]
    assert "privatecanary" not in str(events)
    assert events[0]["task_id"] == "tool_unknown"
    assert events[-1]["display_args"] == {}
