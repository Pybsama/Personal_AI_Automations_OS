"""Tests for the chat task-tools HTTP door and supporting API routes (#306)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest

from paa.api.app import create_app
from paa.chat.task_tools import CHAT_TASK_TOOL_NAMES, ChatTaskTools
from paa.config import PolicySettings, Settings
from paa.core.types import EventType
from paa.runtime import Runtime
from paa.sandbox.base import IsolationLevel, SandboxResult, SandboxSpec
from paa.thread.engine import ThreadEngine


class _NoopSandbox:
    @property
    def name(self) -> str:
        return "noop"

    @property
    def isolation_level(self) -> IsolationLevel:
        return IsolationLevel.NONE

    async def run(self, spec: SandboxSpec) -> SandboxResult:
        return SandboxResult(
            exit_code=0,
            stdout="",
            stderr="",
            duration_ms=1.0,
            timed_out=False,
            killed_reason=None,
        )


def test_chat_task_tools_never_exposes_gate_approval() -> None:
    assert "api_submit_task" in CHAT_TASK_TOOL_NAMES
    assert "api_task_status" in CHAT_TASK_TOOL_NAMES
    assert "api_swap_thread_harness" in CHAT_TASK_TOOL_NAMES
    assert "api_message_agent" in CHAT_TASK_TOOL_NAMES
    assert not any("gate" in name for name in CHAT_TASK_TOOL_NAMES)


@pytest.mark.asyncio
async def test_chat_task_tools_end_to_end_over_asgi(
    settings: Settings, tmp_path: Path
) -> None:
    pytest.importorskip("fastapi", reason="needs the api extra")
    token = "test-bearer-token-306"
    settings = settings.model_copy(update={"api_token": token})
    runtime = await Runtime.build(settings, run_recovery=False)
    try:
        await _run_end_to_end(runtime, tmp_path, token)
    finally:
        await runtime.close()


async def _run_end_to_end(runtime: Runtime, tmp_path: Path, token: str) -> None:
    app = create_app(runtime)
    transport = httpx.ASGITransport(app=app)

    door = ChatTaskTools(
        runtime.ledger,
        base_url="http://testserver",
        api_token=token,
        client_factory=lambda: httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ),
    )
    session_id = uuid.uuid4()

    # 1. Submit task: hardcoded run=False, pending_approval=True -> AWAITING_HUMAN
    submit_raw = await door.dispatch(
        "api_submit_task",
        {"goal": "refactor auth module", "run": True},
        session_id=session_id,
    )
    submit_data = json.loads(submit_raw)
    assert submit_data["phase"] == "AWAITING_HUMAN"
    assert submit_data["queued"] is False
    cid = submit_data["correlation_id"]

    # 2. Task status
    status_raw = await door.dispatch(
        "api_task_status",
        {"correlation_id": cid},
        session_id=session_id,
    )
    status_data = json.loads(status_raw)
    assert status_data["correlation_id"] == cid
    assert status_data["phase"] == "AWAITING_HUMAN"

    # 3. Message agent (planner)
    msg_raw = await door.dispatch(
        "api_message_agent",
        {"correlation_id": cid, "target": "planner", "content": "prioritize unit tests"},
        session_id=session_id,
    )
    msg_data = json.loads(msg_raw)
    assert msg_data == {"correlation_id": cid, "recorded": True, "target": "planner"}

    # 4. Swap thread harness
    ws = tmp_path / "ws"
    ws.mkdir()
    engine = ThreadEngine(
        ledger=runtime.ledger,
        home=runtime.settings.home,
        sandbox=_NoopSandbox(),  # type: ignore[arg-type]
    )
    thread = await engine.create_thread(
        title="swap target",
        workspace=ws,
        policy=PolicySettings(),
        default_harness="fake-alpha",
    )
    swap_raw = await door.dispatch(
        "api_swap_thread_harness",
        {"thread_id": thread.id, "to_harness": "fake-beta"},
        session_id=session_id,
    )
    swap_data = json.loads(swap_raw)
    assert swap_data["from_harness"] == "fake-alpha"
    assert swap_data["to_harness"] == "fake-beta"

    # 5. Verify LedgerToolJournal recorded calls on the chat session lineage
    session_events = await runtime.ledger.read_correlation(session_id)
    proposed = [e for e in session_events if e.event_type == EventType.TOOL_CALL_PROPOSED]
    completed = [e for e in session_events if e.event_type == EventType.TOOL_CALL_COMPLETED]
    assert len(proposed) == 4
    assert len(completed) == 4


@pytest.mark.asyncio
async def test_api_refuses_pending_approval_with_run_true(settings: Settings) -> None:
    pytest.importorskip("fastapi", reason="needs the api extra")
    token = "test-bearer-token-306"
    settings = settings.model_copy(update={"api_token": token})
    runtime = await Runtime.build(settings, run_recovery=False)
    try:
        app = create_app(runtime)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            resp = await client.post(
                "/tasks",
                json={"goal": "bad combo", "run": True, "pending_approval": True},
                headers={"Authorization": f"Bearer {token}"},
            )
            assert resp.status_code == 422
    finally:
        await runtime.close()
