"""Tests for chat->coder handoff, mandate_ref, and TUI task visibility (#430)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from typer.testing import CliRunner

from paa.cli.coder import _load_chat_handoff_context
from paa.cli.main import app as cli_app
from paa.config import Settings
from paa.core.types import EventType
from paa.ledger.events import LedgerEvent
from paa.ledger.store import LedgerStore
from paa.runtime import Runtime

pytest.importorskip("textual")
from paa.tui.chat.app import ChatApp
from paa.tui.chat.wiring import ChatWiring


@pytest.mark.asyncio
async def test_load_chat_handoff_context_reads_lineage_read_only(
    ledger: LedgerStore,
) -> None:
    missing = await _load_chat_handoff_context(ledger, uuid.uuid4())
    assert missing is None

    sid = uuid.uuid4()
    await ledger.append(
        LedgerEvent.create(
            sid,
            EventType.CHAT_SESSION_STARTED,
            payload={"v": 1, "scope": "personal", "mandate_ref": "tui", "model": "echo"},
        )
    )
    await ledger.append(
        LedgerEvent.create(
            sid,
            EventType.CHAT_SESSION_NAMED,
            payload={"v": 1, "name": "auth refactor", "source": "user"},
        )
    )
    await ledger.append(
        LedgerEvent.create(
            sid,
            EventType.CHAT_TURN_COMPLETED,
            payload={"v": 1, "turn_id": "t-1", "status": "completed"},
        )
    )
    before = len(await ledger.read_correlation(sid))
    ctx = await _load_chat_handoff_context(ledger, sid)
    after = len(await ledger.read_correlation(sid))
    assert before == after
    assert ctx is not None
    assert str(sid) in ctx
    assert "auth refactor" in ctx
    assert "t-1" in ctx


def test_agent_cli_rejects_invalid_chat_session_uuid() -> None:
    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        ["agent", "check status", "--chat-session", "not-a-valid-uuid"],
    )
    assert result.exit_code == 1
    assert "invalid --chat-session" in result.output


def test_agent_cli_refuses_list_tools_with_chat_session() -> None:
    """--list-tools would silently discard the session context — refuse it.

    The catalogue branch returns before the handoff block is reached, so
    without the refusal the explicitly-passed ``--chat-session`` is
    validated, printed past, and dropped with no hint (the same loud-door
    convention as ``--resume``/``--continue``).
    """
    runner = CliRunner()
    result = runner.invoke(
        cli_app,
        ["agent", "--list-tools", "--chat-session", str(uuid.uuid4())],
    )
    assert result.exit_code == 1
    assert "--list-tools and --chat-session are mutually exclusive" in result.output


@pytest.mark.asyncio
async def test_open_task_statuses_spends_the_budget_newest_first(
    settings: Settings,
) -> None:
    """The bounded open-task window keeps the freshest lineages (review P2).

    Once more than ``limit`` open task lineages exist, an oldest-first cut
    evicts exactly the most recently touched ones — so a just-parked
    AWAITING_HUMAN escalation, the row this badge exists to surface, is the
    first row an oldest-first badge silently drops. Twenty stale open
    tasks plus one fresh escalation: the fresh lineage must win the
    20-row budget.
    """
    rt = await Runtime.build(settings, run_recovery=False)
    try:
        stale_at = datetime(2020, 1, 1, tzinfo=UTC)
        for index in range(20):
            await rt.ledger.append(
                LedgerEvent.create(
                    uuid.uuid4(),
                    EventType.TASK_REQUESTED,
                    payload={"request": {"goal": f"stale task {index}"}},
                    recorded_at=stale_at + timedelta(seconds=index),
                )
            )
        fresh = uuid.uuid4()
        fresh_at = datetime(2026, 1, 1, tzinfo=UTC)
        await rt.ledger.append(
            LedgerEvent.create(
                fresh,
                EventType.TASK_REQUESTED,
                payload={"request": {"goal": "fresh escalation"}},
                recorded_at=fresh_at,
            )
        )
        await rt.ledger.append(
            LedgerEvent.create(
                fresh,
                EventType.AWAITING_HUMAN_ATTESTATION,
                payload={"reason": "needs operator approval"},
                recorded_at=fresh_at + timedelta(days=1),
            )
        )
        wiring = ChatWiring.from_runtime(rt)
        chat_app = ChatApp(wiring)
        statuses = await chat_app.open_task_statuses(limit=20)
        matched = [s for s in statuses if s["correlation_id"] == str(fresh)]
        assert len(matched) == 1
        assert matched[0]["phase"] == "AWAITING_HUMAN"
        assert matched[0]["is_escalated"] is True
        assert matched[0]["awaiting_reason"] == "needs operator approval"
        assert len(statuses) == 20
    finally:
        await rt.close()


@pytest.mark.asyncio
async def test_chat_app_open_task_statuses_surfaces_parked_escalations(
    settings: Settings,
) -> None:
    rt = await Runtime.build(settings, run_recovery=False)
    try:
        cid = await rt.submit("escalated task")
        await rt.ledger.append(
            LedgerEvent.create(
                cid,
                EventType.AWAITING_HUMAN_ATTESTATION,
                payload={"reason": "needs operator approval"},
            )
        )
        wiring = ChatWiring.from_runtime(rt)
        chat_app = ChatApp(wiring)
        statuses = await chat_app.open_task_statuses(limit=20)
        matched = [s for s in statuses if s["correlation_id"] == str(cid)]
        assert len(matched) == 1
        assert matched[0]["phase"] == "AWAITING_HUMAN"
        assert matched[0]["is_escalated"] is True
        assert matched[0]["awaiting_reason"] == "needs operator approval"
    finally:
        await rt.close()
