"""Tests for linking ThreadEngine threads to parent task lineages (#300)."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from paa.config import PolicySettings
from paa.core.types import EventType
from paa.ledger.replay import replay
from paa.ledger.store import LedgerStore
from paa.sandbox.base import IsolationLevel, SandboxResult, SandboxSpec
from paa.thread.engine import ThreadEngine
from paa.thread.errors import ThreadError
from paa.thread.journal import THREAD_EVENT_TYPES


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


@pytest.mark.asyncio
async def test_create_thread_links_both_lineages_and_reuses_via_find(
    tmp_path: Path, ledger: LedgerStore
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    engine = ThreadEngine(ledger=ledger, home=tmp_path, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    task_corr = uuid.uuid4()

    record = await engine.create_thread(
        title="implement feature",
        workspace=ws,
        policy=PolicySettings(),
        default_harness="fake-alpha",
        parent_task_correlation_id=task_corr,
    )
    assert record.parent_task_correlation_id == str(task_corr)
    assert EventType.THREAD_LINKED_TO_TASK in THREAD_EVENT_TYPES

    thread_events = await ledger.read_correlation(record.correlation_id())
    task_events = await ledger.read_correlation(task_corr)

    thread_links = [
        e for e in thread_events if e.event_type == EventType.THREAD_LINKED_TO_TASK
    ]
    task_links = [
        e for e in task_events if e.event_type == EventType.THREAD_LINKED_TO_TASK
    ]
    assert len(thread_links) == 1
    assert len(task_links) == 1
    assert thread_links[0].payload == {
        "v": 1,
        "thread_id": record.id,
        "task_correlation_id": str(task_corr),
    }
    assert task_links[0].payload == thread_links[0].payload

    replayed = replay(task_events)
    assert replayed.correlation_id == str(task_corr)
    assert replayed.unknown_events == []

    found = engine.find_by_parent_task(task_corr, default_harness="fake-alpha")
    assert found is not None
    assert found.id == record.id
    assert engine.find_by_parent_task(task_corr, default_harness="fake-beta") is None
    assert engine.find_by_parent_task(uuid.uuid4()) is None


@pytest.mark.asyncio
async def test_create_thread_rejects_invalid_parent_task_uuid(
    tmp_path: Path, ledger: LedgerStore
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    engine = ThreadEngine(ledger=ledger, home=tmp_path, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    with pytest.raises(ThreadError, match="UUID"):
        await engine.create_thread(
            title="bad link",
            workspace=ws,
            policy=PolicySettings(),
            parent_task_correlation_id="not-a-uuid",
        )
