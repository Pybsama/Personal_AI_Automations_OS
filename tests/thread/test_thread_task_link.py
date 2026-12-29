"""Tests for linking ThreadEngine threads to parent task lineages (#300).

The thread vocabulary's fifth member, ``THREAD_LINKED_TO_TASK``, is pinned
here the way ``tests/thread/test_journal.py`` pins its other four: phase
inert (in ``_NO_PHASE_CHANGE``, never in ``_PHASE_MAP`` or
``TERMINAL_EVENTS``), folded silently by replay on both the thread's and
the parent task's lineage, and thread-only for recovery — a linked thread's
lineage is still control-plane audit, never requeued as task work.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from paa.config import PolicySettings
from paa.core.types import TERMINAL_EVENTS, EventType
from paa.ledger.recovery import _is_thread_only_lineage
from paa.ledger.replay import _NO_PHASE_CHANGE, _PHASE_MAP, replay
from paa.ledger.store import LedgerStore
from paa.thread.engine import ThreadEngine
from paa.thread.errors import ThreadError
from paa.thread.journal import THREAD_EVENT_TYPES


def test_the_link_event_is_phase_inert_and_never_terminal() -> None:
    etype = EventType.THREAD_LINKED_TO_TASK
    assert etype in THREAD_EVENT_TYPES
    assert etype in _NO_PHASE_CHANGE, f"{etype.value} must be informational"
    assert etype not in _PHASE_MAP, f"{etype.value} must not move a phase"
    assert etype not in TERMINAL_EVENTS, f"{etype.value} must never close a lineage"


async def test_create_thread_links_both_lineages_and_reuses_via_find(
    engine: ThreadEngine, ledger: LedgerStore, workspace: Path, policy: PolicySettings
) -> None:
    task_corr = uuid.uuid4()

    record = await engine.create_thread(
        title="implement feature",
        workspace=workspace,
        policy=policy,
        default_harness="fake-alpha",
        parent_task_correlation_id=task_corr,
    )
    assert record.parent_task_correlation_id == str(task_corr)

    thread_events = await ledger.read_correlation(record.correlation_id())
    task_events = await ledger.read_correlation(task_corr)

    # The thread's lineage: the grant, the birth naming its parent, the link.
    assert [e.event_type for e in thread_events] == [
        EventType.MANDATE_GRANTED,
        EventType.THREAD_CREATED,
        EventType.THREAD_LINKED_TO_TASK,
    ]
    assert thread_events[1].payload["parent_task_correlation_id"] == str(task_corr)

    # The link is symmetric: the same payload on the thread's and the parent
    # task's lineage.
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

    # Payload-only for either replay: no unknown events, no phase change.
    assert replay(thread_events).unknown_events == []
    replayed_task = replay(task_events)
    assert replayed_task.correlation_id == str(task_corr)
    assert replayed_task.unknown_events == []

    found = engine.find_by_parent_task(task_corr, default_harness="fake-alpha")
    assert found is not None
    assert found.id == record.id
    assert engine.find_by_parent_task(task_corr, default_harness="fake-beta") is None
    assert engine.find_by_parent_task(uuid.uuid4()) is None


async def test_a_linked_thread_lineage_is_thread_only_for_recovery(
    engine: ThreadEngine, ledger: LedgerStore, workspace: Path, policy: PolicySettings
) -> None:
    # The boot sweep's thread test is set membership: a lineage whose rows
    # are all thread vocabulary is SKIPPED_THREAD_LINEAGE — the link row must
    # not make a linked thread look like task work to requeue.
    record = await engine.create_thread(
        title="implement feature",
        workspace=workspace,
        policy=policy,
        default_harness="fake-alpha",
        parent_task_correlation_id=uuid.uuid4(),
    )
    events = await ledger.read_correlation(record.correlation_id())

    assert _is_thread_only_lineage(frozenset(e.event_type for e in events))


async def test_create_thread_rejects_invalid_parent_task_uuid(
    engine: ThreadEngine, workspace: Path, policy: PolicySettings
) -> None:
    # The refusal precedes the id mint, the mandate row and the file: nothing
    # is left behind for an unparseable parent.
    with pytest.raises(ThreadError, match="UUID"):
        await engine.create_thread(
            title="bad link",
            workspace=workspace,
            policy=policy,
            parent_task_correlation_id="not-a-uuid",
        )
    assert engine.list_threads() == []
