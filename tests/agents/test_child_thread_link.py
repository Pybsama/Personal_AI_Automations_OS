"""Orchestrator delegation through a real ThreadEngine: the #300 link.

The PR-level half the review asked for coverage on: the orchestrator's
``thread_engine`` seam is wired with a *real* engine (the constructor
injection the composition root now uses), and one delegated external child
must open a thread under the parent task lineage — journaled on both
lineages, attested on the child rows, stamped with the delegation's own
policy — while a refusal from the engine degrades to the unlinked
pre-#300 shape without ever escaping the child lifecycle journaling (a
STARTED row and exactly one terminal row per child, the invariant the
guarded link preserves).

The fake adapter is a real
:class:`~paa.agents.invocation.SubagentAdapter` implementation registered
through the host's injection seam (:meth:`ChiefOrchestrator.register_adapter`),
so the lazy production registry never builds — the same determinism rule
``tests/agents/test_child_lifecycle.py`` states — and the engine is the
real :class:`~paa.thread.engine.ThreadEngine` over the test's ledger and
home, so the thread rows, the record file and the link land exactly as
production writes them.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from paa.agents.base import Agent, AgentContext, AgentMessage, AgentResult, MessageType
from paa.agents.invocation import (
    AdapterKind,
    InvocationContext,
    InvocationOutcome,
    InvocationResult,
)
from paa.agents.manifest import SubagentManifest, SubagentRegistry
from paa.agents.orchestrator import ChiefOrchestrator, TaskRequest
from paa.core.errors import PaaError
from paa.core.types import AgentRole, EventType, PermissionMode
from paa.ledger.events import LedgerEvent
from paa.ledger.mandate import Mandate, MandateBasis, PolicyVersion, RequesterAsserted, Scope
from paa.ledger.replay import replay
from paa.ledger.store import LedgerStore
from paa.sandbox.base import IsolationLevel, SandboxResult, SandboxSpec
from paa.thread.engine import ThreadEngine
from paa.thread.record import ThreadRecord

MANIFEST_ID = "ext-cmd"


class _NoopSandbox:
    """The engine's sandbox stand-in: create/link never touches it."""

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


class _Caller(Agent):
    role = AgentRole.WORKER
    can_delegate = True

    def __init__(self, target: str) -> None:
        super().__init__(name="caller")
        self._target = target

    async def handle(
        self, message: AgentMessage, ctx: AgentContext
    ) -> AgentResult[Any]:
        return await self.delegate(
            self._target, MessageType.DELEGATION, {"goal": "external work"}, ctx
        )


class _ScriptedAdapter:
    """A real SubagentAdapter implementation, scripted per test."""

    def __init__(
        self,
        *,
        result: InvocationResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.contexts: list[InvocationContext] = []
        self.invoke_count = 0
        self._result = result
        self._error = error

    async def invoke(self, ctx: InvocationContext) -> InvocationResult:
        self.invoke_count += 1
        self.contexts.append(ctx)
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def _manifest() -> SubagentManifest:
    return SubagentManifest(
        id=MANIFEST_ID,
        version="2",
        capabilities=frozenset({"refactor"}),
        harness_kind="command",
        mediation_mode="unmediated",
        evidence_tier="T1",
        resume="vendor-session",
        write_scope=frozenset({"workspace"}),
        env_allowlist=frozenset({"PAA_TEST_VAR"}),
        known_bypass_paths=frozenset({"declared bypass"}),
        expertise="labelled",
        binding_id="fake-alpha",
        wall_clock_limit_s=600,
    )


def _result(outcome: InvocationOutcome) -> InvocationResult:
    return InvocationResult(
        outcome=outcome,
        evidence_tier_achieved="T1",
        result_text="bounded output",
        result_digest="a" * 64,
        bypass_paths=frozenset({"declared bypass"}),
        exit_state="exit_0" if outcome is InvocationOutcome.COMPLETED else None,
        detail="",
    )


def _persisted_mandate(scope: Scope) -> Mandate:
    return Mandate(
        requester_asserted=RequesterAsserted(kind="cli", id="test"),
        basis=MandateBasis.EXPLICIT,
        policy_version=PolicyVersion(sha256="0" * 64, label="auto"),
        scope=scope,
    )


def _scope() -> Scope:
    """A bounded grant whose delegated authority covers the test manifest."""
    return Scope(
        budget=5,
        delegated_write_domains=["workspace"],
        allowed_capabilities=["refactor"],
        resume_policy="park",
    )


def _child_rows(events: list[LedgerEvent]) -> list[LedgerEvent]:
    return [
        event
        for event in events
        if event.event_type
        in {
            EventType.SUBAGENT_CHILD_STARTED,
            EventType.SUBAGENT_CHILD_FINISHED,
            EventType.SUBAGENT_CHILD_FAILED,
            EventType.SUBAGENT_CHILD_OUTCOME_UNKNOWN,
        }
    ]


async def _delegate(
    ledger: LedgerStore,
    adapter: _ScriptedAdapter,
    tmp_path: Path,
    *,
    workspace: Path | None = None,
) -> tuple[
    AgentResult[Any], list[LedgerEvent], ChiefOrchestrator, uuid.UUID, AgentContext
]:
    engine = ThreadEngine(ledger=ledger, home=tmp_path, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    orchestrator = ChiefOrchestrator(
        ledger,
        permission_mode=PermissionMode.AUTO,
        subagent_registry=SubagentRegistry(rows=[_manifest()]),
        thread_engine=engine,
    )
    orchestrator.register_adapter(AdapterKind.COMMAND, adapter)
    caller = _Caller(MANIFEST_ID)
    orchestrator.register(caller)
    request = TaskRequest(goal="delegate once")
    request.mandate = _persisted_mandate(_scope())
    correlation_id = await orchestrator.submit(request)
    ctx = AgentContext(
        correlation_id=correlation_id,
        permission_mode=PermissionMode.AUTO,
        metadata={"workspace_path": str(workspace or tmp_path)},
    )
    result = await caller.run(
        AgentMessage(
            task_id=uuid.uuid4(),
            correlation_id=correlation_id,
            sender="test",
            recipient="caller",
            intent=MessageType.DELEGATION,
        ),
        ctx,
    )
    events = await ledger.read_correlation(correlation_id)
    return result, events, orchestrator, correlation_id, ctx


async def test_delegation_opens_a_thread_linked_to_the_task_lineage(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    adapter = _ScriptedAdapter(result=_result(InvocationOutcome.COMPLETED))
    result, events, _, correlation_id, ctx = await _delegate(ledger, adapter, tmp_path)

    assert result.ok is True

    # The link is journaled on both lineages (the engine's own dual-ledger
    # row): the thread's and the parent task's.
    rows = _child_rows(events)
    assert [row.event_type for row in rows] == [
        EventType.SUBAGENT_CHILD_STARTED,
        EventType.SUBAGENT_CHILD_FINISHED,
    ]
    started, finished = rows
    thread_id = started.payload["thread_id"]
    task_links = [
        e for e in events if e.event_type is EventType.THREAD_LINKED_TO_TASK
    ]
    assert len(task_links) == 1
    assert task_links[0].payload == {
        "v": 1,
        "thread_id": thread_id,
        "task_correlation_id": str(correlation_id),
    }

    record = _record_of(ledger, thread_id, tmp_path)
    assert record.parent_task_correlation_id == str(correlation_id)
    assert record.default_harness == "fake-alpha"
    assert record.title == f"subagent:{MANIFEST_ID}"

    thread_events = await ledger.read_correlation(uuid.UUID(thread_id))
    assert [e.event_type for e in thread_events] == [
        EventType.MANDATE_GRANTED,
        EventType.THREAD_CREATED,
        EventType.THREAD_LINKED_TO_TASK,
    ]

    # The child rows attest the link: STARTED carries the thread id, and the
    # terminal row repeats it (#300's contract).
    assert started.payload["binding_id"] == "fake-alpha"
    assert finished.payload["thread_id"] == thread_id
    assert adapter.contexts[0].thread_id == thread_id

    # The mandate attests the grant the delegation actually runs under —
    # the context's AUTO mode, not PolicySettings()'s ASK default — and the
    # orchestrator as the requester.
    mandate = record.mandate
    assert mandate["policy_label"] == "AUTO"
    assert mandate["scope"]["permission_mode"] == "AUTO"
    assert mandate["requester_asserted"] == {
        "kind": "thread",
        "id": f"orchestrator:{ctx.task_id}",
    }

    # The link row is payload-only for the task's replay: no unknown events,
    # no phase change — the fold projects it silently.
    replayed = replay(events)
    assert replayed.unknown_events == []


def _record_of(ledger: LedgerStore, thread_id: str, home: Path) -> ThreadRecord:
    engine = ThreadEngine(ledger=ledger, home=home, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    return engine.load(thread_id)


async def test_a_second_delegation_reuses_the_linked_thread(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    adapter = _ScriptedAdapter(result=_result(InvocationOutcome.COMPLETED))
    engine = ThreadEngine(ledger=ledger, home=tmp_path, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    orchestrator = ChiefOrchestrator(
        ledger,
        permission_mode=PermissionMode.AUTO,
        subagent_registry=SubagentRegistry(rows=[_manifest()]),
        thread_engine=engine,
    )
    orchestrator.register_adapter(AdapterKind.COMMAND, adapter)
    caller = _Caller(MANIFEST_ID)
    orchestrator.register(caller)
    request = TaskRequest(goal="delegate twice")
    request.mandate = _persisted_mandate(_scope())
    correlation_id = await orchestrator.submit(request)
    ctx = AgentContext(
        correlation_id=correlation_id,
        permission_mode=PermissionMode.AUTO,
        metadata={"workspace_path": str(tmp_path)},
    )

    first = await caller.run(
        AgentMessage(
            task_id=uuid.uuid4(),
            correlation_id=correlation_id,
            sender="test",
            recipient="caller",
            intent=MessageType.DELEGATION,
        ),
        ctx,
    )
    second = await caller.run(
        AgentMessage(
            task_id=uuid.uuid4(),
            correlation_id=correlation_id,
            sender="test",
            recipient="caller",
            intent=MessageType.DELEGATION,
        ),
        ctx,
    )
    assert first.ok and second.ok

    events = await ledger.read_correlation(correlation_id)
    started_rows = [
        e for e in events if e.event_type is EventType.SUBAGENT_CHILD_STARTED
    ]
    assert len(started_rows) == 2
    thread_id = started_rows[0].payload["thread_id"]
    assert started_rows[1].payload["thread_id"] == thread_id

    # One thread per (task lineage, harness): the second delegation reused
    # the first's record, and the link row exists once — at the mint.
    records = engine.list_threads()
    assert [record.id for record in records] == [thread_id]
    task_links = [
        e for e in events if e.event_type is EventType.THREAD_LINKED_TO_TASK
    ]
    assert len(task_links) == 1
    assert adapter.contexts[1].thread_id == thread_id


async def test_a_link_refusal_degrades_to_unlinked_and_keeps_the_journal(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    # The declared workspace does not exist: the engine's create refuses
    # (the same ThreadError class an unverified binding raises), and the
    # link degrades — logged, unlinked — while the child lifecycle keeps its
    # invariant: STARTED, exactly one terminal row, no crash.
    adapter = _ScriptedAdapter(result=_result(InvocationOutcome.COMPLETED))
    from structlog.testing import capture_logs

    with capture_logs() as logs:
        result, events, _, _, _ = await _delegate(
            ledger, adapter, tmp_path, workspace=tmp_path / "absent"
        )

    assert result.ok is True
    rows = _child_rows(events)
    assert [row.event_type for row in rows] == [
        EventType.SUBAGENT_CHILD_STARTED,
        EventType.SUBAGENT_CHILD_FINISHED,
    ]
    assert "thread_id" not in rows[0].payload
    assert "thread_id" not in rows[1].payload

    engine = ThreadEngine(ledger=ledger, home=tmp_path, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    assert engine.list_threads() == []
    assert any(
        log.get("event") == "orchestrator.child_thread_link_failed" for log in logs
    )


async def test_a_link_refusal_with_a_refusing_adapter_journals_the_refused_fate(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    # The P2 shape the review named: once the engine is wired, its refusal
    # must not escape before the STARTED row — the adapter's own refusal is
    # the one that gets journaled, as the FAILED fate with its named reason.
    adapter = _ScriptedAdapter(
        error=PaaError(
            "the command manifest's harness binding does not resolve to a "
            "verified row",
            reason="ADAPTER_BINDING_REFUSED",
            manifest_id=MANIFEST_ID,
            binding_id="fake-alpha",
        )
    )
    result, events, _, _, _ = await _delegate(
        ledger, adapter, tmp_path, workspace=tmp_path / "absent"
    )

    assert result.ok is False
    rows = _child_rows(events)
    assert [row.event_type for row in rows] == [
        EventType.SUBAGENT_CHILD_STARTED,
        EventType.SUBAGENT_CHILD_FAILED,
    ]
    failed = rows[1]
    assert failed.payload["exit_state"] == "refused:ADAPTER_BINDING_REFUSED"
    assert failed.payload["parked"] is False
    assert "thread_id" not in rows[0].payload
    assert "thread_id" not in failed.payload

    engine = ThreadEngine(ledger=ledger, home=tmp_path, sandbox=_NoopSandbox())  # type: ignore[arg-type]
    assert engine.list_threads() == []


async def test_no_engine_wired_keeps_the_unlinked_shape(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    # The optional seam's default: a constructor that passes no engine (the
    # conformance path's shape) runs exactly the pre-#300 delegation.
    orchestrator = ChiefOrchestrator(
        ledger,
        permission_mode=PermissionMode.AUTO,
        subagent_registry=SubagentRegistry(rows=[_manifest()]),
    )
    adapter = _ScriptedAdapter(result=_result(InvocationOutcome.COMPLETED))
    orchestrator.register_adapter(AdapterKind.COMMAND, adapter)
    caller = _Caller(MANIFEST_ID)
    orchestrator.register(caller)
    request = TaskRequest(goal="delegate once")
    request.mandate = _persisted_mandate(_scope())
    correlation_id = await orchestrator.submit(request)
    ctx = AgentContext(
        correlation_id=correlation_id,
        permission_mode=PermissionMode.AUTO,
        metadata={"workspace_path": str(tmp_path)},
    )
    result = await caller.run(
        AgentMessage(
            task_id=uuid.uuid4(),
            correlation_id=correlation_id,
            sender="test",
            recipient="caller",
            intent=MessageType.DELEGATION,
        ),
        ctx,
    )
    assert result.ok is True
    events = await ledger.read_correlation(correlation_id)
    rows = _child_rows(events)
    assert [row.event_type for row in rows] == [
        EventType.SUBAGENT_CHILD_STARTED,
        EventType.SUBAGENT_CHILD_FINISHED,
    ]
    assert "thread_id" not in rows[0].payload
    assert "thread_id" not in rows[1].payload
    assert adapter.contexts[0].thread_id is None
