"""Read models for the open-task and open-gate listings (#307).

Both are derived from the ledger on each call; nothing here is stored. The
module is importable without the ``api`` extra (no FastAPI) so operator
surfaces — the TUI autonomy panel and the chat ``/tasks`` and ``/gates``
commands — read the same models the HTTP routes serve.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from paa.api.schemas import OpenGateView, TaskSummaryView
from paa.core.types import EventType
from paa.ledger.recovery import open_task_correlations
from paa.ledger.replay import TaskPhase, project
from paa.ledger.store import LedgerStore
from paa.models.base import redact


async def list_open_tasks(
    ledger: LedgerStore,
    *,
    phase: TaskPhase | None = None,
    requester: str | None = None,
    limit: int = 100,
) -> list[TaskSummaryView]:
    """Non-terminal tasks, most recently updated first.

    ``requester`` matches the mandate's asserted requester id.
    """
    found: list[TaskSummaryView] = []
    for head in await open_task_correlations(ledger, limit=None, newest_first=True):
        state = await project(ledger, head.correlation_id)
        if phase is not None and state.phase is not phase:
            continue
        asserted: str | None = None
        for event in await ledger.read_correlation(head.correlation_id):
            if event.event_type is EventType.MANDATE_GRANTED:
                asserted = (event.payload.get("requester_asserted") or {}).get("id")
        if requester is not None and asserted != requester:
            continue
        found.append(
            TaskSummaryView(
                correlation_id=str(head.correlation_id),
                phase=state.phase.value,
                goal=redact(str(state.request.get("goal") or "")),
                requester=asserted,
            )
        )
        if len(found) >= limit:
            break
    return found


async def open_gate_view(
    ledger: LedgerStore,
    correlation_id: uuid.UUID,
    *,
    now: datetime | None = None,
) -> OpenGateView | None:
    """One lineage's open-gate row, or ``None`` when it asked no question.

    The fold behind :func:`list_open_gates` and the one the TUI autonomy
    panel reuses, so an operator surface and the HTTP read model can never
    disagree about what a waiting gate's question is (#307). The question is
    read from the attestation event itself, not from the projection's
    ``awaiting_reason``: the production package sink
    (:class:`~paa.agents.orchestrator.OrchestratorGateSink`) writes its
    payload with ``question``/``evidence``/``origin`` and no ``reason`` key,
    so the projection fold leaves ``awaiting_reason`` ``None`` for that
    whole gate class — while the full text sits on the very event this fold
    already reads. ``reason`` (the orchestrator's own parks) is the
    fallback, so both payload shapes surface their question.
    """
    if now is None:
        now = datetime.now(UTC)
    asked = [
        event
        for event in await ledger.read_correlation(correlation_id)
        if event.event_type is EventType.AWAITING_HUMAN_ATTESTATION
    ]
    if not asked:
        return None
    last = asked[-1]
    payload = last.payload or {}
    return OpenGateView(
        correlation_id=str(correlation_id),
        role=last.agent_role or "",
        question=redact(str(payload.get("question") or payload.get("reason") or "")),
        asked_at=last.recorded_at,
        age_seconds=max(0.0, (now - last.recorded_at).total_seconds()),
    )


async def list_open_gates(ledger: LedgerStore, *, limit: int = 100) -> list[OpenGateView]:
    """Questions waiting for a human, longest-waiting first."""
    gates: list[OpenGateView] = []
    now = datetime.now(UTC)
    for head in await open_task_correlations(ledger, limit=None):
        state = await project(ledger, head.correlation_id)
        if state.phase is not TaskPhase.AWAITING_HUMAN:
            continue
        view = await open_gate_view(ledger, head.correlation_id, now=now)
        if view is not None:
            gates.append(view)
    gates.sort(key=lambda gate: gate.asked_at)
    return gates[:limit]
