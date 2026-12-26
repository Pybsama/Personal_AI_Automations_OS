"""Read models for the open-task and open-gate listings (#307).

Both are derived from the ledger on each call; nothing here is stored.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from paa.api.schemas import OpenGateView, TaskSummaryView
from paa.core.types import EventType
from paa.ledger.recovery import open_task_correlations
from paa.ledger.replay import TaskPhase, project
from paa.models.base import redact

if TYPE_CHECKING:
    from paa.ledger.store import LedgerStore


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


async def list_open_gates(ledger: LedgerStore, *, limit: int = 100) -> list[OpenGateView]:
    """Questions waiting for a human, longest-waiting first."""
    gates: list[OpenGateView] = []
    now = datetime.now(UTC)
    for head in await open_task_correlations(ledger, limit=None):
        state = await project(ledger, head.correlation_id)
        if state.phase is not TaskPhase.AWAITING_HUMAN:
            continue
        asked = [
            e
            for e in await ledger.read_correlation(head.correlation_id)
            if e.event_type is EventType.AWAITING_HUMAN_ATTESTATION
        ]
        if not asked:
            continue
        gates.append(
            OpenGateView(
                correlation_id=str(head.correlation_id),
                role=asked[-1].agent_role or "",
                question=redact(str(state.awaiting_reason or "")),
                asked_at=asked[-1].recorded_at,
                age_seconds=max(0.0, (now - asked[-1].recorded_at).total_seconds()),
            )
        )
    gates.sort(key=lambda gate: gate.asked_at)
    return gates[:limit]
