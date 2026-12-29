"""GET /tasks and GET /gates (#307)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest

from paa.core.types import EventType
from paa.ledger.events import LedgerEvent

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

pytestmark = pytest.mark.requires_api


async def _task(runtime: Any, goal: str, *, parked: bool) -> str:
    cid = uuid.uuid4()
    await runtime.ledger.append(
        LedgerEvent.create(cid, EventType.TASK_REQUESTED, payload={"request": {"goal": goal}})
    )
    if parked:
        await runtime.ledger.append(
            LedgerEvent.create(
                cid,
                EventType.AWAITING_HUMAN_ATTESTATION,
                agent_role="policy_risk",
                payload={"reason": "confirm the deploy"},
            )
        )
    return str(cid)


async def _task_at(runtime: Any, goal: str, *, parked: bool, at: datetime) -> str:
    """A lineage whose events are stamped at an explicit time (ordering tests)."""
    cid = uuid.uuid4()
    await runtime.ledger.append(
        LedgerEvent.create(
            cid,
            EventType.TASK_REQUESTED,
            payload={"request": {"goal": goal}},
            recorded_at=at,
        )
    )
    if parked:
        await runtime.ledger.append(
            LedgerEvent.create(
                cid,
                EventType.AWAITING_HUMAN_ATTESTATION,
                agent_role="policy_risk",
                payload={"reason": f"confirm {goal}"},
                recorded_at=at + timedelta(seconds=1),
            )
        )
    return str(cid)


async def test_lists_open_tasks_and_filters(client: TestClient, runtime: Any) -> None:
    plain = await _task(runtime, "one", parked=False)
    parked = await _task(runtime, "two", parked=True)

    everything = client.get("/tasks").json()
    assert {t["correlation_id"] for t in everything} == {plain, parked}
    waiting = client.get("/tasks", params={"phase": "AWAITING_HUMAN"}).json()
    assert [t["correlation_id"] for t in waiting] == [parked]
    assert client.get("/tasks", params={"requester": "nobody"}).json() == []


async def test_lists_open_gates_with_question_and_age(client: TestClient, runtime: Any) -> None:
    await _task(runtime, "one", parked=False)
    parked = await _task(runtime, "two", parked=True)

    (gate,) = client.get("/gates").json()
    assert gate["correlation_id"] == parked
    assert gate["role"] == "policy_risk"
    assert gate["question"] == "confirm the deploy"
    assert gate["age_seconds"] >= 0


async def test_a_package_shaped_gate_lists_its_question(
    client: TestClient, runtime: Any
) -> None:
    """A gate whose payload carries ``question`` (no ``reason``) still has one.

    ``OrchestratorGateSink`` — the production sink for pipeline-package gates —
    writes its attestation payload with ``question``/``evidence``/``origin``
    and no ``reason`` key, so the projection fold leaves ``awaiting_reason``
    ``None`` for that whole gate class. The listing reads the question from
    the attestation event itself, so the package path's gates surface their
    text exactly like the orchestrator's own ``reason``-shaped parks.
    """
    cid = uuid.uuid4()
    await runtime.ledger.append(
        LedgerEvent.create(
            cid, EventType.TASK_REQUESTED, payload={"request": {"goal": "deploy"}}
        )
    )
    await runtime.ledger.append(
        LedgerEvent.create(
            cid,
            EventType.AWAITING_HUMAN_ATTESTATION,
            agent_role="worker",
            payload={
                "question": "which region should the deploy target?",
                "evidence": {"plan_sha256": "abc123"},
                "origin": {"package": "deploy-helper", "version": "1.0.0"},
            },
        )
    )

    (gate,) = client.get("/gates").json()
    assert gate["correlation_id"] == str(cid)
    assert gate["role"] == "worker"
    assert gate["question"] == "which region should the deploy target?"
    assert gate["age_seconds"] >= 0


async def test_the_requester_filter_matches_a_mandates_asserted_requester(
    client: TestClient, runtime: Any
) -> None:
    """A real ``MANDATE_GRANTED`` event drives the requester filter.

    The degenerate case (``requester="nobody"`` → empty) only proves the
    mismatch branch; this drives the match: the mandate's asserted
    requester id surfaces on the task row and selects it, and nobody
    else's id does.
    """
    cid = uuid.uuid4()
    await runtime.ledger.append(
        LedgerEvent.create(
            cid, EventType.TASK_REQUESTED, payload={"request": {"goal": "owned"}}
        )
    )
    await runtime.ledger.append(
        LedgerEvent.create(
            cid,
            EventType.MANDATE_GRANTED,
            payload={
                "v": 1,
                "session_id": None,
                "requester_asserted": {"kind": "human", "id": "devansh"},
            },
        )
    )

    mine = client.get("/tasks", params={"requester": "devansh"}).json()
    assert [t["correlation_id"] for t in mine] == [str(cid)]
    assert mine[0]["requester"] == "devansh"
    assert mine[0]["goal"] == "owned"
    assert client.get("/tasks", params={"requester": "someone-else"}).json() == []


async def test_tasks_list_newest_updated_first(client: TestClient, runtime: Any) -> None:
    """The task listing is newest-updated-first, not insertion order."""
    base = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    older = await _task_at(runtime, "older", parked=False, at=base)
    newer = await _task_at(runtime, "newer", parked=False, at=base + timedelta(minutes=5))

    listed = [t["correlation_id"] for t in client.get("/tasks").json()]
    assert listed == [newer, older]


async def test_gates_list_longest_waiting_first_and_limit_caps_rows(
    client: TestClient, runtime: Any
) -> None:
    """Gates are longest-waiting first, and ``limit`` caps the rows returned."""
    base = datetime(2026, 12, 25, 12, 0, 0, tzinfo=UTC)
    young = await _task_at(
        runtime, "young", parked=True, at=base + timedelta(minutes=10)
    )
    old = await _task_at(runtime, "old", parked=True, at=base)

    listed = [g["correlation_id"] for g in client.get("/gates").json()]
    assert listed == [old, young]

    assert [g["correlation_id"] for g in client.get("/gates", params={"limit": 1}).json()] == [
        old
    ]
    assert client.get("/gates", params={"limit": 0}).status_code == 422
    assert client.get("/gates", params={"limit": 501}).status_code == 422
    assert client.get("/tasks", params={"limit": 0}).status_code == 422


def test_listings_require_the_bearer_token(client: TestClient) -> None:
    for path in ("/tasks", "/gates"):
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_an_unknown_phase_is_rejected(client: TestClient) -> None:
    assert client.get("/tasks", params={"phase": "nope"}).status_code == 422
