"""GET /tasks and GET /gates (#307)."""

from __future__ import annotations

import uuid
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


def test_listings_require_the_bearer_token(client: TestClient) -> None:
    for path in ("/tasks", "/gates"):
        assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_an_unknown_phase_is_rejected(client: TestClient) -> None:
    assert client.get("/tasks", params={"phase": "nope"}).status_code == 422
