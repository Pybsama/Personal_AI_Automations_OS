from typing import Any

import pytest

from paa.agents.orchestrator import TaskRequest
from paa.core.errors import PaaError
from paa.core.types import AgentRole
from paa.ledger.store import LedgerStore

from .test_orchestrator import _FakeAgent, _orchestrator


@pytest.mark.parametrize("approved", [True, False])
async def test_gate_decision_records_the_asserted_approver(
    ledger: LedgerStore, approved: bool
) -> None:
    policy: Any = _FakeAgent(
        AgentRole.POLICY_RISK,
        {"decision": "STATUS_APPROVED", "requires_human_gate": True, "reason": "confirm"},
    )
    orch = _orchestrator(ledger, policy=policy)
    cid = await orch.submit(TaskRequest(goal="needs approval"))
    await orch.run(cid)
    who = {"kind": "user", "id": "alice"}

    with pytest.raises(PaaError, match="non-empty"):
        await orch.clear_human_gate(cid, approved=approved, approver={"kind": "user", "id": ""})
    await orch.clear_human_gate(cid, approved=approved, approver=who)

    last = (await ledger.read_correlation(cid))[-1]
    assert last.payload["approver_asserted"] == who
    assert last.payload["approver_self_asserted"] is True
    assert "authenticated_principal" not in last.payload


async def test_gate_decision_records_authenticated_principal_separately(
    ledger: LedgerStore,
) -> None:
    policy: Any = _FakeAgent(
        AgentRole.POLICY_RISK,
        {"decision": "STATUS_APPROVED", "requires_human_gate": True, "reason": "confirm"},
    )
    orch = _orchestrator(ledger, policy=policy)
    cid = await orch.submit(TaskRequest(goal="needs approval"))
    await orch.run(cid)
    who = {"kind": "user", "id": "alice"}

    await orch.clear_human_gate(
        cid,
        approved=True,
        approver=who,
        authenticated_principal="  api-bearer-token  ",
    )

    last = (await ledger.read_correlation(cid))[-1]
    assert last.payload["authenticated_principal"] == "api-bearer-token"
    assert last.payload["approver_asserted"] == who
    assert last.payload["approver_self_asserted"] is True


async def test_gate_decision_omits_whitespace_authenticated_principal(
    ledger: LedgerStore,
) -> None:
    policy: Any = _FakeAgent(
        AgentRole.POLICY_RISK,
        {"decision": "STATUS_APPROVED", "requires_human_gate": True, "reason": "confirm"},
    )
    orch = _orchestrator(ledger, policy=policy)
    cid = await orch.submit(TaskRequest(goal="needs approval"))
    await orch.run(cid)
    who = {"kind": "user", "id": "alice"}

    await orch.clear_human_gate(
        cid,
        approved=True,
        approver=who,
        authenticated_principal="   ",
    )

    last = (await ledger.read_correlation(cid))[-1]
    assert "authenticated_principal" not in last.payload
    assert last.payload["approver_asserted"] == who
    assert last.payload["approver_self_asserted"] is True
