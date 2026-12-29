"""Tests for the shipped ``opencode-acp`` manifest and ACP mediation (#302).

Verifies that:
- ``opencode-acp`` ships with ``harness_kind="acp"``, ``mediation_mode="mediated"``,
  ``binding_id="opencode"``, and ``evidence_tier="T1"`` (honest against the
  binding's cap; claiming ``T2`` is refused with ``TIER_OVERCLAIM``).
- The ``opencode`` command row remains shipped as the unmediated fallback.
- Dispatching with ``required_mediation_mode="mediated"`` selects ``opencode-acp``,
  and ``AdapterKind.ACP`` is the routed adapter kind.
- Running the shipped ``opencode-acp`` manifest through ``AcpSubagentAdapter``
  with ``ToolPermissionPolicy`` enforces deterministic permission policy and
  never attests above the manifest's declared ``T1`` cap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from paa.acp.client import AcpClient
from paa.agents.acp_adapter import AcpSubagentAdapter, make_acp_client_factory
from paa.agents.dispatch import (
    DispatchMandate,
    DispatchTask,
    EnforcementObligations,
    SubagentAssignment,
    dispatch,
)
from paa.agents.invocation import (
    AdapterKind,
    InvocationContext,
    InvocationOutcome,
)
from paa.agents.manifest import (
    TIER_OVERCLAIM,
    SubagentManifest,
    SubagentRegistry,
    shipped_registry,
)
from paa.coder.permissions import ToolPermissionPolicy
from paa.core.errors import PaaError
from paa.core.types import PolicyProfile
from paa.sandbox.base import IsolationLevel, SandboxResult, SandboxSpec
from paa.thread.harness import get_binding


class _StubSandbox:
    """Answers the binding's version probe and refuses every other one-shot run.

    ``HarnessRunner.prepare()`` probes the installed CLI through ``sandbox.run``
    before the adapter hands the launch to the client's ``start`` (#301), and
    the ``opencode-acp`` row carries the verified ``>=1.19.6,<3.0.0`` range, so
    that probe is the one run this stub answers. The agent itself is never run
    one-shot — the ACP adapter drives it through the client — so any other
    command is a contract breach.
    """

    def __init__(self) -> None:
        self.specs: list[SandboxSpec] = []

    @property
    def name(self) -> str:
        return "stub-acp"

    @property
    def isolation_level(self) -> IsolationLevel:
        return IsolationLevel.NONE

    async def run(self, spec: SandboxSpec) -> SandboxResult:
        if spec.command[-1:] != ("--version",):
            raise AssertionError(f"ACP adapter must not call sandbox.run for {spec.command!r}")
        self.specs.append(spec)
        return SandboxResult(
            exit_code=0,
            stdout="1.19.6\n",
            stderr="",
            duration_ms=1.0,
            timed_out=False,
            killed_reason=None,
        )

    async def open(self, spec: SandboxSpec) -> Any:
        raise AssertionError("stub does not open duplex session")

    async def healthcheck(self) -> bool:
        return True


class _FakeAcpClient:
    def __init__(self) -> None:
        self.closed = False
        self.cancelled = False

    async def start(
        self,
        sandbox: Any,
        *,
        workspace: Path | str,
        env: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
        memory_mb: int = 256,
        cpu_cores: float = 0.5,
        allow_network: bool = False,
    ) -> None:
        return None

    async def initialize(self, *, timeout_seconds: float = 10.0) -> dict[str, Any]:
        return {"protocolVersion": 1, "agentCapabilities": {}}

    async def new_session(self, *, timeout_seconds: float = 10.0) -> str:
        return "sess-opencode-acp-1"

    async def prompt(
        self,
        session_id: str,
        text: str,
        *,
        on_update: Any = None,
        timeout_seconds: float = 60.0,
    ) -> str:
        if on_update is not None:
            await on_update({"update": {"sessionUpdate": "agent_message_chunk", "content": "ok"}})
        return "end_turn"

    async def cancel(self, session_id: str) -> None:
        self.cancelled = True

    async def close(self) -> None:
        self.closed = True


def _mandate() -> DispatchMandate:
    return DispatchMandate(
        policy=PolicyProfile.WORKSPACE_WRITE,
        allowed_write_scope=frozenset({"workspace"}),
        budget_remaining=5,
        resume_policy="vendor-session",
    )


def _task(*, mediation_mode: str | None = None) -> DispatchTask:
    return DispatchTask(
        task_id="t-opencode-302",
        required_capabilities=frozenset({"refactor"}),
        required_mediation_mode=mediation_mode,
    )


def test_opencode_acp_manifest_matches_binding_facts_and_keeps_fallback() -> None:
    registry = shipped_registry()
    acp = registry.get("opencode-acp")
    cmd = registry.get("opencode")
    binding = get_binding("opencode-acp", require_verified=True)

    assert acp.harness_kind == "acp"
    assert acp.mediation_mode == "mediated"
    assert acp.binding_id == "opencode-acp"
    assert acp.evidence_tier == binding.evidence_tier_cap == "T1"
    assert acp.known_bypass_paths == frozenset(binding.known_bypass_paths)
    assert acp.expertise == "labelled"

    assert cmd.harness_kind == "command"
    assert cmd.mediation_mode == "unmediated"
    assert cmd.binding_id == "opencode"


def test_opencode_acp_cannot_overclaim_t2_before_binding_upgrade() -> None:
    t2_clone = SubagentManifest(
        id="opencode-acp-t2",
        version="1",
        capabilities=frozenset({"refactor"}),
        harness_kind="acp",
        mediation_mode="mediated",
        evidence_tier="T2",
        resume="vendor-session",
        write_scope=frozenset({"workspace"}),
        env_allowlist=frozenset(),
        known_bypass_paths=frozenset({"declared bypass"}),
        expertise="labelled",
        binding_id="opencode-acp",
        wall_clock_limit_s=1800,
    )
    with pytest.raises(PaaError) as exc_info:
        SubagentRegistry(rows=[t2_clone])
    assert exc_info.value.details["reason"] == TIER_OVERCLAIM


def test_dispatch_selects_opencode_acp_for_mediated_and_command_for_unmediated() -> None:
    registry = shipped_registry()
    mediated = dispatch(_task(mediation_mode="mediated"), registry, _mandate())
    assert isinstance(mediated, SubagentAssignment)
    assert mediated.manifest_id == "opencode-acp"
    assert mediated.harness_kind == "acp"
    assert mediated.binding_id == "opencode-acp"

    fallback = dispatch(_task(mediation_mode="unmediated"), registry, _mandate())
    assert isinstance(fallback, SubagentAssignment)
    assert fallback.manifest_id == "claude-code"
    assert fallback.harness_kind == "command"
    assert registry.get("opencode").harness_kind == "command"


def test_make_acp_client_factory_constructs_policy_mediated_client() -> None:
    policy = ToolPermissionPolicy()
    factory = make_acp_client_factory(policy, None)
    client = factory(("/opt/opencode", "acp"))
    assert isinstance(client, AcpClient)
    assert client._policy is policy


async def test_opencode_acp_runs_through_adapter_and_stays_capped_at_t1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("paa.thread.harness.shutil.which", lambda name: "/opt/opencode")
    manifest = shipped_registry().get("opencode-acp")
    fake_client = _FakeAcpClient()
    seen_commands: list[tuple[str, ...]] = []

    def factory(command: tuple[str, ...]) -> _FakeAcpClient:
        seen_commands.append(command)
        return fake_client

    sandbox = _StubSandbox()
    adapter = AcpSubagentAdapter(
        sandbox=sandbox,
        policy=ToolPermissionPolicy(),
        ledger=None,
        client_factory=factory,
    )
    ctx = InvocationContext(
        invocation_id="inv-opencode-acp",
        correlation_id="corr-opencode-acp",
        parent_task_id="parent-1",
        child_task_id="child-1",
        manifest=manifest,
        mandate=_mandate(),
        obligations=EnforcementObligations(
            wall_clock_limit_s=30,
            wall_clock_enforced_by="paa",
            spend_cap=manifest.spend_cap,
            spend_enforced_by="provider",
        ),
        adapter_kind=AdapterKind.ACP,
        task_prompt="fix the failing test",
        timeout_s=30,
        env_release={},
        task_context=str(tmp_path),
    )

    result = await adapter.invoke(ctx)
    assert result.outcome is InvocationOutcome.COMPLETED
    assert result.evidence_tier_achieved == "T1"
    assert fake_client.closed is True
    assert len(seen_commands) == 1
    assert seen_commands[0] == ("/opt/opencode", "acp")
    assert "run" not in seen_commands[0]
    # The one one-shot run is the verified row's version probe (#301) and nothing else.
    assert [spec.command for spec in sandbox.specs] == [("/opt/opencode", "--version")]
