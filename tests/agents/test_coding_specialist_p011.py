"""T12 — the pilot ``coding`` specialist (P-011, ADR-0041).

Pilot-first: exactly one specialist ships. Delegation reaches it only through
``ChiefOrchestrator.mediate_delegation`` (the sole agent→agent path), and a
recursion-guard block emits the *existing* ``STATE_ROLLBACK_TRIGGERED`` event
(resumable ``ROLLED_BACK``, never terminal) before returning the failure.
No new ``EventType`` member is created for this task.

The scripted model below follows ``tests/integration/conftest.py``'s
``ScriptedModel`` pattern: it answers by schema shape and records every call,
so routing can be asserted without spending a real model token.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from paa.agents.base import AgentContext, AgentMessage, MessageType
from paa.agents.orchestrator import ChiefOrchestrator, TaskRequest
from paa.coder.agent import MUTATING_RUNTIME_TOOLS
from paa.coder.permissions import DEFAULT_MUTATING_TOOLS
from paa.core.types import (
    TERMINAL_EVENTS,
    AgentRole,
    ComplexityModality,
    EventType,
    PermissionMode,
)
from paa.ledger.replay import TaskPhase, project
from paa.ledger.store import LedgerStore


class _ScriptedTurnModel:
    """A ``ModelLike`` scripted double answering the constrained turn schema.

    Mirrors ``tests/integration/conftest.py::ScriptedModel`` (answer by schema
    shape, record every call) for the coder constrained-JSON turn shape
    ``{text, tool_calls[]}`` that ``turn_schema`` declares.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def complete_structured(
        self, prompt: str, schema: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema": schema, "kwargs": kwargs})
        props = schema.get("properties", {})
        if "tool_calls" in props:
            enum = props["tool_calls"]["items"]["properties"]["name"].get("enum", [])
            # The enum must be the offered surface and nothing else.
            assert enum, "turn schema must enumerate the offered tools"
            return {"text": "scripted coding turn", "tool_calls": []}
        return {}


def _matches_any_glob(name: str, globs: tuple[str, ...]) -> bool:
    import fnmatch

    return any(fnmatch.fnmatch(name, pattern) for pattern in globs)


class _ProposingModel:
    """A ``ModelLike`` double returning one tool_calls-bearing turn.

    The pre-#410 shape this file's other doubles never produced: a
    constrained turn that actually proposes calls, so the executor's
    gate order (not just the turn's parse) is what runs. One proposing
    turn and then a text-only one: since #305 the specialist executes
    through the shared coder loop, which would otherwise keep re-running
    the same proposals step after step, so the double answers the way
    #410's contract describes the conversation — one constrained turn
    whose proposals are the whole of the work.
    """

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self._calls = calls
        self.turns = 0

    async def complete_structured(
        self, prompt: str, schema: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        self.turns += 1
        if self.turns == 1:
            return {"text": "scripted coding turn", "tool_calls": self._calls}
        return {"text": "done after the calls", "tool_calls": []}


class _StubTool:
    """A ``Tool`` double that records its runs and returns a fixed string."""

    def __init__(self, name: str, *, result: str = "stub tool ok") -> None:
        self.name = name
        self.description = f"stub {name}"
        self.runs: list[dict[str, Any]] = []
        self._result = result

    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def run(self, arguments: Mapping[str, Any]) -> str:
        self.runs.append(dict(arguments))
        return self._result


def _delegation(goal: str, cid: Any = None) -> AgentMessage:
    """One delegation message addressed to the specialist."""
    correlation = cid if cid is not None else uuid.uuid4()
    return AgentMessage(
        task_id=uuid.uuid4(),
        correlation_id=correlation,
        sender="orchestrator",
        recipient="coding",
        intent=MessageType.DELEGATION,
        payload={"goal": goal},
    )


def _orchestrator(ledger: LedgerStore, *, with_coding: bool = True) -> ChiefOrchestrator:
    from paa.agents.specialists.coding import CodingSpecialist

    kwargs: dict[str, Any] = {"permission_mode": PermissionMode.AUTO}
    if with_coding:
        kwargs["coding"] = CodingSpecialist(model=_ScriptedTurnModel())
    return ChiefOrchestrator(ledger, **kwargs)


def _ctx(
    cid: Any,
    *,
    modality: ComplexityModality = ComplexityModality.COMPLEX,
    depth: int = 0,
    mode: PermissionMode = PermissionMode.AUTO,
) -> AgentContext:
    return AgentContext(
        correlation_id=cid,
        modality=modality,
        permission_mode=mode,
        recursion_depth=depth,
    )


async def _rollback_events(ledger: LedgerStore, cid: Any) -> list[Any]:
    events = await ledger.read_correlation(cid)
    return [e for e in events if e.event_type is EventType.STATE_ROLLBACK_TRIGGERED]


class TestRoleAndRegistration:
    def test_coding_specialist_role_value_is_additive(self) -> None:
        assert AgentRole.CODING_SPECIALIST.value == "coding_specialist"
        # Additive only: the nine hierarchy roles plus the router still exist.
        values = {r.value for r in AgentRole}
        assert {
            "chief_orchestrator",
            "router",
            "context_builder_planner",
            "strategic_planner",
            "policy_risk",
            "context_builder_worker",
            "worker",
            "critic",
            "memory_creator",
            "memory_curator",
        } <= values

    def test_specialist_package_exports_only_coding(self) -> None:
        """The package ships exactly two files: `__init__` + `coding`.

        A `hasattr` check cannot catch a stub module (the package never
        imports submodules), so the lock is on the file set itself — a new
        ``specialists/<name>.py`` for a gated specialist fails here until
        the pilot gate admits it (TREV R-W5-005).
        """
        import paa.agents.specialists as pkg

        assert pkg.CodingSpecialist is not None
        files = sorted(p.name for p in Path(pkg.__file__).parent.glob("*.py"))
        assert files == ["__init__.py", "coding.py"]

    def test_no_new_event_type_member(self) -> None:
        # The block path reuses the existing rollback event; adding a member
        # would be scope creep the ADR explicitly rejects.
        names = [e.name for e in EventType]
        assert "STATE_ROLLBACK_TRIGGERED" in names
        assert not any("CODING" in n for n in names)

    def test_rollback_event_stays_resumable_not_terminal(self) -> None:
        # ADR-0041 + live code rule: ROLLED_BACK is resumable. The plan's
        # "terminal in replay" sub-claim is misclassified; code is the authority.
        assert EventType.STATE_ROLLBACK_TRIGGERED not in TERMINAL_EVENTS

    def test_registered_name_is_coding(self, ledger: LedgerStore) -> None:
        orch = _orchestrator(ledger)
        assert orch.get("coding") is not None
        assert orch.get("coding") is not None
        assert orch.get("coding_specialist") is None  # one name only

    def test_coding_specialist_is_leaf(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist

        spec = CodingSpecialist()
        assert spec.role is AgentRole.CODING_SPECIALIST
        assert spec.name == "coding"
        assert spec.can_delegate is False


class TestToolSurfacePolicy:
    def test_every_mutating_tool_is_covered_by_policy(self) -> None:
        """Pin the exact mutating set and the exact read-only half.

        A mutating tool matching neither the globs nor the build tuple
        becomes read-only-by-accident (AGENTS.md coder rule). The two exact
        pins make that failure loud: a *new* mutating tool anywhere in
        ``CODING_TOOL_NAMES`` (glob-matched or not) fails until a human
        classifies it — either by growing the expected mutating set here
        or by the read-only half no longer equalling ``READ_ONLY_TOOLS``
        (REV R-W5-005; the previous form was tautological and could not
        fail for exactly this case).
        """
        from paa.agents.specialists.coding import CODING_TOOL_NAMES
        from paa.coder.runtime_tools import READ_ONLY_TOOLS

        mutating = {
            n
            for n in CODING_TOOL_NAMES
            if _matches_any_glob(n, DEFAULT_MUTATING_TOOLS) or n in MUTATING_RUNTIME_TOOLS
        }
        # N1.5 pin growth (deliberate): the pilot now offers the work-tool
        # catalogue too, so the mutating half is the runtime triple plus the
        # six glob-matched work-tool mutating names. Any new mutating name
        # fails here until a human classifies it — see the docstring above.
        assert mutating == {
            "submit_task",
            "run_task",
            "remember_fact",
            "write_file",
            "edit_file",
            "apply_patch",
            "bash",
            "git_stage",
            "git_commit",
        }
        read_only = set(CODING_TOOL_NAMES) - mutating
        assert read_only == set(READ_ONLY_TOOLS)
        assert set(CODING_TOOL_NAMES) == read_only | mutating

    def test_tool_names_are_in_constrained_enum(self) -> None:
        from paa.agents.specialists.coding import CODING_TOOL_NAMES
        from paa.coder.model_adapter import turn_schema

        schema = turn_schema(list(CODING_TOOL_NAMES))
        enum = schema["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"]
        assert sorted(enum) == sorted(CODING_TOOL_NAMES)


class TestRoutingT12:
    async def test_fifty_scripted_tasks_delegate_successfully_over_50_lineages(
        self, ledger: LedgerStore
    ) -> None:
        """T12: 50 scripted coding tasks delegate successfully over 50 lineages.

        This proves *delegation success*, not routing precision: the target
        is named ("coding") so the router is bypassed per ADR-0041 (the
        router is bypassed when the target is named), and no classifier
        exists anywhere in this path (correctly, per that ADR). A future
        router change that misroutes coding work to another specialist
        would leave this test green, and that is exactly why it is not
        called a precision gate — do NOT invent a classifier to make it
        one (TREV R-W5-002). When a classification path exists, its test
        asserts the target *chosen*, not just success. Each task is its own
        lineage (the delegation graph is per-correlation, so sharing one
        correlation would trip the node ceiling).
        """
        orch = _orchestrator(ledger)
        routed = 0
        for i in range(50):
            cid = await orch.submit(
                TaskRequest(goal=f"coding task {i}", modality=ComplexityModality.COMPLEX)
            )
            result = await orch.mediate_delegation(
                sender="orchestrator",
                target="coding",
                intent=MessageType.DELEGATION,
                payload={"goal": f"coding task {i}"},
                ctx=_ctx(cid),
            )
            if result.ok:
                routed += 1
        assert routed >= 45, f"delegation success {routed}/50 below the 90% gate"

    async def test_unknown_target_is_failure_not_crash(self, ledger: LedgerStore) -> None:
        orch = _orchestrator(ledger)
        cid = await orch.submit(
            TaskRequest(goal="unknown", modality=ComplexityModality.COMPLEX)
        )
        result = await orch.mediate_delegation(
            sender="orchestrator",
            target="ghost",
            intent=MessageType.DELEGATION,
            payload={"goal": "x"},
            ctx=_ctx(cid),
        )
        assert result.ok is False
        assert "no agent registered" in str((result.error or {}).get("message", ""))

    async def test_disabled_coding_is_no_agent_failure(self, ledger: LedgerStore) -> None:
        """`specialists.coding.enabled=False` means the agent is not registered:
        delegation returns the no-agent failure, not a crash or a silent queue."""
        orch = _orchestrator(ledger, with_coding=False)
        cid = await orch.submit(
            TaskRequest(goal="disabled", modality=ComplexityModality.COMPLEX)
        )
        result = await orch.mediate_delegation(
            sender="orchestrator",
            target="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "x"},
            ctx=_ctx(cid),
        )
        assert result.ok is False
        assert "no agent registered" in str((result.error or {}).get("message", ""))

    async def test_empty_payload_does_not_crash_specialist(
        self, ledger: LedgerStore
    ) -> None:
        orch = _orchestrator(ledger)
        cid = await orch.submit(
            TaskRequest(goal="empty packet", modality=ComplexityModality.COMPLEX)
        )
        result = await orch.mediate_delegation(
            sender="orchestrator",
            target="coding",
            intent=MessageType.DELEGATION,
            payload={},
            ctx=_ctx(cid),
        )
        assert result.ok is True


class TestDepthBlockEmitsRollback:
    async def test_depth_above_ceiling_blocked_and_emits_rollback(
        self, ledger: LedgerStore
    ) -> None:
        """Depth>2 (COMPLEX ceiling=2) is blocked AND the ledger records
        STATE_ROLLBACK_TRIGGERED under the task's correlation_id."""
        orch = _orchestrator(ledger)
        cid = await orch.submit(
            TaskRequest(goal="too deep", modality=ComplexityModality.COMPLEX)
        )
        result = await orch.mediate_delegation(
            sender="orchestrator",
            target="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "x"},
            ctx=_ctx(cid, depth=2),  # child depth 3 > ceiling 2
        )
        assert result.ok is False
        error = result.error or {}
        assert error["error_type"] == "RecursionGuardError"
        assert error["depth"] == 3
        assert error["ceiling"] == 2

        events = await _rollback_events(ledger, cid)
        assert len(events) == 1
        event = events[0]
        assert event.correlation_id == cid
        assert event.payload["reason"] == "delegation_recursion_block"
        assert event.payload["depth"] == 3
        assert event.payload["ceiling"] == 2
        assert event.payload["target"] == "coding"

    async def test_replay_rebuilds_rolled_back_and_rollback_count(
        self, ledger: LedgerStore
    ) -> None:
        orch = _orchestrator(ledger)
        cid = await orch.submit(
            TaskRequest(goal="replay", modality=ComplexityModality.COMPLEX)
        )
        await orch.mediate_delegation(
            sender="orchestrator",
            target="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "x"},
            ctx=_ctx(cid, depth=2),
        )
        projection = await project(ledger, cid)
        assert projection.phase is TaskPhase.ROLLED_BACK
        assert projection.rollback_count == 1

    async def test_redelivered_rollback_suppressed_once(
        self, ledger: LedgerStore
    ) -> None:
        """Idempotency by the full ADR-0008 key: the same block emitted twice
        (redelivery) is recorded once."""
        orch = _orchestrator(ledger)
        cid = await orch.submit(
            TaskRequest(goal="idem", modality=ComplexityModality.COMPLEX)
        )
        for _ in range(2):
            result = await orch.mediate_delegation(
                sender="orchestrator",
                target="coding",
                intent=MessageType.DELEGATION,
                payload={"goal": "x"},
                ctx=_ctx(cid, depth=2),
            )
            assert result.ok is False
        events = await _rollback_events(ledger, cid)
        assert len(events) == 1
        projection = await project(ledger, cid)
        assert projection.rollback_count == 1

    async def test_self_delegation_is_cycle_block(self, ledger: LedgerStore) -> None:
        orch = _orchestrator(ledger)
        cid = await orch.submit(
            TaskRequest(goal="self", modality=ComplexityModality.COMPLEX)
        )
        result = await orch.mediate_delegation(
            sender="coding",
            target="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "x"},
            ctx=_ctx(cid),
        )
        assert result.ok is False
        error = result.error or {}
        assert error["error_type"] == "RecursionGuardError"
        assert error.get("cycle") == ["coding", "coding"]


class TestRuntimeRegistration:
    async def test_runtime_registers_coding_only_when_enabled(
        self, tmp_path: Path
    ) -> None:
        from paa.config import Settings
        from paa.runtime import Runtime

        home = tmp_path / "paa_home"
        home.mkdir(parents=True, exist_ok=True)
        settings = Settings(home=home)
        settings.sandbox.backend = "subprocess"
        settings.specialists.coding.enabled = True
        rt = await Runtime.build(
            settings,
            model_adapter=_ScriptedTurnModel(),
            run_recovery=False,
            enable_optional_backends=False,
        )
        try:
            assert rt.agents.get("coding") is not None
            assert rt.orchestrator.get("coding") is not None
        finally:
            await rt.close()

    async def test_runtime_binds_the_specialists_executor(self, tmp_path: Path) -> None:
        """The build wires the coder catalogue + policy into the specialist.

        The executor is bound after the runtime exists (its tools reach
        ``rt.submit`` / ``rt.run``), so this pins the binding itself: a
        coding specialist registered by a built runtime has an executor, and
        the executor's catalogue is the runtime's own nine tools.
        """
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.config import Settings
        from paa.runtime import Runtime

        home = tmp_path / "paa_home"
        home.mkdir(parents=True, exist_ok=True)
        settings = Settings(home=home)
        settings.sandbox.backend = "subprocess"
        settings.specialists.coding.enabled = True
        rt = await Runtime.build(
            settings,
            model_adapter=_ScriptedTurnModel(),
            run_recovery=False,
            enable_optional_backends=False,
        )
        try:
            coding = rt.agents.get("coding")
            assert isinstance(coding, CodingSpecialist)
            assert coding.executor_wired
        finally:
            await rt.close()

    async def test_runtime_binds_an_executor_that_actually_runs(
        self, tmp_path: Path
    ) -> None:
        """End-to-end: a proposed call executes against the live runtime.

        ``check_runtime`` is standing-allowed (read-only), so under the
        bound policy it executes without a prompt and its result lands in
        ``tool_results`` — the proof the pre-#410 contract could not offer:
        a proposal that became work.
        """
        from paa.config import Settings
        from paa.runtime import Runtime

        home = tmp_path / "paa_home"
        home.mkdir(parents=True, exist_ok=True)
        settings = Settings(home=home)
        settings.sandbox.backend = "subprocess"
        settings.specialists.coding.enabled = True
        rt = await Runtime.build(
            settings,
            model_adapter=_ProposingModel(
                [{"name": "check_runtime", "arguments": {}}]
            ),
            run_recovery=False,
            enable_optional_backends=False,
        )
        try:
            specialist = rt.agents.get("coding")
            assert specialist is not None
            result = await specialist.run(
                _delegation("report the live runtime"), _ctx(uuid.uuid4())
            )
            assert result.ok, result
            outcomes = result.value["tool_results"]
            assert [o["outcome"] for o in outcomes] == ["executed"]
            assert "permission_mode" in outcomes[0]["result"]
        finally:
            await rt.close()

    async def test_runtime_default_does_not_register_coding(
        self, tmp_path: Path
    ) -> None:
        from paa.config import Settings
        from paa.runtime import Runtime

        home = tmp_path / "paa_home"
        home.mkdir(parents=True, exist_ok=True)
        settings = Settings(home=home)
        settings.sandbox.backend = "subprocess"
        assert settings.specialists.coding.enabled is False
        rt = await Runtime.build(
            settings,
            model_adapter=_ScriptedTurnModel(),
            run_recovery=False,
            enable_optional_backends=False,
        )
        try:
            assert "coding" not in rt.agents
            assert rt.orchestrator.get("coding") is None
        finally:
            await rt.close()


# Structural note (policy-mirror decision): `test_policy_agent_has_no_model_dependency`
# asserts the policy agent holds no model because the security decision must not
# call one. The coding specialist is the opposite by design — it is a reasoning
# agent on the constrained-JSON seam — so the mirror assertion does not apply.
# Instead the structural property pinned here is that delegation *into* it is
# the only entry point: it cannot delegate back out (can_delegate is False).
@pytest.mark.parametrize("depth", [0, 1, 2])
async def test_coding_never_delegates_out(
    ledger: LedgerStore, depth: int
) -> None:
    orch = _orchestrator(ledger)
    coding = orch.get("coding")
    assert coding is not None
    assert coding.can_delegate is False


class TestRoutingContext:
    """The specialist's model call must carry the delegation's routing context.

    The escalation router decides *whether this call may leave the machine*
    from the modality and the permission mode, and attributes the crossing
    to the lineage from the correlation id. A specialist that drops them
    escalates under the adapter's permissive default mode and records any
    crossing against a synthetic correlation id — the escalation policy is
    bypassed and the audit trail cannot say which task's work left.

    The planner, critic and router all forward this context
    (``reasoning.py``); the specialist answers to the same rule, and the
    scripted model records every call, so the captured request is asserted
    directly.
    """

    async def test_the_model_call_carries_modality_mode_lineage_and_reason(
        self,
    ) -> None:
        from paa.agents.specialists.coding import CodingSpecialist

        model = _ScriptedTurnModel()
        specialist = CodingSpecialist(model=model)
        cid = uuid.uuid4()
        ctx = AgentContext(
            correlation_id=cid,
            modality=ComplexityModality.COMPLEX,
            permission_mode=PermissionMode.SUPERVISED,
        )
        message = AgentMessage(
            task_id=uuid.uuid4(),
            correlation_id=cid,
            sender="orchestrator",
            recipient="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "fix the flaky login test"},
        )

        result = await specialist.run(message, ctx)

        assert result.ok, result
        assert len(model.calls) == 1
        kwargs = model.calls[0]["kwargs"]
        assert kwargs["modality"] is ComplexityModality.COMPLEX
        assert kwargs["permission_mode"] is PermissionMode.SUPERVISED
        assert kwargs["correlation_id"] == cid
        assert kwargs["reason"] == "coding delegation"


class TestAnExplicitNullTextKeepsTheDeterministicText:
    """A provider that ignores ``response_format`` can return ``{"text": null}``.

    ``dict.get``'s default only fires on a *missing* key, so the old
    ``str(raw.get("text", text))`` narrated the literal string ``"None"`` for
    an explicit null. Only a real string replaces the deterministic
    acceptance text — the same defensive posture the seam adapter takes.
    """

    async def test_an_explicit_null_text_does_not_render_the_string_none(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist

        class _NullTextModel:
            async def complete_structured(
                self, prompt: str, schema: dict[str, Any], **kwargs: Any
            ) -> dict[str, Any]:
                return {"text": None, "tool_calls": []}

        specialist = CodingSpecialist(model=_NullTextModel())
        message = AgentMessage(
            task_id=uuid.uuid4(),
            correlation_id=uuid.uuid4(),
            sender="orchestrator",
            recipient="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "fix it"},
        )

        result = await specialist.run(message, _ctx(uuid.uuid4()))

        assert result.ok, result
        assert result.value is not None
        text = result.value["text"]
        assert text == "coding specialist accepted delegation (goal='fix it')"
        assert "None" not in text


class TestTheExecutor:
    """#410: a tool_calls-bearing turn meets the coder's own gate order.

    Each proposed call runs sequentially through permission → confirm →
    execute, and the per-call outcome folds into the ``AgentResult`` as
    ``tool_results`` — a proposal that became work, or a refusal the caller
    can read, never a proposal mistaken for work.
    """

    async def test_calls_execute_in_order_and_results_fold_into_the_result(
        self,
    ) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        first = _StubTool("check_runtime", result="first ok")
        second = _StubTool("read_ledger", result="second ok")
        specialist = CodingSpecialist(
            model=_ProposingModel(
                [
                    {"name": "check_runtime", "arguments": {"x": 1}},
                    {"name": "read_ledger", "arguments": {"y": 2}},
                ]
            ),
            tools={"check_runtime": first, "read_ledger": second},
            permissions=ToolPermissionPolicy(mode=CoderMode.BYPASS),
        )

        result = await specialist.run(_delegation("run two reads"), _ctx(uuid.uuid4()))

        assert result.ok, result
        value = result.value
        assert len(value["tool_calls"]) == 2  # the proposals stay, as the audit trail
        assert [o["outcome"] for o in value["tool_results"]] == ["executed", "executed"]
        assert value["tool_results"][0]["result"] == "first ok"
        assert value["tool_results"][1]["result"] == "second ok"
        # Sequential, in proposal order:
        assert first.runs == [{"x": 1}]
        assert second.runs == [{"y": 2}]

    async def test_a_permission_deny_is_the_calls_failure_not_the_turns(
        self,
    ) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        bash = _StubTool("bash")
        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "bash", "arguments": {"argv": ["ls"]}}]),
            tools={"bash": bash},
            permissions=ToolPermissionPolicy(mode=CoderMode.BYPASS, deny=["bash"]),
        )

        result = await specialist.run(_delegation("run a shell"), _ctx(uuid.uuid4()))

        assert result.ok, result  # the turn succeeded; the call was refused
        outcome = result.value["tool_results"][0]
        assert outcome["outcome"] == "denied"
        assert "permission denied" in outcome["result"]
        assert bash.runs == []  # a deny means the tool never ran

    async def test_plan_mode_refuses_the_mutating_call(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        remember = _StubTool("remember_fact")
        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "remember_fact", "arguments": {"fact": "x"}}]),
            tools={"remember_fact": remember},
            permissions=ToolPermissionPolicy(mode=CoderMode.PLAN),
        )

        result = await specialist.run(_delegation("write a fact"), _ctx(uuid.uuid4()))

        assert result.ok, result
        outcome = result.value["tool_results"][0]
        assert outcome["outcome"] == "denied"
        assert "plan mode forbids mutating tools" in outcome["result"]
        assert remember.runs == []

    async def test_an_ask_call_approved_by_the_confirm_callback_executes(
        self,
    ) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import ToolPermissionPolicy

        remember = _StubTool("remember_fact")
        seen: list[tuple[str, dict[str, Any], str]] = []

        async def confirm(tool: str, args: dict[str, Any], reason: str) -> bool:
            seen.append((tool, args, reason))
            return True

        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "remember_fact", "arguments": {"fact": "x"}}]),
            tools={"remember_fact": remember},
            permissions=ToolPermissionPolicy(),  # ASK posture, no allow rules
            confirm=confirm,
        )

        result = await specialist.run(
            _delegation("write a fact"), _ctx(uuid.uuid4(), mode=PermissionMode.ASK)
        )

        assert result.ok, result
        assert [o["outcome"] for o in result.value["tool_results"]] == ["executed"]
        assert remember.runs == [{"fact": "x"}]
        # The callback saw the policy's reason, not an empty one:
        assert seen[0][0] == "remember_fact"
        assert seen[0][2]

    async def test_an_ask_call_declined_by_the_confirm_callback_is_the_calls_failure(
        self,
    ) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import ToolPermissionPolicy

        remember = _StubTool("remember_fact")

        async def refuse(tool: str, args: dict[str, Any], reason: str) -> bool:
            return False

        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "remember_fact", "arguments": {"fact": "x"}}]),
            tools={"remember_fact": remember},
            permissions=ToolPermissionPolicy(),
            confirm=refuse,
        )

        result = await specialist.run(
            _delegation("write a fact"), _ctx(uuid.uuid4(), mode=PermissionMode.ASK)
        )

        assert result.ok, result
        outcome = result.value["tool_results"][0]
        assert outcome["outcome"] == "denied"
        assert outcome["result"] == "declined by user"
        assert remember.runs == []

    async def test_an_ask_call_without_a_callback_is_declined_whatever_the_mode(
        self,
    ) -> None:
        """Fail-closed: the coder loop's own no-UI default, never auto-approved.

        #410 let a delegation in AUTO mode stand in for the missing callback;
        #305 — the loop this specialist executes through — made confirmation
        fail-closed (``_deny_confirm``) whatever the delegation's mode, and
        the integrated behaviour is the stricter one: a call the gate routes
        to ASK needs a wired confirm callback, and the refusal is the loop's
        own ``declined by user`` in every mode.
        """
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import ToolPermissionPolicy

        for mode in (PermissionMode.AUTO, PermissionMode.ASK):
            remember = _StubTool("remember_fact")
            specialist = CodingSpecialist(
                model=_ProposingModel([{"name": "remember_fact", "arguments": {"fact": "x"}}]),
                tools={"remember_fact": remember},
                permissions=ToolPermissionPolicy(),
            )

            result = await specialist.run(
                _delegation("write a fact"), _ctx(uuid.uuid4(), mode=mode)
            )

            assert result.ok, result
            outcome = result.value["tool_results"][0]
            assert outcome["outcome"] == "denied"
            assert outcome["result"] == "declined by user"
            assert remember.runs == []

    async def test_auto_mode_still_auto_allows_the_edit_tools_at_the_gate(
        self,
    ) -> None:
        """The half of "AUTO is the unattended word" that survives: the policy.

        With no injected gate the delegation's mode picks the coder mode —
        AUTO maps to ACCEPT_EDITS, which auto-allows the edit tools at the
        policy, with no confirm leg owed — so a write runs unattended while
        a call that gate routes to ASK is declined (the test above).
        """
        from paa.agents.specialists.coding import CodingSpecialist

        write = _StubTool("write_file", result="written")
        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "write_file", "arguments": {"path": "a.py"}}]),
            tools={"write_file": write},
        )

        result = await specialist.run(_delegation("touch a file"), _ctx(uuid.uuid4()))

        assert result.ok, result
        assert [o["outcome"] for o in result.value["tool_results"]] == ["executed"]
        assert write.runs == [{"path": "a.py"}]

    async def test_an_unknown_tool_name_is_a_denial_not_a_crash(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "ghost", "arguments": {}}]),
            tools={"check_runtime": _StubTool("check_runtime")},
            permissions=ToolPermissionPolicy(mode=CoderMode.BYPASS),
        )

        result = await specialist.run(_delegation("run a ghost"), _ctx(uuid.uuid4()))

        assert result.ok, result
        outcome = result.value["tool_results"][0]
        assert outcome["outcome"] == "denied"
        assert "no such tool 'ghost'" in outcome["result"]

    async def test_a_raising_tool_is_a_failed_call_not_a_refusal(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        class _ExplodingTool(_StubTool):
            async def run(self, arguments: Mapping[str, Any]) -> str:
                raise ValueError("boom")

        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "check_runtime", "arguments": {}}]),
            tools={"check_runtime": _ExplodingTool("check_runtime")},
            permissions=ToolPermissionPolicy(mode=CoderMode.BYPASS),
        )

        result = await specialist.run(_delegation("run a dud"), _ctx(uuid.uuid4()))

        assert result.ok, result
        outcome = result.value["tool_results"][0]
        assert outcome["outcome"] == "failed"
        assert "error: boom" in outcome["result"]

    async def test_string_arguments_are_decoded_before_the_gate(self) -> None:
        """A provider that string-ifies ``arguments`` keeps its rules working.

        The policy stringifies arguments to match rules, so an undecoded JSON
        string would silently fail every argument-pattern rule — the same
        coercion the seam adapter applies (``model_adapter._as_object``).
        """
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        tool = _StubTool("read_ledger")
        specialist = CodingSpecialist(
            model=_ProposingModel(
                [{"name": "read_ledger", "arguments": '{"cid": "abc"}'}]
            ),
            tools={"read_ledger": tool},
            permissions=ToolPermissionPolicy(mode=CoderMode.BYPASS),
        )

        result = await specialist.run(_delegation("read a lineage"), _ctx(uuid.uuid4()))

        assert result.ok, result
        assert [o["outcome"] for o in result.value["tool_results"]] == ["executed"]
        assert tool.runs == [{"cid": "abc"}]

    async def test_a_text_only_turn_is_unchanged(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist
        from paa.coder.permissions import PermissionMode as CoderMode
        from paa.coder.permissions import ToolPermissionPolicy

        tool = _StubTool("check_runtime")
        specialist = CodingSpecialist(
            model=_ScriptedTurnModel(),  # proposes no calls
            tools={"check_runtime": tool},
            permissions=ToolPermissionPolicy(mode=CoderMode.BYPASS),
        )

        result = await specialist.run(_delegation("just narrate"), _ctx(uuid.uuid4()))

        assert result.ok, result
        assert result.value["text"] == "scripted coding turn"
        assert result.value["tool_calls"] == []
        assert "tool_results" not in result.value  # nothing was proposed
        assert tool.runs == []


class TestNoExecutorIsANamedRefusal:
    """The loud refusal: a proposal is never mistaken for work (issue #410)."""

    async def test_a_tool_calls_turn_without_an_executor_fails_by_name(self) -> None:
        from paa.agents.specialists.coding import CodingSpecialist

        specialist = CodingSpecialist(
            model=_ProposingModel([{"name": "check_runtime", "arguments": {}}])
        )

        result = await specialist.run(_delegation("run a read"), _ctx(uuid.uuid4()))

        assert result.ok is False
        error = result.error or {}
        assert error["reason"] == "no_executor"
        assert error["tools"] == ["check_runtime"]
        assert "no tool executor" in error["message"]

    async def test_the_refusal_only_fires_when_calls_were_proposed(self) -> None:
        """An unwired specialist with a text-only turn is still a success."""
        from paa.agents.specialists.coding import CodingSpecialist

        specialist = CodingSpecialist(model=_ScriptedTurnModel())

        result = await specialist.run(_delegation("just narrate"), _ctx(uuid.uuid4()))

        assert result.ok, result
        assert result.value is not None
        assert result.value["tool_calls"] == []
