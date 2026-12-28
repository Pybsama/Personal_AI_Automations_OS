"""Tests for CodingSpecialist executing through CoderLoopFacade + CoderToolLoopPipeline (#305)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from paa.agents.base import AgentContext, AgentMessage, MessageType
from paa.agents.specialists.coding import CodingSpecialist
from paa.coder.permissions import PermissionMode as CoderPermissionMode
from paa.core.types import ComplexityModality, EventType, PermissionMode
from paa.ledger.store import LedgerStore


class _SequenceModel:
    """Returns a scripted sequence of structured turns."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def complete_structured(
        self, prompt: str, schema: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "schema": schema, **kwargs})
        if self._turns:
            return self._turns.pop(0)
        return {"text": "done", "tool_calls": []}


class _FakeReadTool:
    name = "read_file"
    description = "Read a file"
    def __init__(self) -> None:
        self.invocations: list[dict[str, Any]] = []

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

    async def run(self, arguments: dict[str, Any]) -> str:
        self.invocations.append(dict(arguments))
        return f"contents of {arguments.get('path')}" 


class _FakeWriteTool:
    name = "write_file"
    description = "Write a file"
    def __init__(self) -> None:
        self.invocations: list[dict[str, Any]] = []

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        }

    async def run(self, arguments: dict[str, Any]) -> str:
        self.invocations.append(dict(arguments))
        return "written" 


def _ctx(mode: PermissionMode = PermissionMode.ASK) -> AgentContext:
    return AgentContext(
        correlation_id=uuid.uuid4(),
        task_id=uuid.uuid4(),
        modality=ComplexityModality.STANDARD,
        permission_mode=mode,
    )


@pytest.mark.asyncio
async def test_coding_specialist_executes_read_tool_and_journals(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    read_tool = _FakeReadTool()
    model = _SequenceModel(
        [
            {
                "text": "reading file",
                "tool_calls": [{"name": "read_file", "arguments": {"path": "a.py"}}],
            },
            {"text": "all inspected", "tool_calls": []},
        ]
    )
    specialist = CodingSpecialist(
        model=model,
        ledger=ledger,
        tools={"read_file": read_tool},
        workspace=tmp_path,
    )
    ctx = _ctx(PermissionMode.READ_ONLY)
    res = await specialist.handle(
        AgentMessage(
            task_id=ctx.task_id,
            correlation_id=ctx.correlation_id,
            sender="orchestrator",
            recipient="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "inspect a.py"},
        ),
        ctx,
    )
    assert res.ok
    assert res.value["text"] == "all inspected"
    assert res.value["status"] == "completed"
    assert res.value["stopped_reason"] == "model_finished"
    assert res.value["steps"] == 2
    assert res.value["executed_calls"] == 1
    assert res.value["denied_calls"] == 0
    assert len(read_tool.invocations) == 1
    assert read_tool.invocations[0] == {"path": "a.py"}

    events = await ledger.read_correlation(ctx.correlation_id)
    types = [e.event_type for e in events]
    assert EventType.TOOL_CALL_PROPOSED in types
    assert EventType.TOOL_CALL_COMPLETED in types


@pytest.mark.asyncio
async def test_coding_specialist_denies_mutating_tool_fail_closed_in_ask_mode(
    ledger: LedgerStore, tmp_path: Path
) -> None:
    write_tool = _FakeWriteTool()
    model = _SequenceModel(
        [
            {
                "text": "writing",
                "tool_calls": [
                    {"name": "write_file", "arguments": {"path": "x.py", "content": "1"}}
                ],
            },
            {"text": "stopped after denial", "tool_calls": []},
        ]
    )
    specialist = CodingSpecialist(
        model=model,
        ledger=ledger,
        tools={"write_file": write_tool},
        workspace=tmp_path,
        permission_mode=CoderPermissionMode.ASK,
    )
    ctx = _ctx(PermissionMode.ASK)
    res = await specialist.handle(
        AgentMessage(
            task_id=ctx.task_id,
            correlation_id=ctx.correlation_id,
            sender="orchestrator",
            recipient="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "edit x.py"},
        ),
        ctx,
    )
    assert res.ok
    assert res.value["executed_calls"] == 0
    assert res.value["denied_calls"] == 1
    assert write_tool.invocations == []


@pytest.mark.asyncio
async def test_runtime_wiring_resolves_a_declared_workspace_and_binds_a_blob_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The production wiring the constructor seams cannot see (#305 review).

    The tests above drive the constructor-injected seams (``tools=``,
    ``workspace=``, ``ledger=``); the runtime path ``Runtime.build`` wires
    is what actually runs in production, and none of those seams touch it.
    One ``Runtime.build → bind_runtime → _tools_factory`` pass with a
    declared task workspace pins the three wiring facts together:

    * the workspace arrives through the standard seam —
      ``ctx.metadata[WORKSPACE_METADATA_KEY]``, the one the orchestrator
      sets from the task's projected workspace and ``AgentContext.child()``
      copies — not through a payload key no producer writes, so the offered
      tool surface carries the workspace-bound coder tools (``read_file``,
      ``write_file``, ``bash``, ``git_status``) instead of the nine runtime
      tools only;
    * the workspace branch of the runtime tools factory imports the module
      that exists (``paa.coder.agent.build_work_tools``, not
      ``paa.coder.work_tools``) and calls its real signature, so the
      delegation completes instead of aborting on ``ModuleNotFoundError``;
    * the journals hold a real cold-lake blob store
      (``get_blob_store(settings.storage)``, exactly what the CLI path and
      ``CoderAgent.build`` wire), so an oversized model turn is journalled
      as a blob rather than aborting the delegation.
    """
    from paa.agents.reasoning import WORKSPACE_METADATA_KEY
    from paa.config import Settings, reset_settings_cache
    from paa.runtime import Runtime
    from paa.storage.coldlake.cas import ContentAddressedStore

    home = tmp_path / "paa_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PAA_HOME", str(home))
    reset_settings_cache()
    settings = Settings(home=home)
    settings.sandbox.backend = "subprocess"
    settings.specialists.coding.enabled = True

    workspace = tmp_path / "declared_ws"
    workspace.mkdir()
    (workspace / "note.txt").write_text("declared workspace content\n", encoding="utf-8")

    model = _SequenceModel(
        [
            {
                "text": "reading the declared workspace",
                "tool_calls": [{"name": "read_file", "arguments": {"path": "note.txt"}}],
            },
            {"text": "inspected the declared workspace", "tool_calls": []},
        ]
    )
    rt = await Runtime.build(
        settings,
        model_adapter=model,
        run_recovery=False,
        enable_optional_backends=False,
    )
    try:
        coding = rt.agents.get("coding")
        assert isinstance(coding, CodingSpecialist)
        # The blob-store bind is real, not the dead ``getattr`` that always
        # yielded None on a Runtime with no such field.
        assert isinstance(coding._blob_store, ContentAddressedStore)

        ctx = AgentContext(
            correlation_id=uuid.uuid4(),
            task_id=uuid.uuid4(),
            modality=ComplexityModality.STANDARD,
            # AUTO maps to the WORKSPACE_WRITE dispatch profile, the posture
            # the coding manifest's "refactor" capability dispatches under.
            permission_mode=PermissionMode.AUTO,
            metadata={WORKSPACE_METADATA_KEY: str(workspace)},
        )
        result = await rt.orchestrator.mediate_delegation(
            sender="worker",
            target="coding",
            intent=MessageType.DELEGATION,
            payload={"goal": "inspect the declared workspace"},
            ctx=ctx,
        )
        # The whole delegation completed: a broken tools factory turns this
        # into a structured failure (``Agent.run`` converts the raise).
        assert result.ok, result.error

        # The offered surface carried the workspace tools, which is only
        # possible if the metadata seam resolved the declared workspace and
        # the factory's workspace branch ran: with no workspace the schema
        # enumerates the nine runtime tools alone.
        schema = model.calls[0]["schema"]
        enum = schema["properties"]["tool_calls"]["items"]["properties"]["name"]["enum"]
        assert {"read_file", "write_file", "bash", "git_status"} <= set(enum)

        # The read really executed against the declared workspace: the
        # journals wrote the tool-call rows the shared seam owes the ledger.
        events = await rt.ledger.read_correlation(ctx.correlation_id)
        proposed = [e for e in events if e.event_type is EventType.TOOL_CALL_PROPOSED]
        completed = [e for e in events if e.event_type is EventType.TOOL_CALL_COMPLETED]
        assert [e.payload["tool"] for e in proposed] == ["read_file"]
        assert len(completed) == 1
    finally:
        await rt.close()
        reset_settings_cache()
