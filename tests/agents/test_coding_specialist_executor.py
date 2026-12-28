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
