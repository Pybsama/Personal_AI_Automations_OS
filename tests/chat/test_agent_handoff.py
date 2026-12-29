"""Tests for the bounded in-chat coder-agent handoff (issue #424)."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from paa.chat.agent_handoff import (
    AgentHandoffResult,
    build_chat_session_context,
    build_handoff_prompt,
    render_handoff_result,
    run_coder_handoff,
)
from paa.chat.work_tools import ChatWorkTools
from paa.coder.loop import ModelTurn, ToolCall
from paa.coder.permissions import PermissionMode, ToolPermissionPolicy
from paa.coder.workspace import Workspace
from paa.core.types import EventType


class _ScriptedModel:
    """Minimal ToolCallingModel recording every window it saw."""

    def __init__(self, turns: list[ModelTurn]) -> None:
        self._turns = list(turns)
        self.windows: list[list[dict[str, Any]]] = []
        self.tools_seen: list[list[str]] = []

    async def propose(
        self, window: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self.windows.append(list(window))
        self.tools_seen.append([str(t.get("name", "")) for t in tools])
        if self._turns:
            return self._turns.pop(0)
        return ModelTurn(text="done", tool_calls=[])


class TestContextFormatting:
    def test_empty_and_blank_turns_return_empty_context(self) -> None:
        assert build_chat_session_context([]) == ""
        assert build_chat_session_context([{"role": "user", "text": "   "}]) == ""

    def test_max_turns_and_max_chars_keep_newest_turns(self) -> None:
        turns = [
            {"role": "user", "text": f"turn-{i} " + ("x" * 20)}
            for i in range(6)
        ]
        ctx = build_chat_session_context(turns, max_turns=3, max_chars=70)
        assert "turn-5" in ctx
        assert "turn-0" not in ctx
        assert "turn-1" not in ctx
        assert len(ctx) <= 70

    def test_build_handoff_prompt_requires_non_empty_task(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            build_handoff_prompt("   ", [])

    def test_build_handoff_prompt_includes_context_when_present(self) -> None:
        prompt = build_handoff_prompt(
            "fix it",
            [{"role": "user", "text": "src/a.py fails"}],
        )
        assert "Chat session context:" in prompt
        assert "user: src/a.py fails" in prompt
        assert prompt.endswith("Task:\nfix it")

    def test_render_handoff_result_formats_header_and_body(self) -> None:
        lineage = uuid.uuid4()
        rendered = render_handoff_result(
            AgentHandoffResult(
                final_text="all green",
                steps=2,
                tool_calls=1,
                denied_calls=0,
                failed_calls=0,
                stopped_reason="end_turn",
                correlation_id=lineage,
            )
        )
        assert "end_turn" in rendered
        assert "steps 2" in rendered
        assert lineage.hex[:12] in rendered
        assert rendered.endswith("\nall green")


class TestRunCoderHandoff:
    async def test_runs_one_bounded_turn_with_chat_context(self, ledger, tmp_path) -> None:
        workspace = Workspace(root=tmp_path)
        door = ChatWorkTools(
            ledger,
            workspace,
            policy=ToolPermissionPolicy(mode=PermissionMode.ASK),
        )
        model = _ScriptedModel([ModelTurn(text="inspected context", tool_calls=[])])
        lineage = uuid.uuid4()

        result = await run_coder_handoff(
            "summarize the issue",
            door,
            session_id=uuid.uuid4(),
            session_turns=[{"role": "user", "text": "tests fail on foo.py"}],
            model=model,
            correlation_id=lineage,
        )

        assert result.final_text == "inspected context"
        assert result.steps == 1
        assert result.tool_calls == 0
        assert result.correlation_id == lineage
        first_prompt = str(model.windows[0][0]["content"])
        assert "tests fail on foo.py" in first_prompt
        assert "summarize the issue" in first_prompt

    async def test_plan_mode_denies_mutating_write_and_journals_lineage(
        self, ledger, tmp_path
    ) -> None:
        workspace = Workspace(root=tmp_path)
        door = ChatWorkTools(
            ledger,
            workspace,
            policy=ToolPermissionPolicy(mode=PermissionMode.PLAN),
        )
        model = _ScriptedModel(
            [
                ModelTurn(
                    text="",
                    tool_calls=[
                        ToolCall(
                            call_id="call-1",
                            name="write_file",
                            arguments={"path": "out.txt", "content": "nope"},
                        )
                    ],
                ),
                ModelTurn(text="could not write in plan mode", tool_calls=[]),
            ]
        )
        lineage = uuid.uuid4()

        result = await run_coder_handoff(
            "write out.txt",
            door,
            session_id=uuid.uuid4(),
            model=model,
            correlation_id=lineage,
        )

        assert not (tmp_path / "out.txt").exists()
        assert result.denied_calls == 1
        events = await ledger.read_correlation(lineage)
        kinds = {event.event_type for event in events}
        assert EventType.TOOL_CALL_PROPOSED in kinds
        assert EventType.TOOL_CALL_DENIED in kinds

    async def test_ask_mode_uses_bound_confirm_callback(self, ledger, tmp_path) -> None:
        workspace = Workspace(root=tmp_path)
        prompts: list[str] = []

        async def approve(tool: str, args: dict[str, Any], reason: str) -> bool:
            prompts.append(tool)
            return True

        door = ChatWorkTools(
            ledger,
            workspace,
            policy=ToolPermissionPolicy(mode=PermissionMode.ASK),
        )
        door.bind_confirm(approve)
        model = _ScriptedModel(
            [
                ModelTurn(
                    text="",
                    tool_calls=[
                        ToolCall(
                            call_id="call-2",
                            name="write_file",
                            arguments={"path": "ok.txt", "content": "hello"},
                        )
                    ],
                ),
                ModelTurn(text="wrote ok.txt", tool_calls=[]),
            ]
        )
        lineage = uuid.uuid4()

        result = await run_coder_handoff(
            "create ok.txt",
            door,
            session_id=uuid.uuid4(),
            model=model,
            correlation_id=lineage,
        )

        assert prompts == ["write_file"]
        assert (tmp_path / "ok.txt").read_text() == "hello"
        assert result.tool_calls == 1
        assert result.denied_calls == 0
        events = await ledger.read_correlation(lineage)
        kinds = {event.event_type for event in events}
        assert EventType.TOOL_CALL_COMPLETED in kinds

    async def test_max_steps_bounds_looping_model(self, ledger, tmp_path) -> None:
        workspace = Workspace(root=tmp_path)
        door = ChatWorkTools(
            ledger,
            workspace,
            policy=ToolPermissionPolicy(mode=PermissionMode.PLAN),
        )
        repeating = [
            ModelTurn(
                text="",
                tool_calls=[
                    ToolCall(
                        call_id=f"c-{i}",
                        name="write_file",
                        arguments={"path": "x.txt", "content": "x"},
                    )
                ],
            )
            for i in range(10)
        ]
        result = await run_coder_handoff(
            "loop forever",
            door,
            session_id=uuid.uuid4(),
            model=_ScriptedModel(repeating),
            max_steps=3,
        )

        assert result.steps == 3
        assert result.stopped_reason == "max_steps_reached"


class TestOversizedPrefixPreservation:
    def test_oversized_newest_turn_preserves_role_prefix(self) -> None:
        turns = [{"role": "assistant", "text": "a" * 30 + "TAIL"}]
        ctx = build_chat_session_context(turns, max_chars=20)
        assert ctx.startswith("assistant: ")
        assert ctx.endswith("TAIL")
        assert len(ctx) == 20


class _RecordingJournal:
    def __init__(self) -> None:
        self.entries: list[tuple[str, dict[str, Any]]] = []

    def log(self, event: str, **fields: Any) -> None:
        self.entries.append((event, fields))


class _FakeWiring:
    def __init__(
        self,
        *,
        work_tools: ChatWorkTools | None,
        coder_model: _ScriptedModel | None,
        last_k_turns: int = 8,
    ) -> None:
        from types import SimpleNamespace

        self.service = SimpleNamespace(work_tools=work_tools)
        self.coder_model = coder_model
        self.settings = SimpleNamespace(last_k_turns=last_k_turns)


class _StubChatHost:
    def __init__(
        self,
        *,
        work_tools: ChatWorkTools | None,
        coder_model: _ScriptedModel | None,
        session_id: uuid.UUID | None,
        turns: list[dict[str, str]] | None = None,
    ) -> None:
        self._wiring = _FakeWiring(work_tools=work_tools, coder_model=coder_model)
        self._session_id = session_id
        self._turns = turns or []
        self.lines: list[str] = []
        self.journal = _RecordingJournal()

    def system_line(self, text: str) -> None:
        self.lines.append(text)

    async def _recent_turns(self, limit: int) -> list[dict[str, str]]:
        return self._turns[-limit:]


class TestAgentCommand:
    async def test_usage_without_prompt(self, ledger, tmp_path) -> None:
        pytest.importorskip("textual")
        from paa.tui.chat.app import ChatApp

        host: Any = _StubChatHost(work_tools=None, coder_model=None, session_id=uuid.uuid4())
        await ChatApp.agent_command(host, "   ")
        assert len(host.lines) == 1
        assert "usage: /agent <task>" in host.lines[0]
        assert "no workspace bound" in host.lines[0]

    async def test_refuses_without_workspace(self) -> None:
        pytest.importorskip("textual")
        from paa.tui.chat.app import ChatApp

        host: Any = _StubChatHost(
            work_tools=None,
            coder_model=_ScriptedModel([]),
            session_id=uuid.uuid4(),
        )
        await ChatApp.agent_command(host, "fix bug")
        assert len(host.lines) == 1
        assert "requires a workspace" in host.lines[0]

    async def test_refuses_without_coder_model(self, ledger, tmp_path) -> None:
        pytest.importorskip("textual")
        from paa.tui.chat.app import ChatApp

        door = ChatWorkTools(
            ledger,
            Workspace(root=tmp_path),
            policy=ToolPermissionPolicy(mode=PermissionMode.ASK),
        )
        host: Any = _StubChatHost(work_tools=door, coder_model=None, session_id=uuid.uuid4())
        await ChatApp.agent_command(host, "fix bug")
        assert len(host.lines) == 1
        assert "no tool-calling model" in host.lines[0]

    async def test_refuses_without_session_id(self, ledger, tmp_path) -> None:
        pytest.importorskip("textual")
        from paa.tui.chat.app import ChatApp
        from paa.tui.chat.errors import SESSION_STARTING_NOTE

        door = ChatWorkTools(
            ledger,
            Workspace(root=tmp_path),
            policy=ToolPermissionPolicy(mode=PermissionMode.ASK),
        )
        host: Any = _StubChatHost(
            work_tools=door,
            coder_model=_ScriptedModel([]),
            session_id=None,
        )
        await ChatApp.agent_command(host, "fix bug")
        assert host.lines == [SESSION_STARTING_NOTE]

    async def test_happy_path_renders_result_and_logs_journal(
        self, ledger, tmp_path
    ) -> None:
        pytest.importorskip("textual")
        from paa.tui.chat.app import ChatApp

        door = ChatWorkTools(
            ledger,
            Workspace(root=tmp_path),
            policy=ToolPermissionPolicy(mode=PermissionMode.ASK),
        )
        model = _ScriptedModel([ModelTurn(text="fixed foo.py", tool_calls=[])])
        host: Any = _StubChatHost(
            work_tools=door,
            coder_model=model,
            session_id=uuid.uuid4(),
            turns=[{"role": "user", "text": "foo.py is broken"}],
        )
        await ChatApp.agent_command(host, "fix foo.py")

        assert len(host.lines) == 1
        assert "fixed foo.py" in host.lines[0]
        assert len(host.journal.entries) == 1
        event_name, fields = host.journal.entries[0]
        assert event_name == "ui.agent_handoff"
        assert fields["steps"] == 1
        assert fields["tool_calls"] == 0
        assert fields["denied_calls"] == 0
        assert "foo.py is broken" in str(model.windows[0][0]["content"])


class TestWiringCoderModelPreservation:
    def test_with_model_and_with_naming_preserve_coder_model(self, ledger, db) -> None:
        from paa.config import ChatSettings
        from paa.memory.creator import MemoryCreator
        from paa.tui.chat.wiring import ChatWiring

        model = _ScriptedModel([])
        wiring = ChatWiring.from_parts(
            ledger=ledger,
            db=db,
            creator=MemoryCreator(db),
            settings=ChatSettings(model="echo"),
            coder_model=model,
        )
        assert wiring.coder_model is model
        assert wiring.with_model("echo").coder_model is model
        assert wiring.with_naming("auto").coder_model is model
