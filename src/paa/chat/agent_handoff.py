"""Bounded in-chat handoff to one coder-agent turn (issue #424).

``ChatApp``'s only in-session switch used to be ``/model``; reaching the
coder agent meant exiting chat and running ``paa agent``. This module
extends the :class:`~paa.chat.work_tools.ChatWorkTools` pattern with a
bounded handoff: one :class:`~paa.coder.loop.AgentLoop` turn executed
over the recent chat session context, jailed to the same workspace,
governed by the same :class:`~paa.coder.permissions.ToolPermissionPolicy`
(deny-wins, PLAN refuses mutating), prompted through the same
``ConfirmCallback`` on ASK, and journalled through
:class:`~paa.coder.journal.LedgerToolJournal` onto a single correlation
lineage.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from paa.coder.journal import LedgerToolJournal
from paa.coder.loop import AgentLoop, ToolCallingModel
from paa.coder.session import Session

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from paa.chat.work_tools import ChatWorkTools

__all__ = [
    "DEFAULT_MAX_CONTEXT_CHARS",
    "DEFAULT_MAX_CONTEXT_TURNS",
    "DEFAULT_MAX_STEPS",
    "AgentHandoffResult",
    "build_chat_session_context",
    "build_handoff_prompt",
    "render_handoff_result",
    "run_coder_handoff",
]

#: Hard step ceiling for one in-chat handoff turn.
DEFAULT_MAX_STEPS: Final[int] = 8

#: Most recent chat turns folded into the handoff context.
DEFAULT_MAX_CONTEXT_TURNS: Final[int] = 20

#: Character ceiling for the formatted chat context prefix.
DEFAULT_MAX_CONTEXT_CHARS: Final[int] = 4000


@dataclass(frozen=True, slots=True)
class AgentHandoffResult:
    """Outcome of one bounded in-chat coder handoff turn."""

    final_text: str
    steps: int
    tool_calls: int
    denied_calls: int
    failed_calls: int
    stopped_reason: str
    correlation_id: uuid.UUID


def build_chat_session_context(
    turns: Sequence[Mapping[str, str]],
    *,
    max_turns: int = DEFAULT_MAX_CONTEXT_TURNS,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Format the newest chat session turns into a bounded text block.

    Preserves the newest turns when ``max_chars`` is hit so the coder
    turn sees the immediate conversation rather than stale openings.
    """
    if max_turns <= 0 or max_chars <= 0:
        return ""
    lines: list[str] = []
    for turn in turns[-max_turns:]:
        text = turn.get("text", "").strip()
        if not text:
            continue
        role = turn.get("role", "user").strip() or "user"
        lines.append(f"{role}: {text}")
    if not lines:
        return ""

    kept: list[str] = []
    total = 0
    for line in reversed(lines):
        added = len(line) + (1 if kept else 0)
        if kept and total + added > max_chars:
            break
        if len(line) > max_chars:
            sep = ": "
            prefix, has_sep, body = line.partition(sep)
            header = f"{prefix}{sep}" if has_sep else ""
            if header and max_chars > len(header):
                kept.append(header + body[-(max_chars - len(header)) :])
            else:
                kept.append(line[-max_chars:])
            total = max_chars
            break
        kept.append(line)
        total += added
    kept.reverse()
    return "\n".join(kept)


def build_handoff_prompt(
    task: str,
    turns: Sequence[Mapping[str, str]],
    *,
    max_turns: int = DEFAULT_MAX_CONTEXT_TURNS,
    max_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> str:
    """Combine bounded chat session context with the operator's task."""
    cleaned = task.strip()
    if not cleaned:
        raise ValueError("agent handoff prompt must be non-empty")
    context = build_chat_session_context(
        turns, max_turns=max_turns, max_chars=max_chars
    )
    if not context:
        return cleaned
    return f"Chat session context:\n{context}\n\nTask:\n{cleaned}"


async def run_coder_handoff(
    prompt: str,
    work_tools: ChatWorkTools,
    *,
    session_id: uuid.UUID,
    session_turns: Sequence[Mapping[str, str]] = (),
    model: ToolCallingModel,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_tokens: int | None = None,
    transcript_dir: Path | None = None,
    correlation_id: uuid.UUID | None = None,
) -> AgentHandoffResult:
    """Run one bounded coder turn over chat session context.

    Every tool call runs through the same coder gate order as
    :meth:`ChatWorkTools.dispatch`: the workspace jail, ``ToolPermissionPolicy``
    (deny-wins, PLAN refuses mutating), the bound ``ConfirmCallback`` on ASK,
    and ``LedgerToolJournal`` on ``correlation_id`` (minted fresh if omitted).
    """
    handoff_prompt = build_handoff_prompt(prompt, session_turns)
    lineage = correlation_id if correlation_id is not None else uuid.uuid4()
    coder_session = Session(
        session_id=f"chat-{session_id.hex[:12]}-{lineage.hex[:8]}",
        transcript_dir=transcript_dir,
    )
    journal = LedgerToolJournal(
        work_tools.ledger,
        lineage,
        blob_store=work_tools.blob_store,
    )
    loop = AgentLoop(
        model,
        work_tools.tools,
        session=coder_session,
        permissions=work_tools.policy,
        confirm=work_tools.confirm,
        max_steps=max_steps,
        max_tokens=max_tokens,
        journal=journal,
        workspace=work_tools.workspace_root,
    )
    result = await loop.run(handoff_prompt)
    return AgentHandoffResult(
        final_text=result.final_text,
        steps=result.steps,
        tool_calls=result.tool_calls,
        denied_calls=result.denied_calls,
        failed_calls=result.failed_calls,
        stopped_reason=result.stopped_reason,
        correlation_id=lineage,
    )


def render_handoff_result(result: AgentHandoffResult) -> str:
    """Render a compact, chat-safe summary of one coder handoff turn."""
    header = (
        f"agent ({result.stopped_reason} · steps {result.steps} · "
        f"calls {result.tool_calls} · denied {result.denied_calls} · "
        f"lineage {result.correlation_id.hex[:12]})"
    )
    body = result.final_text.strip()
    if not body:
        return header
    return f"{header}\n{body}"
