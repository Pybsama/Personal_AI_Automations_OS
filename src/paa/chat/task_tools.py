"""Chat task-tools door (#306): narrow, bearer-authenticated API tools for chat.

This door lets a chat turn interact with the PAA API server over HTTP without
widening ``CHAT_CAPABILITIES`` or exposing human-only gate approval
(``POST /tasks/{id}/gate`` is deliberately absent).

Exposed tools (exact set, disjoint from work tools and extensions):
- ``api_submit_task``: submits a task with ``run=False`` and
  ``pending_approval=True`` hardcoded so chat can never auto-execute or
  self-approve work.
- ``api_task_status``: reads ``GET /tasks/{correlation_id}``.
- ``api_swap_thread_harness``: posts ``POST /threads/{thread_id}/swap``.
- ``api_message_agent``: posts ``POST /tasks/{correlation_id}/message`` targeting
  ``"planner"`` or ``"executor"``.

Every call is journalled through :class:`~paa.coder.journal.LedgerToolJournal`
(``TOOL_CALL_PROPOSED`` -> ``TOOL_CALL_COMPLETED`` / ``TOOL_CALL_FAILED``),
secrets are scrubbed via :func:`~paa.models.base.redact`, and ``CancelledError``
writes a shielded failure row before propagating.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Final

import httpx

from paa.chat.extensions import _MAX_RESULT_CHARS
from paa.coder.journal import (
    LedgerToolJournal,
    args_preview_redacted,
    args_sha256_of,
)
from paa.coder.loop import ToolCtx
from paa.models.base import redact
from paa.sandbox.base import IsolationLevel

if TYPE_CHECKING:
    from paa.ledger.events import BlobStoreLike
    from paa.ledger.store import LedgerStore

__all__ = ["CHAT_TASK_TOOL_NAMES", "ChatTaskTools"]

CHAT_TASK_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {
        "api_submit_task",
        "api_task_status",
        "api_swap_thread_harness",
        "api_message_agent",
    }
)

_TOOL_DESCRIPTIONS: Final[dict[str, str]] = {
    "api_submit_task": (
        "Submit a task to the PAA API parked for human approval "
        "(args: goal, optional modality, workspace_path, target_agent)."
    ),
    "api_task_status": "Read status of a PAA task by correlation_id.",
    "api_swap_thread_harness": (
        "Swap the harness of an existing PAA thread (args: thread_id, to_harness, optional reason)."
    ),
    "api_message_agent": (
        "Send a steering message to a task's planner or executor "
        "(args: correlation_id, target='planner'|'executor', content)."
    ),
}


class ChatTaskTools:
    """Narrow HTTP door from chat turns to the local PAA API (#306)."""

    def __init__(
        self,
        ledger: LedgerStore,
        *,
        base_url: str,
        api_token: str,
        timeout_s: float = 15.0,
        blob_store: BlobStoreLike | None = None,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> None:
        self._ledger = ledger
        self._base_url = base_url.rstrip("/")
        self._api_token = api_token
        self._timeout_s = timeout_s
        self._blob_store = blob_store
        self._client_factory = client_factory

    @property
    def tool_names(self) -> frozenset[str]:
        return CHAT_TASK_TOOL_NAMES

    def capability_lines(self) -> list[str]:
        return [
            f"{name} — {_TOOL_DESCRIPTIONS[name][:120]}"
            for name in sorted(CHAT_TASK_TOOL_NAMES)
        ]

    def _build_client(self) -> httpx.AsyncClient:
        if self._client_factory is not None:
            return self._client_factory()
        return httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._timeout_s,
            headers={"Authorization": f"Bearer {self._api_token}"},
        )

    async def dispatch(
        self,
        name: str,
        arguments: Mapping[str, Any],
        *,
        session_id: uuid.UUID,
    ) -> str:
        if name not in CHAT_TASK_TOOL_NAMES:
            return f"error: unknown chat task tool {name!r}"

        args_dict = dict(arguments)
        ctx = ToolCtx(
            session_id=str(session_id),
            call_id=uuid.uuid4().hex,
            tool=name,
            args_sha256=args_sha256_of(args_dict),
            args_preview_redacted=args_preview_redacted(name, args_dict),
            isolation_level=IsolationLevel.NONE,
        )
        journal = LedgerToolJournal(
            self._ledger, session_id, blob_store=self._blob_store
        )
        await journal.before(ctx)
        try:
            output = await self._execute(name, args_dict)
        except asyncio.CancelledError:
            await asyncio.shield(journal.after(ctx, ok=False, result_sha=None))
            raise
        except Exception as exc:
            safe_err = redact(f"{type(exc).__name__}: {exc}")[:500]
            await journal.after(ctx, ok=False, result_sha=None)
            return f"error: {safe_err}"

        safe_out = redact(output)[:_MAX_RESULT_CHARS]
        await journal.after(
            ctx,
            ok=True,
            result_sha=hashlib.sha256(safe_out.encode("utf-8")).hexdigest(),
        )
        return safe_out

    async def _execute(self, name: str, args: dict[str, Any]) -> str:
        headers = {"Authorization": f"Bearer {self._api_token}"}
        async with self._build_client() as client:
            if name == "api_submit_task":
                goal = str(args.get("goal", "")).strip()
                if not goal:
                    raise ValueError("goal is required")
                body: dict[str, Any] = {
                    "goal": goal,
                    "run": False,
                    "pending_approval": True,
                }
                for key in ("modality", "workspace_path", "target_agent"):
                    val = args.get(key)
                    if isinstance(val, str) and val.strip():
                        body[key] = val.strip()
                resp = await client.post("/tasks", json=body, headers=headers)
            elif name == "api_task_status":
                cid = str(args.get("correlation_id", "")).strip()
                if not cid:
                    raise ValueError("correlation_id is required")
                uuid.UUID(cid)
                resp = await client.get(f"/tasks/{cid}", headers=headers)
            elif name == "api_swap_thread_harness":
                tid = str(args.get("thread_id", "")).strip()
                to_harness = str(args.get("to_harness", "")).strip()
                if not tid or not to_harness:
                    raise ValueError("thread_id and to_harness are required")
                uuid.UUID(tid)
                body = {"to_harness": to_harness}
                reason = args.get("reason")
                if isinstance(reason, str) and reason.strip():
                    body["reason"] = reason.strip()
                resp = await client.post(
                    f"/threads/{tid}/swap", json=body, headers=headers
                )
            elif name == "api_message_agent":
                cid = str(args.get("correlation_id", "")).strip()
                target = str(args.get("target", "")).strip()
                content = str(args.get("content", "")).strip()
                if not cid or target not in {"planner", "executor"} or not content:
                    raise ValueError(
                        "correlation_id, target ('planner'|'executor'), and content are required"
                    )
                uuid.UUID(cid)
                resp = await client.post(
                    f"/tasks/{cid}/message",
                    json={"target": target, "content": content},
                    headers=headers,
                )
            else:  # pragma: no cover - guarded by CHAT_TASK_TOOL_NAMES
                raise ValueError(f"unsupported tool {name!r}")

        if resp.status_code >= 400:
            raise RuntimeError(f"API returned {resp.status_code}: {redact(resp.text[:300])}")
        try:
            return json.dumps(resp.json(), sort_keys=True)
        except Exception:
            return resp.text
