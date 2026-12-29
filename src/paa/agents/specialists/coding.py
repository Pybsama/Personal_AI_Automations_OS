"""The ``coding`` specialist executor. PLAN:integration-fix:P011, ADR-0041, #305.

Pilot-first: exactly one specialist ships (``coding``). The specialist is a
leaf: it is only ever reached through ``ChiefOrchestrator.mediate_delegation``
(the sole agent→agent path), and it never delegates back out
(``can_delegate = False``).

Since #305, when a model is wired the specialist executes its delegated goal
through the shared coder loop (:class:`~paa.coder.pipeline.CoderLoopFacade` +
:class:`~paa.coder.pipeline.CoderToolLoopPipeline`) rather than returning an
unexecuted single-turn proposal. Permission policy, confirmation (fail-closed
by default), hooks, and ledger journaling (``CallJournal`` +
``LedgerToolJournal``) all ride the single shared facade seam.

**Proposals meet an executor (issue #410, carried through the loop).** A
turn that carries ``tool_calls`` is never handed back as a proposal: the
loop executes each call — permission (deny wins, PLAN refuses every mutating
tool) → the confirm leg on ASK → ``tool.run`` — or refuses it by name, and
the per-call outcomes fold into the ``AgentResult`` as ``tool_results``
(``executed`` / ``denied`` / ``failed``, each with the call's result or
refusal), so the delegating caller sees what the specialist could and could
not do. A host may inject its own gate object (``permissions``, which the
facade clamps to the mutating floor); otherwise the gate is built per
delegation from the delegation's permission mode. A specialist that can
produce no tool catalogue refuses a proposing turn by name (``no_executor``)
rather than returning proposals nobody runs — the failure is loud precisely
because the pre-#410 contract let a proposal look like work. Routing, guards
and the rollback emit are unchanged; the ADR's own cost list is one enum
member, one registration, one package, one emit site, and the 50-task routing
test.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import structlog

from paa.agents.base import Agent, AgentContext, AgentMessage, AgentResult
from paa.agents.reasoning import WORKSPACE_METADATA_KEY, ModelLike
from paa.coder.agent import MUTATING_RUNTIME_TOOLS
from paa.coder.hooks import HookRegistry
from paa.coder.journal import LedgerToolJournal
from paa.coder.loop import ConfirmCallback, ModelTurn, Tool, ToolCall
from paa.coder.model_adapter import _as_object, turn_schema
from paa.coder.permissions import DEFAULT_MUTATING_TOOLS, ToolPermissionPolicy
from paa.coder.permissions import PermissionMode as CoderPermissionMode
from paa.coder.pipeline import CoderLoopFacade, CoderToolLoopPipeline
from paa.coder.runtime_tools import READ_ONLY_TOOLS
from paa.coder.session import Session
from paa.coder.workspace import Workspace
from paa.core.errors import PaaError
from paa.core.types import AgentRole, PermissionMode
from paa.pipelines.base import PipelineTask
from paa.pipelines.journal import CallJournal

__all__ = ["CODING_TOOL_NAMES", "CodingSpecialist"]

log = structlog.get_logger(__name__)

#: The pilot's offered tool surface. Kept as a literal tuple so the enum is
#: fixed at import time and the policy-coverage test reads exactly what the
#: model can emit.
CODING_TOOL_NAMES: tuple[str, ...] = (
    "check_runtime",
    "list_tasks",
    "task_status",
    "read_ledger",
    "verify_ledger",
    "recall_facts",
    "submit_task",
    "run_task",
    "remember_fact",
    "read_file",
    "glob",
    "grep",
    "write_file",
    "edit_file",
    "apply_patch",
    "bash",
    "git_status",
    "git_diff",
    "git_stage",
    "git_commit",
)

_PERMISSION_MODE_MAP: dict[PermissionMode, CoderPermissionMode] = {
    PermissionMode.READ_ONLY: CoderPermissionMode.PLAN,
    PermissionMode.SUPERVISED: CoderPermissionMode.PLAN,
    PermissionMode.LOCKDOWN: CoderPermissionMode.PLAN,
    PermissionMode.ASK: CoderPermissionMode.ASK,
    PermissionMode.HIGH_RISK: CoderPermissionMode.ASK,
    PermissionMode.AUTO: CoderPermissionMode.ACCEPT_EDITS,
    PermissionMode.SAFE: CoderPermissionMode.ACCEPT_EDITS,
}


def _ws_path_from(raw: Any) -> Path | None:
    """Normalise one workspace source value into a ``Path``, or ``None``.

    The metadata seam carries the projected workspace as a string
    (``orchestrator.py`` sets ``state.workspace_path``); the payload
    override and the constructor seam may carry either form. Anything
    else — ``None``, an empty or blank string, a non-path value — is no
    workspace rather than a raise: the specialist then runs on the bare
    runtime catalogue, exactly as a task that declared nothing.
    """
    if isinstance(raw, Path):
        return raw
    if isinstance(raw, str) and raw.strip():
        return Path(raw.strip())
    return None


class _ModelLikeToolAdapter:
    """Bridge ``ModelLike.complete_structured`` to ``ToolCallingModel.propose``."""

    def __init__(
        self,
        *,
        model: ModelLike,
        ctx: AgentContext,
        goal: str,
        tool_names: tuple[str, ...],
    ) -> None:
        self._model = model
        self._ctx = ctx
        self._goal = goal
        self._tool_names = tool_names
        self._step = 0
        self.proposed_calls: list[dict[str, Any]] = []
        self.saw_real_text: bool = False

    async def propose(
        self, window: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> ModelTurn:
        self._step += 1
        if self._step == 1:
            prompt = f"coding delegation: {self._goal}"
        else:
            tail = json.dumps(window[-6:], default=str)
            prompt = f"coding delegation: {self._goal}\n\nRecent tool results:\n{tail}"
        schema_names = list(self._tool_names) if self._tool_names else list(CODING_TOOL_NAMES)
        raw = await self._model.complete_structured(
            prompt,
            turn_schema(schema_names),
            modality=self._ctx.modality,
            permission_mode=self._ctx.permission_mode,
            correlation_id=self._ctx.correlation_id,
            reason="coding delegation",
        )
        model_text = raw.get("text")
        text = ""
        if isinstance(model_text, str):
            text = model_text
            self.saw_real_text = True

        parsed_calls: list[ToolCall] = []
        raw_calls = raw.get("tool_calls", [])
        if isinstance(raw_calls, list):
            for idx, entry in enumerate(raw_calls):
                if not isinstance(entry, dict):
                    continue
                self.proposed_calls.append(entry)
                name = entry.get("name")
                if not isinstance(name, str) or not name:
                    continue
                # Decoded before the gate (issue #410): a provider that
                # string-ifies ``arguments`` would otherwise hand the policy
                # an empty dict, and every argument-pattern rule would
                # silently stop matching — the same coercion the seam
                # adapter applies.
                arguments = _as_object(entry.get("arguments"))
                call_id = entry.get("call_id")
                if not isinstance(call_id, str) or not call_id:
                    call_id = f"step{self._step}-call{idx}"
                parsed_calls.append(
                    ToolCall(name=name, arguments=arguments, call_id=call_id)
                )
        return ModelTurn(text=text, tool_calls=parsed_calls, tokens=0)


class CodingSpecialist(Agent):
    """A leaf coding specialist executing via ``CoderLoopFacade`` + ``CoderToolLoopPipeline``.

    ``model`` is optional: with no model the specialist still answers
    deterministically from the delegation payload (an empty packet — no
    ``goal`` key — is a valid input and returns an empty-goal result rather
    than raising). With a model, it runs the shared coder loop under the
    caller's routing context and permission mode, defaulting confirmation to
    fail-closed (``_deny_confirm``); ``ModelTurn.tokens`` is always 0 on
    this seam, so runs are bounded by ``max_steps``, never ``max_tokens``.
    A turn carrying ``tool_calls`` either meets an executor — a tool
    catalogue (``tools`` or a runtime-bound factory) plus the gate, the
    coder's own collaborators — and runs each call through permission →
    confirm → execute with the outcomes in ``tool_results``, or — with no
    catalogue to draw on — is refused by name (``no_executor``) so a
    proposal is never mistaken for work.
    """

    role: AgentRole = AgentRole.CODING_SPECIALIST
    can_delegate: bool = False

    def __init__(
        self,
        *,
        name: str | None = None,
        model: ModelLike | None = None,
        ledger: Any = None,
        orchestrator: Any = None,
        tools: Mapping[str, Tool] | None = None,
        permissions: ToolPermissionPolicy | None = None,
        tools_factory: Callable[[Path | None], dict[str, Tool]] | None = None,
        workspace: Path | None = None,
        permission_mode: CoderPermissionMode | None = None,
        confirm: ConfirmCallback | None = None,
        hooks: HookRegistry | None = None,
        max_steps: int = 25,
        transcript_dir: Path | None = None,
        blob_store: Any = None,
        model_router: Any = None,
    ) -> None:
        super().__init__(name=name or "coding", ledger=ledger, orchestrator=orchestrator)
        self._model = model
        self._tools = dict(tools) if tools is not None else None
        self._tools_factory = tools_factory
        self._workspace_path = workspace
        self._permission_mode = permission_mode
        # The host's own gate (issue #410), injected exactly like the model
        # and never constructed here: when given it is the policy every
        # call is evaluated by — the facade clamps it in place to the
        # mutating floor — and ``permission_mode`` is not consulted. ``None``
        # is the runtime's own posture: the gate is built per delegation from
        # the delegation's permission mode.
        self._permissions = permissions
        self._confirm = confirm
        self._hooks = hooks
        self._max_steps = max(1, max_steps)
        self._transcript_dir = transcript_dir
        self._blob_store = blob_store
        self._model_router = model_router

    @property
    def executor_wired(self) -> bool:
        """Whether a tool catalogue can be produced (issue #410's wiring fact).

        The executor is a catalogue the loop can draw on: a dict injected at
        construction, or the runtime-bound factory ``bind_runtime`` attaches
        once the ``Runtime`` exists. A specialist with neither refuses a
        proposing turn by name (``no_executor``, see :meth:`handle`) rather
        than returning proposals nobody runs; the gate itself is never the
        missing piece — it is built per delegation, or injected as
        ``permissions``. An injected empty dict is no executor (the loop
        would refuse every proposal by name); a bound factory counts as
        wired here, since what it yields is known only at dispatch.
        """
        return bool(self._tools) or self._tools_factory is not None

    def bind_runtime(
        self,
        *,
        ledger: Any = None,
        blob_store: Any = None,
        tools_factory: Callable[[Path | None], dict[str, Tool]] | None = None,
        transcript_dir: Path | None = None,
        model_router: Any = None,
    ) -> None:
        """Attach runtime-owned services after ``Runtime.build`` finishes."""
        if ledger is not None and self._ledger is None:
            self._ledger = ledger
        if blob_store is not None and self._blob_store is None:
            self._blob_store = blob_store
        if tools_factory is not None and self._tools_factory is None:
            self._tools_factory = tools_factory
        if transcript_dir is not None and self._transcript_dir is None:
            self._transcript_dir = transcript_dir
        if model_router is not None and self._model_router is None:
            self._model_router = model_router

    def _resolve_workspace(
        self, message: AgentMessage, ctx: AgentContext
    ) -> tuple[Path | None, Workspace | None]:
        """Resolve the jail this delegation works in — the standard seam first.

        Resolution order: the task's declared workspace on
        ``ctx.metadata[WORKSPACE_METADATA_KEY]`` — the seam the orchestrator
        sets from the task's projected workspace and ``AgentContext.child()``
        copies to every delegated child, so the specialist reads the code the
        delegated task is about — then an explicit ``payload["workspace"]``
        override, then the workspace the composition root threaded in at
        construction. A path that is not a directory resolves the tools seam
        to the bare runtime catalogue but still carries the path to the
        caller.
        """
        ws_path = _ws_path_from(ctx.metadata.get(WORKSPACE_METADATA_KEY))
        if ws_path is None:
            ws_path = _ws_path_from(message.payload.get("workspace"))
        if ws_path is None:
            ws_path = self._workspace_path
        if ws_path is None:
            return None, None

        return ws_path, Workspace(ws_path) if ws_path.is_dir() else None

    def _resolve_tools(self, ws_path: Path | None) -> dict[str, Tool]:
        if self._tools is not None:
            return dict(self._tools)
        if self._tools_factory is not None:
            return dict(self._tools_factory(ws_path))
        return {}

    async def handle(self, message: AgentMessage, ctx: AgentContext) -> AgentResult[Any]:
        goal = str(message.payload.get("goal", ""))
        default_text = f"coding specialist accepted delegation (goal={goal!r})"
        if self._model is None:
            return AgentResult.success(
                {
                    "agent": self.name,
                    "role": self.role.value,
                    "goal": goal,
                    "text": default_text,
                    "tool_calls": [],
                }
            )

        ws_path, workspace_obj = self._resolve_workspace(message, ctx)
        tools = self._resolve_tools(ws_path)
        tool_names = tuple(tools.keys()) if tools else CODING_TOOL_NAMES
        adapter = _ModelLikeToolAdapter(
            model=self._model,
            ctx=ctx,
            goal=goal,
            tool_names=tool_names,
        )
        session = Session(transcript_dir=self._transcript_dir)
        coder_mode = self._permission_mode or _PERMISSION_MODE_MAP.get(
            ctx.permission_mode, CoderPermissionMode.ASK
        )
        run_id = uuid.uuid4()
        ledger = self._ledger
        call_journal = (
            CallJournal(ledger, run_id, blob_store=self._blob_store)
            if ledger is not None
            else None
        )
        tool_journal = (
            LedgerToolJournal(ledger, ctx.correlation_id, blob_store=self._blob_store)
            if ledger is not None
            else None
        )
        policy = self._permissions or ToolPermissionPolicy(
            mode=coder_mode,
            allow=[*READ_ONLY_TOOLS],
            mutating_tools=(*DEFAULT_MUTATING_TOOLS, *MUTATING_RUNTIME_TOOLS),
        )
        facade = CoderLoopFacade(
            model=adapter,
            tools=tools,
            session=session,
            run_id=run_id,
            call_journal=call_journal,
            permissions=policy,
            hooks=self._hooks,
            confirm=self._confirm,
            tool_journal=tool_journal,
            workspace=workspace_obj,
            modality=ctx.modality,
            permission_mode=ctx.permission_mode,
        )
        effective_max_steps = self._max_steps if tools else 1
        pipeline_result = await CoderToolLoopPipeline().run(
            PipelineTask(
                goal=goal,
                correlation_id=ctx.correlation_id,
                session_id=ctx.session_id,
                params={"max_steps": effective_max_steps},
            ),
            facade,
        )
        if pipeline_result.summary:
            text = pipeline_result.summary
        elif adapter.saw_real_text:
            text = ""
        else:
            text = default_text

        # Issue #410's named refusal: a turn that proposed calls while no
        # catalogue could be produced (no injected tools, no factory, or a
        # factory that came back empty) is refused by name, naming the calls
        # it declined to run — the loop's one step above answered each with
        # its own ``no such tool``, but a proposal returned as a plain
        # failed run would read like work that was attempted; this reads as
        # the wiring gap it is. A text-only turn from the same specialist
        # is still the pre-#410 shape: nothing was proposed, nothing to run.
        if not tools and adapter.proposed_calls:
            log.warning(
                "coding_specialist.no_executor",
                goal=goal,
                proposed=len(adapter.proposed_calls),
            )
            return AgentResult.failure(
                PaaError(
                    "the coding specialist has no tool executor wired — refusing "
                    "to return tool_calls nobody runs",
                    reason="no_executor",
                    tools=[str(c.get("name")) for c in adapter.proposed_calls],
                )
            )

        metrics = dict(pipeline_result.metrics)
        # The per-call outcomes (#410) are the loop's own record of what it
        # did with each call — executed, denied or failed, with the result
        # or refusal the model would have read back — so the delegating
        # caller sees what the specialist could and could not do. Absent
        # when nothing was called: a text-only turn has no tool results.
        outcomes = list(facade.outcomes)
        log.info(
            "coding_specialist.tool_calls_executed",
            goal=goal,
            proposed=len(adapter.proposed_calls),
            executed=sum(1 for o in outcomes if o["outcome"] == "executed"),
        )
        return AgentResult.success(
            {
                "agent": self.name,
                "role": self.role.value,
                "goal": goal,
                "text": text,
                "tool_calls": adapter.proposed_calls,
                "status": pipeline_result.status.value,
                "stopped_reason": metrics.get("stopped_reason"),
                "steps": metrics.get("steps", 0),
                "executed_calls": metrics.get("executed_calls", 0),
                "denied_calls": metrics.get("denied_calls", 0),
                "metrics": metrics,
                "artifacts": [
                    {"kind": a.kind, "sha256": a.sha256} for a in pipeline_result.artifacts
                ],
                **({"tool_results": outcomes} if outcomes else {}),
            }
        )

