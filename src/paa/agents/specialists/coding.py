"""The pilot ``coding`` specialist. PLAN:integration-fix:P011, ADR-0041.

Pilot-first: exactly one specialist ships (``coding``). The other RFC §11.8
examples (research/writing/data-analysis/ops, plus five further deferred
examples) are gated behind this pilot's routing-precision gate and are
deliberately *not* built here — no stubs, no empty modules.

The specialist is a leaf: it is only ever reached through
``ChiefOrchestrator.mediate_delegation`` (the sole agent→agent path), and it
never delegates back out (``can_delegate = False``). The delegation graph's
depth/cycle/node guards therefore always see it as a terminal node.

**Tool surface — constrained JSON, not native tool calls.** The specialist
speaks the same narrow ``ModelLike`` seam as every reasoning agent, and its
turn schema is :func:`paa.coder.model_adapter.turn_schema` over
:data:`CODING_TOOL_NAMES`: tool names sit in a JSON-schema ``enum``, so the
model physically cannot emit a tool outside the offered surface. Since N1.5
the pilot offers the full catalogue the coder agent drives (runtime
ledger/memory tools plus the filesystem-read, filesystem-write, shell and
git work tools), so the enum can propose every step the tools dict can
execute. Its mutating half is nine names: the runtime triple
``MUTATING_RUNTIME_TOOLS`` (``submit_task`` / ``run_task`` /
``remember_fact``) plus the six work-tool mutating names (``write_file`` /
``edit_file`` / ``apply_patch`` / ``bash`` / ``git_stage`` / ``git_commit``),
the latter matching ``DEFAULT_MUTATING_TOOLS`` globs (including the
``git_stage*`` glob N1.5 added — that name matches nothing without it).
A mutating tool outside both sets would become read-only-by-accident;
:mod:`tests.agents.test_coding_specialist_p011` pins the coverage so a
future tool cannot slip in uncovered.

**Proposals meet an executor (issue #410).** A turn that carries
``tool_calls`` is not handed back for a later task: the calls are executed
here, sequentially, each through the coder agent's own gate order —
``ToolPermissionPolicy.evaluate`` (deny wins, PLAN refuses every mutating
tool) → the confirm leg on ASK → ``tool.run`` — and the per-call outcomes
fold into the ``AgentResult`` as ``tool_results``. The executor is injected
at construction (the coder's ``{name: Tool}`` dict plus the policy, the same
collaborators :meth:`CoderAgent.build <paa.coder.agent.CoderAgent.build>`
composes), and the specialist stays free of model-loop re-entry: the one
constrained turn is the whole conversation — only its proposals run, there
is never a second model call over the tool results. A specialist built with
a model but no executor refuses a tool_calls-bearing turn by name
(``no_executor``) rather than returning proposals nobody runs; the failure
is loud precisely because the pre-#410 contract let a proposal look like
work.

**What the pilot does not do.** It does not converse with the tool results
(no ``AgentLoop``), does not run the hook chain or the per-call journal
(those live with the coder loop's conversation, not with one gated
execution), and the runtime wires the ledger/memory catalogue only — the
filesystem/shell/git work tools need a workspace no runtime build binds
today, so a proposal for one of those names meets the executor's own named
refusal (``no such tool``), exactly the loop's rule for a name outside the
dict. Routing, guards and the rollback emit are unchanged; the ADR's own
cost list is one enum member, one registration, one package, one emit site,
and the 50-task routing test.
"""

from __future__ import annotations

from typing import Any

import structlog

from paa.agents.base import Agent, AgentContext, AgentMessage, AgentResult
from paa.agents.reasoning import ModelLike
from paa.coder.loop import ConfirmCallback, Tool
from paa.coder.model_adapter import _as_object, turn_schema
from paa.coder.permissions import PermissionOutcome, ToolPermissionPolicy
from paa.core.errors import PaaError
from paa.core.types import AgentRole, PermissionMode

__all__ = ["CODING_TOOL_NAMES", "CodingSpecialist"]

log = structlog.get_logger(__name__)

#: The pilot's offered tool surface. The read-only half is exactly
#: ``READ_ONLY_TOOLS`` in ``coder/runtime_tools.py`` (eleven names: the six
#: runtime reads plus the filesystem-read and git-read halves N1.5
#: aggregated there); the mutating half is ``MUTATING_RUNTIME_TOOLS`` in
#: ``coder/agent.py`` (the runtime triple) plus the six work-tool mutating
#: names, each matching a ``DEFAULT_MUTATING_TOOLS`` glob. Kept as a literal
#: tuple (not imported from either module) so the enum is fixed at import
#: time and the policy-coverage test reads exactly what the model can emit.
#: Deliberate pin growth at N1.5: if the specialist enum stayed narrower
#: than the agent's tools dict it could never propose a work-tool step, and
#: the constrained-JSON enum can only emit names that are in it.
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


class CodingSpecialist(Agent):
    """A leaf coding specialist reached only through ``mediate_delegation``.

    ``model`` is optional: with no model the specialist still answers
    deterministically from the delegation payload (an empty packet — no
    ``goal`` key — is a valid input and returns an empty-goal result rather
    than raising). With a model, one constrained turn is taken
    (``ModelTurn.tokens`` is always 0 on this seam, so runs are bounded by
    callers with ``max_steps``, never ``max_tokens``): a text-only turn is
    returned as before, and a turn carrying ``tool_calls`` either meets the
    injected executor (``tools`` + ``permissions``, the coder's own
    collaborators) and runs each call through permission → confirm →
    execute, or — with no executor wired — is refused by name
    (``no_executor``) so a proposal is never mistaken for work.
    """

    role: AgentRole = AgentRole.CODING_SPECIALIST
    can_delegate: bool = False

    def __init__(
        self,
        *,
        name: str | None = None,
        model: ModelLike | None = None,
        tools: dict[str, Tool] | None = None,
        permissions: ToolPermissionPolicy | None = None,
        confirm: ConfirmCallback | None = None,
        ledger: Any = None,
        orchestrator: Any = None,
    ) -> None:
        super().__init__(name=name or "coding", ledger=ledger, orchestrator=orchestrator)
        self._model = model
        # The executor (issue #410): the coder's tools dict plus its Tool
        # permission policy, injected exactly like the model above — never
        # constructed here. ``None`` is a wired-by-hand specialist that can
        # propose but not run: a tool_calls-bearing turn then refuses by
        # name rather than handing back proposals nobody executes.
        self._tools: dict[str, Tool] | None = dict(tools) if tools is not None else None
        self._permissions: ToolPermissionPolicy | None = permissions
        self._confirm: ConfirmCallback | None = confirm

    @property
    def executor_wired(self) -> bool:
        """Whether the executor is bound (introspection for wiring tests)."""
        return self._tools is not None and self._permissions is not None

    def bind_executor(
        self,
        *,
        tools: dict[str, Tool],
        permissions: ToolPermissionPolicy,
        confirm: ConfirmCallback | None = None,
    ) -> None:
        """Bind the executor after construction (the runtime's build order).

        The runtime's coding specialist is registered in ``_build_agents``
        before the ``Runtime`` it executes through exists — the catalogue
        reaches ``rt.submit`` / ``rt.run`` / the live ledger, i.e. the
        runtime the orchestrator is still being built around — so
        :meth:`Runtime.build <paa.runtime.Runtime.build>` binds the
        executor once the runtime instance exists. The same
        construction-order cycle the chat work-tools door resolves with
        ``bind_confirm`` (``paa/chat/work_tools.py``): constructed at wiring
        time, completed at composition time. A second call replaces the
        bound executor; there is no unbind.
        """
        self._tools = dict(tools)
        self._permissions = permissions
        self._confirm = confirm

    async def handle(self, message: AgentMessage, ctx: AgentContext) -> AgentResult[Any]:
        goal = str(message.payload.get("goal", ""))
        text = f"coding specialist accepted delegation (goal={goal!r})"
        tool_calls: list[dict[str, Any]] = []
        if self._model is not None:
            raw = await self._model.complete_structured(
                f"coding delegation: {goal}",
                turn_schema(list(CODING_TOOL_NAMES)),
                # Forward the routing context exactly as the reasoning agents
                # do: the escalation router decides *whether this call may
                # leave the machine* from the modality and the permission
                # mode, and attributes the crossing to the lineage from the
                # correlation id. A specialist that drops them escalates
                # under the adapter's permissive default mode and records
                # the crossing against a synthetic correlation id — the
                # audit trail then cannot say which task's work left.
                modality=ctx.modality,
                permission_mode=ctx.permission_mode,
                correlation_id=ctx.correlation_id,
                reason="coding delegation",
            )
            # A provider that ignores ``response_format`` can return an
            # explicit ``{"text": null}``: ``dict.get``'s default only fires
            # on a *missing* key, so ``str(raw.get("text", text))`` would
            # narrate the literal "None". Only a real string replaces the
            # deterministic acceptance text — the same defensive posture the
            # seam adapter takes (``model_adapter._to_turn`` degrades
            # non-string text to "").
            model_text = raw.get("text")
            if isinstance(model_text, str):
                text = model_text
            calls = raw.get("tool_calls", [])
            if isinstance(calls, list):
                tool_calls = [c for c in calls if isinstance(c, dict)]
        if not tool_calls:
            # A text-only turn is the pre-#410 shape unchanged: nothing was
            # proposed, so there is nothing to execute and no ``tool_results``
            # key to read.
            return AgentResult.success(
                {
                    "agent": self.name,
                    "role": self.role.value,
                    "goal": goal,
                    "text": text,
                    "tool_calls": tool_calls,
                }
            )
        tools, permissions = self._tools, self._permissions
        if tools is None or permissions is None:
            # The named refusal (issue #410's second leg): a proposal
            # returned as success would be mistaken for work, so the turn
            # fails loudly instead, naming the executor gap and the calls
            # it declined to run blind.
            return AgentResult.failure(
                PaaError(
                    "the coding specialist has no tool executor wired — refusing "
                    "to return tool_calls nobody runs",
                    reason="no_executor",
                    tools=[str(c.get("name")) for c in tool_calls],
                )
            )
        outcomes: list[dict[str, Any]] = []
        for call in tool_calls:
            outcomes.append(
                await _execute_call(
                    call,
                    tools=tools,
                    permissions=permissions,
                    confirm=self._confirm,
                    ctx=ctx,
                )
            )
        log.info(
            "coding_specialist.tool_calls_executed",
            goal=goal,
            proposed=len(tool_calls),
            executed=sum(1 for o in outcomes if o["outcome"] == "executed"),
        )
        return AgentResult.success(
            {
                "agent": self.name,
                "role": self.role.value,
                "goal": goal,
                "text": text,
                "tool_calls": tool_calls,
                "tool_results": outcomes,
            }
        )


async def _execute_call(
    call: dict[str, Any],
    *,
    tools: dict[str, Tool],
    permissions: ToolPermissionPolicy,
    confirm: ConfirmCallback | None,
    ctx: AgentContext,
) -> dict[str, Any]:
    """Run one proposed call through the coder's own gate order.

    The order is the coder agent's, minus the halves that live with the
    loop's conversation: permission first (deny wins; PLAN refuses every
    mutating tool), the confirm leg on ASK, then ``tool.run``. Every
    refusal is a *result* — ``outcome`` names what happened and ``result``
    carries the same message the loop's model would read back — because the
    delegating caller must see what the specialist could and could not do,
    not a crash. A permitted call whose tool raised is a failed execution
    rather than a refusal, the same split the loop's ``CallOutcome`` keeps.
    """
    name = str(call.get("name") or "")
    arguments = _as_object(call.get("arguments"))
    entry: dict[str, Any] = {"tool": name, "arguments": arguments}
    tool = tools.get(name)
    if tool is None:
        return {**entry, "outcome": "denied", "result": f"no such tool '{name}'"}
    decision = permissions.evaluate(name, arguments)
    if decision.outcome is PermissionOutcome.DENY:
        return {
            **entry,
            "outcome": "denied",
            "result": f"permission denied: {decision.reason}",
        }
    if decision.outcome is PermissionOutcome.ASK:
        approved, refusal = await _confirm_leg(
            name, arguments, decision.reason, confirm=confirm, ctx=ctx
        )
        if not approved:
            return {**entry, "outcome": "denied", "result": refusal}
    try:
        result = await tool.run(arguments)
    except Exception as exc:
        return {**entry, "outcome": "failed", "result": f"error: {exc}"}
    return {**entry, "outcome": "executed", "result": result}


async def _confirm_leg(
    name: str,
    arguments: dict[str, Any],
    reason: str,
    *,
    confirm: ConfirmCallback | None,
    ctx: AgentContext,
) -> tuple[bool, str]:
    """The ASK leg: whose word lets a state-changing call run.

    A wired ``confirm`` callback is the host's UI and its verdict is final.
    Without one, the delegation context's standing mode decides:
    ``PermissionMode.AUTO`` is the operator's own unattended word — the
    posture that grants every permission in the mode matrix and maps to
    WORKSPACE_WRITE in dispatch — so the call runs. Any other mode with no
    callback is fail-closed, declined exactly as the coder loop's own
    no-UI default (``_deny_confirm``) declines: never silently
    auto-approved. The returned refusal string names which word was
    missing, so a declined call reads differently from a policy deny.
    """
    if confirm is not None:
        approved = await confirm(name, arguments, reason)
        if approved:
            return True, ""
        return False, "declined by user"
    if ctx.permission_mode is PermissionMode.AUTO:
        log.info("coding_specialist.auto_mode_allows_ask", tool=name)
        return True, ""
    log.warning(
        "coding_specialist.ask_auto_denied",
        tool=name,
        reason="no confirm callback wired and the delegation is not in AUTO mode",
    )
    return False, "declined: ASK-gated call with no confirm callback (context is not AUTO)"
