"""The digest and the push policy — the ambient layer's default outbound
(ADR-0061 §6).

The digest is the default outbound: an operator briefing that groups the
refused triggers (unknown senders surface *here*, per the ADR — never as
tasks), the tasks the intake guard created, and the approvals the operator
owes. Push is the exception, not the rule: reserved for exactly three
cases (blocked-on-you, failure, needs-approval), each individually
config-gated, all subject to quiet hours, and all dead while the master
switch is off. :func:`should_push` is the whole policy — a pure, total function of the
case, the config and the moment — :func:`emit_push` / :class:`PushNotifier`
gate outbound channel sends through it, and :func:`build_digest` is a pure
fold over the ambient event stream
(:class:`~paa.core.types.TriggerReceivedPayload` /
:class:`~paa.core.types.EligibilityDecidedPayload`), the same shapes the
intake guard journals.

What the fold refuses to do is lose a row: a trigger whose decision has
not landed (a crash between the two journal appends) and a decision whose
vocabulary this build does not know both surface in :attr:`Digest.undecided`
— visible to the operator, never silently dropped, never mislabelled as a
refusal.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

import structlog

from paa.ambient.channels import (
    CHANNEL_UNCONFIGURED,
    TRANSPORT_ERROR,
    ChannelAdapter,
    HttpxTelegramTransport,
    SendResult,
    TelegramAdapter,
)
from paa.ambient.intake import DECISION_TASK_CREATED
from paa.ambient.producer import APPROVAL_STATUS_APPROVED, APPROVAL_STATUS_REJECTED
from paa.ambient.schedule import in_quiet_hours
from paa.config import AmbientSettings
from paa.core.types import EligibilityDecidedPayload, TriggerReceivedPayload

__all__ = [
    "PUSH_CASES",
    "PUSH_SUPPRESSED_BY_POLICY",
    "Digest",
    "DigestCreatedEntry",
    "DigestRefusedEntry",
    "DigestUndecidedEntry",
    "PushNotifier",
    "PushOutcome",
    "build_default_push_notifier",
    "build_digest",
    "emit_push",
    "should_push",
]

log = structlog.get_logger(__name__)

#: The three push cases of ADR-0061 §6. The digest is the default outbound;
#: these are the cases loud enough to interrupt, and each is individually
#: config-gated (``push_blocked_on_operator`` / ``push_failure`` /
#: ``push_needs_approval``).
PUSH_CASES: Final[frozenset[str]] = frozenset(
    {"blocked_on_operator", "failure", "needs_approval"}
)


# ---------------------------------------------------------------------------
# The push policy
# ---------------------------------------------------------------------------


def should_push(
    case: str,
    settings: AmbientSettings,
    *,
    now: datetime | None = None,
) -> bool:
    """Whether one push case may interrupt the operator right now.

    Deterministic and fail-closed: the master switch must be on, the case
    must be one of :data:`PUSH_CASES` and its config gate must be True,
    and the moment must sit outside quiet hours. A case outside the
    vocabulary refuses rather than passing — an unknown urgency is not a
    known emergency. ``now`` defaults to the real UTC clock and is
    injectable so the quiet-hours behaviour is testable to the minute.
    """
    if not settings.enabled:
        return False
    gates: dict[str, bool] = {
        "blocked_on_operator": settings.push_blocked_on_operator,
        "failure": settings.push_failure,
        "needs_approval": settings.push_needs_approval,
    }
    if case not in PUSH_CASES or not gates[case]:
        return False
    moment = now if now is not None else datetime.now(UTC)
    return not in_quiet_hours(
        settings.quiet_hours_start, settings.quiet_hours_end, moment
    )


#: Refusal reason recorded when :func:`should_push` suppresses a push event.
PUSH_SUPPRESSED_BY_POLICY: Final = "suppressed_by_policy"


@dataclass(frozen=True, slots=True)
class PushOutcome:
    """Outcome of attempting to emit one push notification.

    ``reason`` is ``None`` exactly when ``pushed`` is ``True``; otherwise it
    names why the push did not go out (``suppressed_by_policy``,
    ``channel_unconfigured``, or ``transport_error``).
    """

    case: str
    pushed: bool
    reason: str | None = None
    send_result: SendResult | None = None


def emit_push(
    case: str,
    message: str,
    settings: AmbientSettings,
    *,
    channel: ChannelAdapter | None = None,
    correlation_id: str | None = None,
    now: datetime | None = None,
) -> PushOutcome:
    """Evaluate :func:`should_push` and dispatch ``message`` over ``channel``.

    Never raises on channel transport failures: a push notification is an
    operator alert and must not crash the daemon or orchestrator path that
    emitted it.
    """
    moment = now if now is not None else datetime.now(UTC)
    if not should_push(case, settings, now=moment):
        log.debug(
            "ambient.push_suppressed",
            case=case,
            correlation_id=correlation_id,
        )
        return PushOutcome(
            case=case,
            pushed=False,
            reason=PUSH_SUPPRESSED_BY_POLICY,
        )
    if channel is None:
        log.debug(
            "ambient.push_unconfigured",
            case=case,
            correlation_id=correlation_id,
        )
        return PushOutcome(
            case=case,
            pushed=False,
            reason=CHANNEL_UNCONFIGURED,
        )
    try:
        result = channel.send(message)
    except Exception as exc:
        log.warning(
            "ambient.push_transport_error",
            case=case,
            correlation_id=correlation_id,
            error=type(exc).__name__,
        )
        return PushOutcome(
            case=case,
            pushed=False,
            reason=TRANSPORT_ERROR,
        )
    if not result.delivered:
        log.warning(
            "ambient.push_failed",
            case=case,
            correlation_id=correlation_id,
            reason=result.reason,
        )
        return PushOutcome(
            case=case,
            pushed=False,
            reason=result.reason,
            send_result=result,
        )
    log.info(
        "ambient.push_sent",
        case=case,
        correlation_id=correlation_id,
        channel=channel.channel,
    )
    return PushOutcome(
        case=case,
        pushed=True,
        reason=None,
        send_result=result,
    )


class PushNotifier:
    """Production seam binding :func:`emit_push` to settings and a channel.

    Constructed at composition roots (``Runtime.build`` / ``Daemon``) and
    injected into producers (dispatch failure path, stall watchdog, human
    gate opener) so every push passes through :func:`should_push`.
    """

    def __init__(
        self,
        settings: AmbientSettings,
        channel: ChannelAdapter | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        self._channel = channel
        self._clock = clock

    def notify(
        self,
        case: str,
        message: str,
        *,
        correlation_id: str | None = None,
    ) -> PushOutcome:
        """Emit one push event for ``case``, respecting policy and quiet hours."""
        now = self._clock() if self._clock is not None else None
        return emit_push(
            case,
            message,
            self._settings,
            channel=self._channel,
            correlation_id=correlation_id,
            now=now,
        )

    async def notify_async(
        self,
        case: str,
        message: str,
        *,
        correlation_id: str | None = None,
    ) -> PushOutcome:
        """Async variant of :meth:`notify` offloading channel I/O to a thread."""
        return await asyncio.to_thread(
            self.notify,
            case,
            message,
            correlation_id=correlation_id,
        )


def build_default_push_notifier(settings: AmbientSettings) -> PushNotifier:
    """Build the default Telegram-backed :class:`PushNotifier` from settings.

    Constructs :class:`HttpxTelegramTransport` only when ``bot_token`` is
    configured so an unconfigured channel stays structurally offline.
    """
    tg = settings.telegram
    transport = HttpxTelegramTransport(bot_token=tg.bot_token) if tg.bot_token else None
    return PushNotifier(settings, TelegramAdapter(tg, transport=transport))


# ---------------------------------------------------------------------------
# The digest
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DigestRefusedEntry:
    """One refused trigger, as the operator sees it in the digest.

    This is where an unknown sender surfaces (ADR-0061 §2): sender,
    channel, which gate refused and why — enough to triage, never the
    task, and the content only as its bounded preview carrier's companion
    (the ``TRIGGER_RECEIVED`` row the entry cites by trigger id).
    """

    trigger_id: str
    channel: str
    sender: str
    decision: str
    reason: str | None
    received_at: datetime


@dataclass(frozen=True, slots=True)
class DigestCreatedEntry:
    """One task the intake guard created, under its mandate template."""

    trigger_id: str
    mandate_id: str
    decided_at: datetime


@dataclass(frozen=True, slots=True)
class DigestUndecidedEntry:
    """A trigger the stream cannot fully account for.

    Either the decision row has not landed (a crash between the two
    journal appends) or its decision vocabulary is unknown to this build.
    Both are surfaced, never dropped and never folded into a refusal: a
    digest that invented outcomes would be a second truth.
    """

    trigger_id: str
    channel: str | None
    sender: str | None
    received_at: datetime | None


@dataclass(frozen=True, slots=True)
class Digest:
    """The operator briefing: what was refused, created, owed, unaccounted.

    Frozen and hashable like every ambient record. ``pending_approvals``
    holds the created tasks whose rule declared operator approval required
    and whose approval has not yet been resolved (via the optional
    ``approval_states`` mapping supplied from
    :meth:`paa.ambient.producer.AmbientTaskProducer.approval_states`).
    """

    generated_at: datetime
    refused: tuple[DigestRefusedEntry, ...] = ()
    created: tuple[DigestCreatedEntry, ...] = ()
    pending_approvals: tuple[DigestCreatedEntry, ...] = ()
    undecided: tuple[DigestUndecidedEntry, ...] = ()


def build_digest(
    events: Sequence[TriggerReceivedPayload | EligibilityDecidedPayload],
    *,
    generated_at: datetime | None = None,
    approval_states: Mapping[str, str] | None = None,
) -> Digest:
    """Fold the ambient event stream into a :class:`Digest`.

    Pure and deterministic: entries render in first-seen trigger order, a
    redelivered ``TRIGGER_RECEIVED`` dedupes by trigger id, and a decision
    without its received row (or the reverse) lands in ``undecided``
    rather than being dropped. ``generated_at`` defaults to the real UTC
    clock and is injectable, like every stamp in this module. When
    ``approval_states`` is supplied (mapping ``trigger_id`` to
    ``"pending"``, ``"approved"``, or ``"rejected"``), resolved approvals
    leave ``pending_approvals``; omitting it preserves the raw stream
    view where every ``requires_approval=True`` entry appears pending.
    """
    received: dict[str, TriggerReceivedPayload] = {}
    decided: dict[str, EligibilityDecidedPayload] = {}
    order: list[str] = []
    for event in events:
        if event.trigger_id not in order:
            order.append(event.trigger_id)
        if isinstance(event, TriggerReceivedPayload):
            received.setdefault(event.trigger_id, event)
        elif isinstance(event, EligibilityDecidedPayload):
            decided.setdefault(event.trigger_id, event)

    refused: list[DigestRefusedEntry] = []
    created: list[DigestCreatedEntry] = []
    pending: list[DigestCreatedEntry] = []
    undecided: list[DigestUndecidedEntry] = []
    for trigger_id in order:
        rec = received.get(trigger_id)
        dec = decided.get(trigger_id)
        if dec is None or rec is None:
            # Either half missing: the decision row has not landed (a crash
            # between the two journal appends) or the received row did (a
            # stream that starts mid-lineage). Surface, never drop, never
            # mislabel: a refused entry without provenance would read as a
            # triageable fact about a sender we cannot name.
            undecided.append(
                DigestUndecidedEntry(
                    trigger_id=trigger_id,
                    channel=rec.channel if rec is not None else None,
                    sender=rec.sender if rec is not None else None,
                    received_at=rec.received_at if rec is not None else None,
                )
            )
            continue
        if dec.decision == DECISION_TASK_CREATED:
            entry = DigestCreatedEntry(
                trigger_id=trigger_id,
                mandate_id=dec.mandate_id or "",
                decided_at=dec.decided_at,
            )
            created.append(entry)
            if dec.requires_approval:
                state = (
                    approval_states.get(trigger_id)
                    if approval_states is not None
                    else None
                )
                if state not in {APPROVAL_STATUS_APPROVED, APPROVAL_STATUS_REJECTED}:
                    pending.append(entry)
            continue
        refused.append(
            DigestRefusedEntry(
                trigger_id=trigger_id,
                channel=rec.channel if rec is not None else "",
                sender=rec.sender if rec is not None else "",
                decision=dec.decision,
                reason=dec.reason,
                received_at=rec.received_at if rec is not None else dec.decided_at,
            )
        )
    return Digest(
        generated_at=generated_at if generated_at is not None else datetime.now(UTC),
        refused=tuple(refused),
        created=tuple(created),
        pending_approvals=tuple(pending),
        undecided=tuple(undecided),
    )
