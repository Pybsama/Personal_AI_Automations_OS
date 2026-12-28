"""Production push producers for ADR-0061 §6 ``PUSH_CASES`` (issue #433).

Verifies that:
* :func:`emit_push` / :class:`PushNotifier` enforce :func:`should_push`
  (master switch, per-case gate, quiet hours, closed vocabulary) before
  ever calling a channel adapter, and isolate transport errors.
* ``Daemon._claim_and_run`` emits ``failure`` on task failure (redacted).
* ``Daemon._run_watchdog_tick`` emits ``blocked_on_operator`` once per
  stalled lineage, deduplicating repeats until the stall clears — and the
  once-per-stall marker is consumed only when the push actually went out,
  so a tick inside quiet hours or over a refusing channel retries rather
  than swallowing the alert for the whole stall.
* ``ChiefOrchestrator.open_gate_with_id`` emits ``needs_approval`` when a
  new human gate is opened and does not double-push on redelivery.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from paa.agents.base import AgentContext
from paa.agents.orchestrator import ChiefOrchestrator
from paa.ambient.channels import CHANNEL_UNCONFIGURED, TRANSPORT_ERROR, SendResult
from paa.ambient.intake import TriggerPayload
from paa.ambient.notify import (
    PUSH_SUPPRESSED_BY_POLICY,
    PushNotifier,
    emit_push,
)
from paa.config import AmbientSettings, TelegramChannelSettings
from paa.core.types import AgentRole, EventType
from paa.daemon import Daemon
from paa.ledger.events import LedgerEvent
from paa.ledger.store import LedgerStore
from paa.ledger.watchdog import WatchdogStatus

NOON = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
NIGHT = datetime(2026, 12, 18, 23, 30, tzinfo=UTC)


def _ambient(**overrides: object) -> AmbientSettings:
    kwargs: dict[str, object] = {
        "enabled": True,
        "telegram": TelegramChannelSettings(allowed_sender_ids=("111",)),
    }
    kwargs.update(overrides)
    return AmbientSettings(**kwargs)  # type: ignore[arg-type]


class _RecordingChannel:
    """In-memory ``ChannelAdapter`` double that records outbound messages."""

    def __init__(
        self,
        *,
        result: SendResult | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.sent: list[str] = []
        self._result = result or SendResult(delivered=True, reason=None)
        self._raises = raises

    @property
    def channel(self) -> str:
        return "telegram"

    def poll(self) -> list[TriggerPayload]:
        return []

    def send(self, message: str) -> SendResult:
        self.sent.append(message)
        if self._raises is not None:
            raise self._raises
        return self._result


class _RefusingChannel(_RecordingChannel):
    """Refuses every send while ``refusing`` is set, delivers after it clears.

    The refusal raises (the ``transport_error`` path) so the daemon's
    once-per-stall marker must not be consumed by an attempt the channel
    swallowed — the regression this double exists to pin.
    """

    def __init__(self) -> None:
        super().__init__()
        self.refusing = True

    def send(self, message: str) -> SendResult:
        if self.refusing:
            raise RuntimeError("telegram unreachable")
        return super().send(message)


class _MutableClock:
    """PushNotifier clock double whose moment the test advances."""

    def __init__(self, moment: datetime) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


class _FakeMessage:
    def __init__(self, msg_id: str, cid: str, *, attempts: int = 1) -> None:
        self.id = msg_id
        self.stream = "orchestrator:core"
        self.payload = {"correlation_id": cid}
        self.attempts = attempts


class _FakeQueue:
    def __init__(self, messages: list[_FakeMessage]) -> None:
        self._messages = messages
        self.acked: list[str] = []
        self.nacked: list[tuple[str, str, float]] = []

    async def reclaim_expired(self) -> int:
        return 0

    async def claim(self, stream: object, consumer: str, *, limit: int) -> list[_FakeMessage]:
        del stream, consumer, limit
        drained = self._messages
        self._messages = []
        return drained

    async def ack(self, msg_id: str) -> None:
        self.acked.append(msg_id)

    async def nack(
        self, msg_id: str, reason: str, *, retry_delay_seconds: float = 0.0
    ) -> None:
        self.nacked.append((msg_id, reason, retry_delay_seconds))


class TestEmitPush:
    def test_delivers_allowed_case_outside_quiet_hours(self) -> None:
        channel = _RecordingChannel()
        outcome = emit_push(
            "failure",
            "boom",
            _ambient(),
            channel=channel,
            correlation_id="cid-1",
            now=NOON,
        )
        assert outcome.pushed is True
        assert outcome.reason is None
        assert channel.sent == ["boom"]

    def test_suppressed_by_master_switch_never_calls_channel(self) -> None:
        channel = _RecordingChannel()
        outcome = emit_push(
            "failure",
            "boom",
            _ambient(enabled=False),
            channel=channel,
            now=NOON,
        )
        assert outcome.pushed is False
        assert outcome.reason == PUSH_SUPPRESSED_BY_POLICY
        assert channel.sent == []

    def test_suppressed_by_quiet_hours_never_calls_channel(self) -> None:
        channel = _RecordingChannel()
        outcome = emit_push(
            "blocked_on_operator",
            "stalled",
            _ambient(),
            channel=channel,
            now=NIGHT,
        )
        assert outcome.pushed is False
        assert outcome.reason == PUSH_SUPPRESSED_BY_POLICY
        assert channel.sent == []

    def test_unconfigured_channel_returns_named_reason(self) -> None:
        outcome = emit_push("failure", "boom", _ambient(), channel=None, now=NOON)
        assert outcome.pushed is False
        assert outcome.reason == CHANNEL_UNCONFIGURED

    def test_transport_exception_is_contained(self) -> None:
        channel = _RecordingChannel(raises=RuntimeError("network down"))
        outcome = emit_push("failure", "boom", _ambient(), channel=channel, now=NOON)
        assert outcome.pushed is False
        assert outcome.reason == TRANSPORT_ERROR


class TestDaemonPushProducers:
    async def test_dispatch_failure_emits_failure_push_and_nacks(self) -> None:
        channel = _RecordingChannel()
        notifier = PushNotifier(_ambient(), channel, clock=lambda: NOON)
        queue = _FakeQueue([_FakeMessage("m-1", "cid-fail", attempts=1)])

        async def _boom(cid: str) -> None:
            raise RuntimeError(f"exploded for {cid}")

        rt = SimpleNamespace(queue=queue, run=_boom)
        daemon = Daemon(rt, notifier=notifier)  # type: ignore[arg-type]

        claimed = await daemon._claim_and_run()
        assert claimed == 1
        assert len(queue.nacked) == 1
        assert queue.nacked[0][0] == "m-1"
        assert len(channel.sent) == 1
        assert "cid-fail" in channel.sent[0]
        assert "exploded for cid-fail" in channel.sent[0]

    async def test_dispatch_failure_respects_push_failure_gate(self) -> None:
        channel = _RecordingChannel()
        notifier = PushNotifier(
            _ambient(push_failure=False), channel, clock=lambda: NOON
        )
        queue = _FakeQueue([_FakeMessage("m-2", "cid-muted")])

        async def _boom(cid: str) -> None:
            raise RuntimeError(f"muted failure {cid}")

        rt = SimpleNamespace(queue=queue, run=_boom)
        daemon = Daemon(rt, notifier=notifier)  # type: ignore[arg-type]

        await daemon._claim_and_run()
        assert len(queue.nacked) == 1
        assert channel.sent == []

    async def test_watchdog_stall_pushes_once_per_stall_and_resets_when_cleared(
        self, ledger: LedgerStore
    ) -> None:
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "watchdog-push-stall")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "stall check"},
            )
        )
        channel = _RecordingChannel()
        notifier = PushNotifier(_ambient(), channel, clock=lambda: NOON)
        current_time = datetime.now(UTC) + timedelta(seconds=600)
        rt = SimpleNamespace(ledger=ledger)
        daemon = Daemon(
            rt,  # type: ignore[arg-type]
            notifier=notifier,
            watchdog_stale_after_s=300.0,
            watchdog_clock=lambda: current_time,
        )

        # First stalled tick pushes blocked_on_operator.
        v1 = await daemon._run_watchdog_tick()
        assert v1 is not None and v1.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 1
        assert str(cid) in channel.sent[0]

        # Second stalled tick on the same lineage is deduplicated.
        v2 = await daemon._run_watchdog_tick()
        assert v2 is not None and v2.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 1

        # Fresh heartbeat clears the stall tracking.
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.PLAN_COMPILED,
                payload={"steps": []},
            )
        )
        current_time = datetime.now(UTC)
        v3 = await daemon._run_watchdog_tick()
        assert v3 is not None and v3.status is WatchdogStatus.HEALTHY

        # A subsequent stall pushes again.
        current_time = datetime.now(UTC) + timedelta(seconds=600)
        v4 = await daemon._run_watchdog_tick()
        assert v4 is not None and v4.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 2

    async def test_watchdog_stall_respects_push_blocked_on_operator_gate(
        self, ledger: LedgerStore
    ) -> None:
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "watchdog-push-muted")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "muted stall"},
            )
        )
        channel = _RecordingChannel()
        notifier = PushNotifier(
            _ambient(push_blocked_on_operator=False),
            channel,
            clock=lambda: NOON,
        )
        later = datetime.now(UTC) + timedelta(seconds=600)
        rt = SimpleNamespace(ledger=ledger)
        daemon = Daemon(
            rt,  # type: ignore[arg-type]
            notifier=notifier,
            watchdog_stale_after_s=300.0,
            watchdog_clock=lambda: later,
        )

        verdict = await daemon._run_watchdog_tick()
        assert verdict is not None and verdict.status is WatchdogStatus.STALLED
        assert channel.sent == []

    async def test_watchdog_stall_first_seen_in_quiet_hours_pushes_when_window_clears(
        self, ledger: LedgerStore
    ) -> None:
        """Regression: quiet hours must not consume the once-per-stall alert.

        A stall whose first stalled tick falls inside the quiet window has
        its push suppressed by ``should_push``; the once-per-stall marker is
        only set when the push actually went out, so a later tick on the
        same still-open stall — outside quiet hours — still fires
        ``blocked_on_operator`` instead of deduplicating it away.
        """
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "watchdog-push-quiet-hours")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "night stall"},
            )
        )
        channel = _RecordingChannel()
        clock = _MutableClock(NIGHT)
        notifier = PushNotifier(_ambient(), channel, clock=clock)
        stale_at = datetime.now(UTC) + timedelta(seconds=600)
        rt = SimpleNamespace(ledger=ledger)
        daemon = Daemon(
            rt,  # type: ignore[arg-type]
            notifier=notifier,
            watchdog_stale_after_s=300.0,
            watchdog_clock=lambda: stale_at,
        )

        # First stalled tick lands inside quiet hours (22:00-07:00): the
        # push is suppressed and must not consume the alert.
        v1 = await daemon._run_watchdog_tick()
        assert v1 is not None and v1.status is WatchdogStatus.STALLED
        assert channel.sent == []

        # A later tick on the same stall, outside quiet hours, pushes.
        clock.moment = NOON
        v2 = await daemon._run_watchdog_tick()
        assert v2 is not None and v2.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 1
        assert str(cid) in channel.sent[0]

        # Once the push has actually fired, repeats are deduplicated again.
        v3 = await daemon._run_watchdog_tick()
        assert v3 is not None and v3.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 1

    async def test_watchdog_stall_retries_push_when_channel_refuses(
        self, ledger: LedgerStore
    ) -> None:
        """Regression: a refused send must not consume the once-per-stall alert.

        The channel swallowing the push (``transport_error``) leaves the
        stall unmarked, so the next tick retries and an operator whose
        channel recovers is still alerted about the still-open stall.
        """
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "watchdog-push-refused")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "refused stall"},
            )
        )
        channel = _RefusingChannel()
        notifier = PushNotifier(_ambient(), channel, clock=lambda: NOON)
        stale_at = datetime.now(UTC) + timedelta(seconds=600)
        rt = SimpleNamespace(ledger=ledger)
        daemon = Daemon(
            rt,  # type: ignore[arg-type]
            notifier=notifier,
            watchdog_stale_after_s=300.0,
            watchdog_clock=lambda: stale_at,
        )

        # First stalled tick: the channel refuses the send.
        v1 = await daemon._run_watchdog_tick()
        assert v1 is not None and v1.status is WatchdogStatus.STALLED
        assert channel.sent == []

        # The channel recovers; the next tick still pushes for that stall.
        channel.refusing = False
        v2 = await daemon._run_watchdog_tick()
        assert v2 is not None and v2.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 1
        assert str(cid) in channel.sent[0]

        # And deduplicates once the push has gone out.
        v3 = await daemon._run_watchdog_tick()
        assert v3 is not None and v3.status is WatchdogStatus.STALLED
        assert len(channel.sent) == 1


class TestOrchestratorApprovalPush:
    async def test_open_gate_emits_needs_approval_once_per_question(
        self, ledger: LedgerStore
    ) -> None:
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "approval-push-1")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "sensitive action"},
            )
        )
        channel = _RecordingChannel()
        notifier = PushNotifier(_ambient(), channel, clock=lambda: NOON)
        orch = ChiefOrchestrator(ledger, push_notifier=notifier)
        ctx = AgentContext(
            correlation_id=cid,
            session_id=uuid.uuid5(uuid.NAMESPACE_URL, "approval-push-sess-1"),
        )

        disc1, _ = await orch.open_gate_with_id(
            ctx,
            AgentRole.POLICY_RISK,
            {"reason": "requires human approval"},
        )
        assert len(channel.sent) == 1
        assert str(cid) in channel.sent[0]
        assert disc1 in channel.sent[0]
        assert "requires human approval" in channel.sent[0]

        # Redelivering the same unanswered question must not double-push.
        disc2, _ = await orch.open_gate_with_id(
            ctx,
            AgentRole.POLICY_RISK,
            {"reason": "requires human approval"},
        )
        assert disc2 == disc1
        assert len(channel.sent) == 1

    async def test_open_gate_respects_push_needs_approval_gate(
        self, ledger: LedgerStore
    ) -> None:
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "approval-push-muted")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "muted gate"},
            )
        )
        channel = _RecordingChannel()
        notifier = PushNotifier(
            _ambient(push_needs_approval=False),
            channel,
            clock=lambda: NOON,
        )
        orch = ChiefOrchestrator(ledger, push_notifier=notifier)
        ctx = AgentContext(
            correlation_id=cid,
            session_id=uuid.uuid5(uuid.NAMESPACE_URL, "approval-push-sess-2"),
        )

        await orch.open_gate_with_id(
            ctx,
            AgentRole.POLICY_RISK,
            {"reason": "policy hold"},
        )
        assert channel.sent == []

    async def test_open_gate_redacts_reason_before_pushing(
        self, ledger: LedgerStore
    ) -> None:
        cid = uuid.uuid5(uuid.NAMESPACE_URL, "approval-push-redact")
        await ledger.append(
            LedgerEvent.create(
                cid,
                EventType.TASK_REQUESTED,
                payload={"goal": "redact check"},
            )
        )
        channel = _RecordingChannel()
        notifier = PushNotifier(_ambient(), channel, clock=lambda: NOON)
        orch = ChiefOrchestrator(ledger, push_notifier=notifier)
        ctx = AgentContext(
            correlation_id=cid,
            session_id=uuid.uuid5(uuid.NAMESPACE_URL, "approval-push-sess-3"),
        )
        secret = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789"
        await orch.open_gate_with_id(
            ctx,
            AgentRole.POLICY_RISK,
            {"reason": f"failed with key {secret}"},
        )
        assert len(channel.sent) == 1
        assert secret not in channel.sent[0]


class TestDefaultNotifierWiring:
    def test_build_default_push_notifier_wires_httpx_transport_when_configured(
        self,
    ) -> None:
        from paa.ambient.channels import HttpxTelegramTransport, TelegramAdapter
        from paa.ambient.notify import build_default_push_notifier

        configured = AmbientSettings(
            enabled=True,
            telegram=TelegramChannelSettings(
                bot_token="123456:TEST_TOKEN",
                operator_chat_id="999",
                allowed_sender_ids=("999",),
            ),
        )
        notifier = build_default_push_notifier(configured)
        assert isinstance(notifier._channel, TelegramAdapter)
        assert isinstance(notifier._channel._transport, HttpxTelegramTransport)

        rt = SimpleNamespace(settings=SimpleNamespace(ambient=configured))
        daemon = Daemon(rt)  # type: ignore[arg-type]
        resolved = daemon._resolve_notifier()
        assert resolved is not None
        assert isinstance(resolved._channel, TelegramAdapter)
        assert isinstance(resolved._channel._transport, HttpxTelegramTransport)

    def test_build_default_push_notifier_keeps_unconfigured_transport_none(
        self,
    ) -> None:
        from paa.ambient.channels import TelegramAdapter
        from paa.ambient.notify import build_default_push_notifier

        unconfigured = AmbientSettings(enabled=True)
        notifier = build_default_push_notifier(unconfigured)
        assert isinstance(notifier._channel, TelegramAdapter)
        assert notifier._channel._transport is None

    def test_daemon_reuses_runtime_push_notifier(self) -> None:
        shared = PushNotifier(_ambient(), _RecordingChannel(), clock=lambda: NOON)
        rt = SimpleNamespace(push_notifier=shared)
        daemon = Daemon(rt)  # type: ignore[arg-type]
        assert daemon._resolve_notifier() is shared

    async def test_notify_async_runs_channel_send_off_event_loop_thread(self) -> None:
        import threading

        loop_thread = threading.get_ident()
        send_threads: list[int] = []

        class _ThreadRecordingChannel(_RecordingChannel):
            def send(self, message: str) -> SendResult:
                send_threads.append(threading.get_ident())
                return super().send(message)

        channel = _ThreadRecordingChannel()
        notifier = PushNotifier(_ambient(), channel, clock=lambda: NOON)
        outcome = await notifier.notify_async("failure", "offloaded")
        assert outcome.pushed is True
        assert send_threads and send_threads[0] != loop_thread
