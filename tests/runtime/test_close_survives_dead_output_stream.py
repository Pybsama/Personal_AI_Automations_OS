"""Runtime.close() survives an output stream whose reader is gone (issue #379).

The doctor's hang was not in anything the report computed — it was in the
teardown that runs after it. ``Runtime.close()`` already had the right
shape for a failing *component*: one ``except`` per entry, warned, never
raised. But the warning itself is a log write, and the log writes go to the
same stream the process is unwinding on. The moment that stream's reader
has gone away — a black-box verification harness that stops reading the
doctor's output mid-report, a ``| head`` that got its lines — every write
raises :class:`BrokenPipeError`, and a warning raised *from inside the
``except`` block* replaces the exception being handled and aborts the
teardown loop itself: every component queued after the failing one — ``db``
last — is never closed.

The relational substrate's aiosqlite worker threads are non-daemon by
aiosqlite's own design and only stop when their connection is closed, so a
``db`` whose ``close()`` never ran leaves threads the interpreter blocks
on forever in ``threading._shutdown`` — the process never terminates
(``timeout`` exit 124), the exact shape issue #379 reported.

These tests pin the fixed contract: the close-failure reporting must never
be able to raise, and the teardown loop must reach ``db`` even when every
log write on the way fails — the laptop topology (numpy vector, sqlite
graph/queue) so the chain the real doctor exercised is the one under test.
"""

from __future__ import annotations

from contextlib import suppress
from pathlib import Path

import pytest

from paa.config import Settings, reset_settings_cache
from paa.core.types import PermissionMode
from paa.models.echo_provider import EchoProvider
from paa.models.router import EscalatingModelRouter
from paa.observability.logging import configure_logging
from paa.runtime import Runtime


class _DeadStream:
    """The stream after its reader has gone away: every write raises.

    The shape stderr has once the consumer of the CLI's output stops
    reading it (issue #379): the descriptor is still there, but a write
    now fails with EPIPE. ``isatty`` and ``flush`` stay quiet so the
    renderer probing the stream behaves exactly as it would against the
    real descriptor — only the write itself fails.
    """

    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    home = tmp_path / "paa_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PAA_HOME", str(home))
    reset_settings_cache()
    settings = Settings(home=home)
    settings.policy.mode = PermissionMode.AUTO
    settings.sandbox.backend = "subprocess"
    return settings


async def test_close_completes_when_the_output_stream_dies_mid_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dead stream aborts nothing: every component still closes.

    Pre-fix this was the exact #379 mechanism, one layer up from the
    doctor: the vector store's own close logged ``vector.numpy_closed``,
    that write raised on the dead stream, and the ``except`` handler's
    ``log.warning`` raised *again* — so ``close()`` exited with
    ``BrokenPipeError`` before ever reaching ``db``, whose aiosqlite
    worker threads (non-daemon) then hung the process at interpreter
    shutdown. Post-fix the handler cannot raise, the loop runs to the
    end, and the relational substrate is actually released.
    """
    settings = _settings(tmp_path, monkeypatch)
    runtime = await Runtime.build(
        settings,
        model_router=EscalatingModelRouter(EchoProvider()),
        run_recovery=False,
    )
    try:
        # The stream dies at report time — after the build, before the
        # teardown: the doctor is mid-``console.print`` when its harness
        # stops reading. Every later log write, teardown included, fails.
        configure_logging(settings, stream=_DeadStream())
        await runtime.close()  # must complete, not raise
    except BaseException:
        # A regression aborts the teardown before ``db``: release the
        # substrate so the regression fails instead of blocking the runner
        # at ``threading._shutdown`` on the connections it orphaned.
        with suppress(Exception):
            await runtime.db.close()
        raise
    finally:
        reset_settings_cache()
        # Restore the suite's own stderr logging: structlog configuration
        # is process-global, and a dead stream left behind would swallow
        # every later test's log capture.
        configure_logging()

    # The substrate was actually released — the connections whose worker
    # threads are the ones the hung process was blocked on. A ``db`` that
    # never closed is a process that never terminates.
    assert runtime.db._write_conn is None
    assert runtime.db._all_reads == []


async def test_report_close_failure_still_emits_the_warning() -> None:
    """The never-raising reporter is not a silent one: the warning is emitted.

    Pinned at the logger, before any stream is involved: ``capture_logs``
    intercepts the event ``_report_close_failure`` hands to structlog, so a
    genuinely failing component (a dead endpoint, a wedged store) stays
    visible to the operator — only a write to an already-dead stream is
    given up, and that half is the dead-stream test below.
    """
    import structlog

    from paa.runtime import _report_close_failure

    with structlog.testing.capture_logs() as logs:
        _report_close_failure("component", RuntimeError("teardown failed"))

    warnings = [e for e in logs if e["event"] == "runtime.close_error"]
    assert warnings, "the failure is still reported when the stream is live"
    assert warnings[0]["component"] == "component"
    assert "teardown failed" in warnings[0]["error"]


def test_report_close_failure_never_raises_on_a_dead_stream() -> None:
    """The reporter's own write failing is contained, not propagated.

    The unit seam of the mechanism: the helper the teardown loop uses must
    survive the exact condition that broke the loop — a log write whose
    stream is gone. Pre-fix, this is what aborted ``Runtime.close()``
    before ``db``.
    """
    from collections.abc import Iterator
    from contextlib import contextmanager

    from paa.runtime import _report_close_failure

    @contextmanager
    def dead_stream_logging() -> Iterator[None]:
        # The dead stream is installed through the same configuration seam
        # the CLI's logging callback uses, so the failure is raised exactly
        # where the production write is: inside the logger's own ``print``.
        configure_logging(stream=_DeadStream())
        try:
            yield
        finally:
            configure_logging()

    with dead_stream_logging():
        _report_close_failure("component", RuntimeError("teardown failed"))
