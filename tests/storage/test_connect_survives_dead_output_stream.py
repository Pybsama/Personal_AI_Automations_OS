"""``Database.connect()`` completes when its own report's reader is gone.

The PR that fixed #379's teardown hang left one reachable window on the
*connect* side, same family as the close one: ``Database._connect()``'s
final ``database.connected`` log write executes after the write connection
and all four readers are open, outside both of ``_connect()``'s except
cleanup blocks — and ``Runtime.build`` awaits ``connect()`` before the F12
try that would close the substrate on failure. A black-box verification
harness that stops reading the CLI's output between the
``database.schema_applied`` line and the ``database.connected`` one leaves
that write failing with :class:`BrokenPipeError`, and the exception escaped
``connect()`` with the whole pool still held: five aiosqlite connections
whose worker threads are non-daemon by aiosqlite's own design, so the
interpreter blocked forever in ``threading._shutdown`` — the exact #379
non-termination the issue demands be impossible, reached through a
window none of the PR's tests covered (the process-level suite pins
stdout-dead-at-spawn; the in-process dead-stream suite pins only
post-build teardown).

These tests pin the fixed contract from both ends:

* the *mechanism* — the connect report is routed through the same
  never-raising reporter shape the PR introduced for teardown/close, so a
  log write on a dead stream cannot escape ``_connect()`` with the pool
  still open;
* the *window* — a stream that dies between schema-applied and connected
  (the exact mid-connect moment, manufactured at the reader-open seam)
  leaves a ``Runtime.build`` that still fails cleanly *and* leaves no
  non-daemon worker threads behind, which is the observable whose absence
  was the hang.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from paa.config import Settings, reset_settings_cache
from paa.core.types import PermissionMode
from paa.observability.logging import configure_logging
from paa.runtime import Runtime
from paa.storage.relational.database import Database


class _DeadStream:
    """The stream after its reader has gone away: every write raises.

    The same shape ``tests/runtime/test_close_survives_dead_output_stream.py``
    pins the teardown against: the descriptor is still there, but a write now
    fails with EPIPE. ``isatty`` and ``flush`` stay quiet so the renderer
    probing the stream behaves exactly as it would against the real one.
    """

    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


class _MidConnectDeadStream:
    """stderr that dies between schema-applied and connected.

    Writes pass through until the read pool starts opening, then every
    write raises — the moment the #460 review reproduced: the harness got
    the ``database.schema_applied`` line and stopped reading, so the next
    write (the readers open silently, then ``database.connected``) is the
    one that meets the dead stream.
    """

    def __init__(self) -> None:
        self.dead = False

    def write(self, text: str) -> int:
        if self.dead:
            raise BrokenPipeError(32, "Broken pipe")
        import sys

        return sys.stderr.write(text)

    def flush(self) -> None:
        if self.dead:
            raise BrokenPipeError(32, "Broken pipe")
        import sys

        return sys.stderr.flush()

    def isatty(self) -> bool:
        return False


def _worker_threads() -> list[str]:
    """The non-daemon threads whose survival was the #379 hang.

    aiosqlite's connection workers are unnamed (``Thread-N``); asyncio's
    own default-executor threads (``asyncio_N``) are process-wide, exit
    with the loop's executor shutdown, and were never part of the hang —
    the reviewer's reproduction counted the five *connection* workers.
    """
    return [
        t.name
        for t in threading.enumerate()
        if t is not threading.main_thread()
        and not t.daemon
        and not t.name.startswith("asyncio_")
    ]


async def test_connect_completes_when_the_stream_is_already_dead(
    tmp_path: Path,
) -> None:
    """The connect report's write failing cannot break a connect that worked.

    The unit seam of the mechanism: the whole pool is open, the report is
    the last thing ``_connect()`` does, and its write raises — pre-fix
    that exception escaped ``connect()`` with every connection still held.
    Post-fix the report is made through the never-raising shape, so the
    connect returns normally and the pool is intact *and* closable.

    The stream dies on the ``database.connected`` write itself — the exact
    write the P1 named — with every earlier log (``backend_selected``,
    ``schema_applied``) still landing on the real stderr, so the failure
    arrives only at the report, after both cleanup blocks have finished.
    """
    class _DiesAtConnected:
        """stderr whose first raising write is the ``database.connected`` one."""

        def __init__(self) -> None:
            self.dead = False

        def write(self, text: str) -> int:
            import sys

            if "database.connected" in text:
                self.dead = True
            if self.dead:
                raise BrokenPipeError(32, "Broken pipe")
            return sys.stderr.write(text)

        def flush(self) -> None:
            import sys

            if self.dead:
                raise BrokenPipeError(32, "Broken pipe")
            return sys.stderr.flush()

        def isatty(self) -> bool:
            return False

    configure_logging(stream=_DiesAtConnected())
    try:
        database = Database(tmp_path / "paa.db")
        await database.connect()  # must complete, not raise
    finally:
        # Restore the suite's own stderr logging: structlog configuration
        # is process-global, and a dead stream left behind would swallow
        # every later test's log capture.
        configure_logging()

    assert database._write_conn is not None
    assert len(database._all_reads) == database._read_pool_size

    # The pool the connect opened is still releasable — the property whose
    # loss (an exception escaping with the pool held) was the hang.
    await database.close()
    assert database._write_conn is None
    assert database._all_reads == []


async def test_connect_report_survives_a_raising_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final log cannot raise, whatever the stream does.

    The same pin the PR's close-side tests put on ``_report_close_failure``
    and ``_suppress_close_errors``: the reporter's own write failing is
    contained, never propagated. The failure is manufactured at the
    write seam *inside* the reporter — the ``log.info`` call
    ``_report_connect_success`` itself makes — so the raise happens
    exactly where the production write does, whatever the stream's own
    condition, and only for the ``database.connected`` event (the report
    every other log line reaches the real stream).
    """
    import paa.storage.relational.database as database_module

    real_log = database_module.log

    class _RaisingConnectedLog:
        """A logger whose ``database.connected`` write meets a dead stream."""

        def info(self, event: object, *args: object, **kwargs: object) -> None:
            if event == "database.connected":
                raise BrokenPipeError(32, "Broken pipe")
            real_log.info(event, *args, **kwargs)  # type: ignore[no-any-return]

    monkeypatch.setattr(database_module, "log", _RaisingConnectedLog())
    database = Database(tmp_path / "paa.db")

    await database.connect()  # the raising write must not escape

    assert database._write_conn is not None
    assert len(database._all_reads) == database._read_pool_size
    await database.close()
    assert database._write_conn is None
    assert database._all_reads == []


async def test_build_survives_a_reader_that_dies_mid_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mid-connect window: dead between schema-applied and connected.

    The stream is alive through ``database.schema_applied`` and dies at the
    first reader open — the review's reproduced scenario. Pre-fix the
    ``database.connected`` write then raised EPIPE out of ``connect()``
    (outside every cleanup block, before F12) and left the process hung in
    ``threading._shutdown`` with five non-daemon worker threads. Post-fix
    the connect report is contained — the build may complete (the report
    is dropped on the dead stream) or a later unguarded write may refuse —
    but either way the process is free to exit: no substrate threads
    survive the build. That freedom is the observable whose absence was
    the hang.
    """
    home = tmp_path / "paa_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PAA_HOME", str(home))
    reset_settings_cache()
    settings = Settings(home=home)
    settings.policy.mode = PermissionMode.AUTO
    settings.sandbox.backend = "subprocess"

    stream = _MidConnectDeadStream()
    configure_logging(settings, stream=stream)

    import paa.storage.relational.database as database_module

    opened = {"count": 0}
    original_open = database_module.Database._open

    async def dying_open(self: Database, *, readonly: bool) -> object:
        conn = await original_open(self, readonly=readonly)
        opened["count"] += 1
        if readonly and opened["count"] == 1:
            # The first reader is opening: the schema is applied, the
            # connect is not finished — the harness stops reading here.
            stream.dead = True
        return conn  # type: ignore[no-any-return]

    monkeypatch.setattr(database_module.Database, "_open", dying_open)
    runtime: Runtime | None = None
    try:
        runtime = await Runtime.build(settings, run_recovery=False)
    except BrokenPipeError:
        # A later unguarded write met the dead stream: acceptable — the
        # connect report itself was contained, and the build's own failure
        # path closes what it opened (the no-lingering pin below).
        runtime = None
    finally:
        if runtime is not None:
            await runtime.close()
        monkeypatch.setattr(database_module.Database, "_open", original_open)
        reset_settings_cache()
        # Restore the suite's own stderr logging (process-global).
        configure_logging()

    # The observable whose absence was the hang: no non-daemon worker
    # threads survived the build. Pre-fix this held five aiosqlite
    # ``_connection_worker_thread``s — the interpreter would block on
    # exactly these in ``threading._shutdown``.
    assert _worker_threads() == []
