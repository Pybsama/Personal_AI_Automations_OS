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
  leaves a ``Runtime.build`` that still releases the substrate: every
  connection the build opened is closed, which is the observable whose
  absence was the hang.

Every test that can regress by orphaning the pool releases the pool itself
on failure, so a regression *fails* instead of blocking the pytest runner
at ``threading._shutdown``.
"""

from __future__ import annotations

import sys
from contextlib import suppress
from pathlib import Path
from typing import Any

import pytest

import paa.storage.relational.database as database_module
from paa.config import Settings, reset_settings_cache
from paa.core.types import PermissionMode
from paa.observability.logging import configure_logging
from paa.runtime import Runtime
from paa.storage.relational.database import Database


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
        return sys.stderr.write(text)

    def flush(self) -> None:
        if self.dead:
            raise BrokenPipeError(32, "Broken pipe")
        return sys.stderr.flush()

    def isatty(self) -> bool:
        return False


async def _is_closed(conn: Any) -> bool:
    """Whether aiosqlite refuses further work on the connection: its closed state.

    aiosqlite phrases the refusal two ways depending on which guard fires
    first; both mean closed.
    """
    try:
        cursor = await conn.execute("SELECT 1")
    except ValueError:
        return True
    await cursor.close()
    return False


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
            if "database.connected" in text:
                self.dead = True
            if self.dead:
                raise BrokenPipeError(32, "Broken pipe")
            return sys.stderr.write(text)

        def flush(self) -> None:
            if self.dead:
                raise BrokenPipeError(32, "Broken pipe")
            return sys.stderr.flush()

        def isatty(self) -> bool:
            return False

    configure_logging(stream=_DiesAtConnected())
    database = Database(tmp_path / "paa.db")
    try:
        await database.connect()  # must complete, not raise
    except BaseException:
        # The regression escapes ``connect()`` with the pool held: release
        # it, so the regression fails instead of blocking the runner at
        # ``threading._shutdown``.
        with suppress(Exception):
            await database.close()
        raise
    finally:
        # Restore the suite's own stderr logging: structlog configuration
        # is process-global, and a dead stream left behind would swallow
        # every later test's log capture.
        configure_logging()

    try:
        assert database._write_conn is not None
        assert len(database._all_reads) == database._read_pool_size
        # The pool the connect opened is still releasable — the property whose
        # loss (an exception escaping with the pool held) was the hang.
        await database.close()
    finally:
        # An assertion above failing must not orphan the pool either
        # (``Database.close`` is idempotent, so the double close is free).
        with suppress(Exception):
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
    condition, and only for the ``database.connected`` event (the report;
    every other log line reaches the real stream).
    """
    real_log = database_module.log

    class _RaisingConnectedLog:
        """A logger whose ``database.connected`` write meets a dead stream."""

        def info(self, event: object, *args: object, **kwargs: object) -> None:
            if event == "database.connected":
                raise BrokenPipeError(32, "Broken pipe")
            real_log.info(event, *args, **kwargs)

    monkeypatch.setattr(database_module, "log", _RaisingConnectedLog())
    database = Database(tmp_path / "paa.db")
    try:
        await database.connect()  # the raising write must not escape
    except BaseException:
        with suppress(Exception):
            await database.close()
        raise

    try:
        assert database._write_conn is not None
        assert len(database._all_reads) == database._read_pool_size
        await database.close()
    finally:
        with suppress(Exception):
            await database.close()
    assert database._write_conn is None
    assert database._all_reads == []


async def test_build_closes_its_connections_when_the_stream_dies_mid_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mid-connect window: dead between schema-applied and connected.

    The stream is alive through ``database.schema_applied`` and dies as the
    first reader opens — the review's reproduced scenario, and the exact
    moment it dies is asserted, not assumed: the trigger this test first
    shipped with counted *every* ``_open`` and armed on "first reader" as
    ``readonly and count == 1``, which cannot fire (the write connection is
    always opened first), so the stream never died and the test passed on
    the unfixed code.

    Pre-fix the ``database.connected`` write then raised EPIPE out of
    ``connect()`` (outside every cleanup block, before F12) with the write
    connection and every reader still open. Post-fix the connect report is
    contained — the build may complete (the report is dropped on the dead
    stream) or a later unguarded write may refuse inside F12 — and either
    way every connection the build opened is closed.

    The observable is the connections themselves, *held* by the spy below —
    not a count of live threads. An orphaned aiosqlite connection is stopped
    by its own ``__del__`` the moment the last reference to it drops, and the
    traceback that held the orphan drops as soon as the exception is
    handled, so a thread count taken after the fact is blind to the orphan.
    Holding the connections keeps them, and their worker threads, alive
    until the assertion; the ``finally`` then closes whatever a regression
    left open, so a regression fails instead of hanging the runner.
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

    original_open = database_module.Database._open
    opened: list[Any] = []
    readers = 0

    async def dying_open(self: Database, *, readonly: bool) -> object:
        nonlocal readers
        conn = await original_open(self, readonly=readonly)
        # Held for the whole test (see the docstring: an orphan is stopped
        # by its own ``__del__`` once nothing references it).
        opened.append(conn)
        if readonly:
            readers += 1
            if readers == 1:
                # The first reader is opening: the schema is applied, the
                # connect is not finished — the harness stops reading here.
                stream.dead = True
        return conn

    monkeypatch.setattr(database_module.Database, "_open", dying_open)
    runtime: Runtime | None = None
    # Taken while the connections are still held (see the docstring), then
    # whatever a regression left open is released in the same ``finally``:
    # the orphaned pool has nobody left to close it, and the failure must be
    # a failure, not a hung runner.
    left_open: list[Any] = []
    try:
        runtime = await Runtime.build(settings, run_recovery=False)
    except BrokenPipeError:
        # A later unguarded write met the dead stream inside F12: acceptable
        # — the connect report itself was contained, and the build's own
        # failure path closes what it opened (asserted below, not assumed).
        runtime = None
    finally:
        if runtime is not None:
            await runtime.close()
        for conn in opened:
            if not await _is_closed(conn):
                left_open.append(conn)
                with suppress(Exception):
                    await conn.close()
        monkeypatch.setattr(database_module.Database, "_open", original_open)
        reset_settings_cache()
        # Restore the suite's own stderr logging (process-global).
        configure_logging()

    # The window was really entered: the write connection and at least the
    # first reader were open when the stream died.
    assert stream.dead, "the stream never died: the window was not exercised"
    assert len(opened) >= 2

    # The observable whose absence was the hang: every connection the build
    # opened was closed before this test released anything — a closed
    # aiosqlite connection's worker thread stops with it, so none survived
    # the build.
    assert left_open == [], (
        f"{len(left_open)} of {len(opened)} connections the build opened "
        "were never closed"
    )
