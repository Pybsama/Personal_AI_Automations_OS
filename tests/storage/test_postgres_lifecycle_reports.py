"""The server substrate's lifecycle reports cannot raise; its pool is closed.

Issue #379's hang was fixed on the SQLite substrate: the connect report at
the tail of ``_connect()`` and the close reports were log writes that could
raise on a stream whose reader had gone away, escaping with the connection
pool still open — before the F12 ``try`` in ``Runtime.build`` that would
have closed the substrate on failure. The PostgreSQL substrate has the same
shape, and one more door: ``postgres.connected`` sits at the tail of
``_connect()`` too, and a pool whose ``open(wait=True)`` failed was dropped
without ``close()`` — by the time psycopg_pool raises ``PoolTimeout`` its
``open()`` has already started the pool's worker thread, and a pool that is
never closed keeps it, retrying the connection in the background.

These tests are driver-free on purpose, the same way
``tests/storage/test_errors.py::TestTheServerConnectLock`` is: psycopg and
psycopg_pool are the ``postgres`` extra, and the contract under test — no
report write may escape with the pool open, and a failed open closes what
it started — needs a pool that can be made to fail, not a server. The real
pool's lifecycle against a live server is the ``requires_postgres`` suite's;
what is pinned here is the control flow around it, which is the part that
left the process with a thread it never released.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import pytest

from paa.core.errors import StorageError
from paa.observability.logging import configure_logging
from paa.storage.relational import postgres as postgres_module
from paa.storage.relational.postgres import PostgresDatabase

_UNREACHABLE_DSN = "postgresql://paa:paa@127.0.0.1:1/postgres"


class _DeadStream:
    """The stream after its reader has gone away: every write raises.

    The shape stderr has once the consumer of the CLI's output stops
    reading it: the descriptor is still there, but a write now fails with
    EPIPE. ``isatty`` and ``flush`` stay quiet so the renderer probing the
    stream behaves exactly as it would against the real descriptor.
    """

    def write(self, text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False


def _fake_pool(*, fail_open: bool = False) -> tuple[type, list[Any]]:
    """A stand-in for ``psycopg_pool.AsyncConnectionPool``, and its instances.

    The substrate constructs the pool with ``open=False`` and then calls
    ``open(wait=True)`` itself — the real pool starts its worker thread
    inside that ``open()``, and that is the thread a dropped pool leaks. The
    fake records ``open`` and ``close`` so a test can assert both happened;
    with ``fail_open`` the ``open()`` raises the way a server that never
    answers makes the real one raise ``PoolTimeout``.
    """
    instances: list[Any] = []

    class _FakeAsyncPool:
        def __init__(self, dsn: str, **kwargs: Any) -> None:
            self.dsn = dsn
            self.kwargs = kwargs
            self.opened = False
            self.closed = False
            instances.append(self)

        async def open(self, wait: bool = False) -> None:
            if fail_open:
                raise RuntimeError("server did not answer within 30s")
            self.opened = True

        async def close(self) -> None:
            self.closed = True

    return _FakeAsyncPool, instances


async def test_connect_completes_when_the_report_stream_is_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The connect report's write failing cannot break a connect that worked.

    The server twin of the SQLite connect-report pin: the pool is open, the
    report is the last thing ``_connect()`` does, and its write raises on the
    dead stream. Pre-fix that exception escaped ``connect()`` with the pool
    held — before the F12 ``try`` that would have closed it.
    """
    pool_class, pools = _fake_pool()
    monkeypatch.setattr(postgres_module, "_require_psycopg", lambda: (None, None, pool_class))
    configure_logging(stream=_DeadStream())
    database = PostgresDatabase(_UNREACHABLE_DSN, apply_schema=False)
    try:
        await database.connect()  # must complete, not raise
    except BaseException:
        # The regression escapes ``connect()`` with the pool held: release
        # it, so the regression fails instead of leaving the pool behind.
        with suppress(Exception):
            await database.close()
        raise
    finally:
        # structlog configuration is process-global; restore the suite's.
        configure_logging()

    assert database._pool is not None
    assert len(pools) == 1 and pools[0].opened

    await database.close()
    assert pools[0].closed


async def test_a_pool_whose_open_fails_is_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connect that fails at ``open()`` does not drop the pool it started.

    The real ``open(wait=True)`` raises only after it has started the pool's
    worker thread; dropping the pool without ``close()`` leaves that thread
    retrying the connection for the life of the process. Pre-fix
    ``_connect()`` set ``self._pool = None`` and raised with no ``close()``.
    """
    pool_class, pools = _fake_pool(fail_open=True)
    monkeypatch.setattr(postgres_module, "_require_psycopg", lambda: (None, None, pool_class))
    database = PostgresDatabase(_UNREACHABLE_DSN, apply_schema=False)

    with pytest.raises(StorageError, match="could not connect to postgres"):
        await database.connect()

    assert len(pools) == 1
    assert pools[0].closed, "the pool open() started was dropped without close()"
    assert database._pool is None


async def test_close_completes_when_the_report_stream_is_dead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The close report's write failing cannot turn a close that worked into a raise.

    ``postgres.closed`` is logged after the pool is closed, so nothing leaks
    when it raises — but in ``_connect()``'s own failure path the raise
    replaces the error being handled, and ``Runtime.close()`` then reports
    the ``db`` component as having failed a close that succeeded.
    """
    pool_class, pools = _fake_pool()
    monkeypatch.setattr(postgres_module, "_require_psycopg", lambda: (None, None, pool_class))
    database = PostgresDatabase(_UNREACHABLE_DSN, apply_schema=False)
    await database.connect()

    configure_logging(stream=_DeadStream())
    try:
        await database.close()  # must complete, not raise
    finally:
        configure_logging()

    assert pools[0].closed
    assert database._pool is None
