"""``Database.close()`` closes the write connection even when the checkpoint fails.

Issue #379's hang lived one layer up — a teardown aborted by its own logging
left the relational substrate unclosed — but the same never-terminate
failure had a second door here: the WAL checkpoint and the write
connection's ``close()`` shared one ``with _suppress_close_errors()`` block,
so a checkpoint that raised (``database is locked`` against another
process's WAL — contention the busy timeout can genuinely hit) skipped the
``close()`` sitting beside it. A connection whose ``close()`` never ran keeps
its aiosqlite worker thread alive — non-daemon by aiosqlite's own design —
and the interpreter then blocks forever in ``threading._shutdown``, so the
process never terminates even though ``Database.close()`` returned normally
and the write-connection attribute was already set to ``None``.

The observable that separates the two is the aiosqlite connection itself:
a connection that was closed answers any further statement with
``ValueError("Connection closed")``; one that was merely dropped keeps
answering. The tests pin the split: the checkpoint is best-effort and its
failure is contained, while the close is not optional.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paa.core.errors import StorageError
from paa.storage.relational.database import Database


async def test_close_still_closes_the_write_connection_when_the_checkpoint_fails(
    tmp_path: Path,
) -> None:
    """A raising checkpoint cannot leave the write connection open.

    The checkpoint failure is manufactured at the exact seam the real one
    arrives through — :meth:`Database._pragma`, the substrate's own
    statement boundary — so the close path under test is the production
    path, only with the one statement made to fail.
    """
    database = Database(tmp_path / "state" / "paa.db")
    await database.connect()
    write_conn = database._write_conn
    assert write_conn is not None
    original_pragma = database._pragma

    async def failing_checkpoint(conn: object, statement: str) -> None:
        if "wal_checkpoint" in statement:
            raise StorageError(
                "database is locked: another process holds the WAL",
                substrate="sqlite",
            )
        await original_pragma(conn, statement)  # type: ignore[arg-type]

    database._pragma = failing_checkpoint  # type: ignore[method-assign]
    try:
        await database.close()
    finally:
        database._pragma = original_pragma  # type: ignore[method-assign]

    # The connection itself was closed: a closed aiosqlite connection
    # refuses further work — this is the thread-stopped state whose
    # absence was the hang. (aiosqlite phrases the refusal two ways
    # depending on which guard fires first; both mean closed.)
    with pytest.raises(ValueError, match=r"Connection closed|no active connection"):
        await write_conn.execute("SELECT 1")
    assert database._write_conn is None
    assert database._all_reads == []


async def test_close_reports_a_failed_close_of_one_reader_and_continues(
    tmp_path: Path,
) -> None:
    """A reader whose close raises is warned about, not fatal to the rest.

    The suppression contract this module exists to pin: one bad connection
    cannot block the shutdown of the others — the write connection behind
    them is still closed, and the close of the whole object still returns.
    """
    database = Database(tmp_path / "state" / "paa.db")
    await database.connect()
    reader = database._all_reads[0]
    original_close = reader.close

    async def failing_close() -> None:
        raise StorageError("the reader is wedged", substrate="sqlite")

    reader.close = failing_close  # type: ignore[method-assign]
    try:
        await database.close()
    finally:
        # The stub is removed and the reader really closed. An aiosqlite
        # connection nobody closed is stopped only by its own ``__del__``,
        # which warns first — so the test leaked a worker thread and a
        # ResourceWarning, and with that warning promoted to an error the
        # ``__del__`` aborts before ``stop()`` and the thread outlives the
        # run, blocking the runner at ``threading._shutdown``. ``del`` rather
        # than a re-assignment: the stub shadows the class method, and only
        # removing it restores the method exactly.
        del reader.close
        await original_close()

    assert database._all_reads == []
    assert database._write_conn is None
