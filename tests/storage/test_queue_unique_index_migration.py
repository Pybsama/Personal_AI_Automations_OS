"""The version-11 migration: ``uq_queue_live_correlation`` on ``queue_messages``.

Builds a v10 database (rewound version log with ``uq_queue_live_correlation``
dropped), then connects through ``Database`` to verify both:
1. A clean v10 database (including terminal duplicates) upgrades cleanly to v11
   and creates the partial unique index.
2. A v10 database with duplicate live (``ready`` / ``claimed``) rows fails
   loudly with an actionable diagnostic naming the offending pair.
"""

from __future__ import annotations

import sqlite3
import uuid
from pathlib import Path

import pytest

from paa.storage.relational.database import Database
from paa.storage.relational.errors import StorageError
from paa.storage.relational.migrations import (
    QUEUE_LIVE_CORRELATION_INDEX,
    SCHEMA_VERSION,
)

_STAMP = "2026-01-01T00:00:00+00:00"


def _raw(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path, isolation_level=None)


def _rewind_to_v10(path: Path) -> None:
    conn = _raw(path)
    try:
        conn.execute(f"DROP INDEX IF EXISTS {QUEUE_LIVE_CORRELATION_INDEX}")
        conn.execute("DELETE FROM schema_migrations WHERE version > 10")
    finally:
        conn.close()


def _insert_row(
    conn: sqlite3.Connection,
    *,
    stream: str,
    correlation_id: str | None,
    status: str,
) -> None:
    conn.execute(
        "INSERT INTO queue_messages ("
        "id, stream, correlation_id, payload, status, visible_after, enqueued_at"
        ") VALUES (?, ?, ?, '{}', ?, ?, ?)",
        (str(uuid.uuid4()), stream, correlation_id, status, _STAMP, _STAMP),
    )


def _index_exists(path: Path, name: str) -> bool:
    conn = _raw(path)
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
            (name,),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


async def test_v10_to_v11_clean_upgrade_creates_index(tmp_path: Path) -> None:
    """Clean v10 rows (including terminal duplicates) migrate cleanly to v11."""
    assert SCHEMA_VERSION == 11
    db_path = tmp_path / "queue_v10_clean.db"

    db = Database(db_path)
    await db.connect()
    await db.close()

    _rewind_to_v10(db_path)
    cid = str(uuid.uuid4())
    conn = _raw(db_path)
    try:
        _insert_row(conn, stream="workers_alloc", correlation_id=cid, status="done")
        _insert_row(conn, stream="workers_alloc", correlation_id=cid, status="dead")
        _insert_row(conn, stream="workers_alloc", correlation_id=cid, status="ready")
    finally:
        conn.close()

    assert not _index_exists(db_path, QUEUE_LIVE_CORRELATION_INDEX)

    migrated = Database(db_path)
    await migrated.connect()
    try:
        assert _index_exists(db_path, QUEUE_LIVE_CORRELATION_INDEX)
        row = await migrated.fetch_one("SELECT MAX(version) AS v FROM schema_migrations")
        assert row is not None
        assert int(row["v"]) == 11
    finally:
        await migrated.close()


async def test_v10_to_v11_duplicate_live_rows_fail_with_diagnostic(tmp_path: Path) -> None:
    """Duplicate live rows fail migration v11 with an actionable error."""
    db_path = tmp_path / "queue_v10_dups.db"

    db = Database(db_path)
    await db.connect()
    await db.close()

    _rewind_to_v10(db_path)
    cid = str(uuid.uuid4())
    conn = _raw(db_path)
    try:
        _insert_row(conn, stream="workers_alloc", correlation_id=cid, status="ready")
        _insert_row(conn, stream="workers_alloc", correlation_id=cid, status="claimed")
    finally:
        conn.close()

    migrated = Database(db_path)
    with pytest.raises(StorageError) as exc_info:
        await migrated.connect()

    detail = str(exc_info.value)
    assert QUEUE_LIVE_CORRELATION_INDEX in detail
    assert "workers_alloc" in detail
    assert cid in detail
    assert "count=2" in detail
    assert "done" in detail and "dead" in detail
    assert not _index_exists(db_path, QUEUE_LIVE_CORRELATION_INDEX)
    await migrated.close()
