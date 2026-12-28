"""Runtime.close() releases the sandbox backend (#349)."""

from __future__ import annotations

from pathlib import Path

import pytest

from paa.config import Settings, reset_settings_cache
from paa.core.types import PermissionMode
from paa.runtime import Runtime


def _settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    home = tmp_path / "paa_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PAA_HOME", str(home))
    reset_settings_cache()
    settings = Settings(home=home)
    settings.policy.mode = PermissionMode.AUTO
    settings.sandbox.backend = "subprocess"
    return settings


class _StubModel:
    async def complete_structured(
        self, prompt: str, schema: dict, **kwargs: object
    ) -> dict:
        raise AssertionError("teardown must not reach a model")


async def test_close_awaits_async_sandbox_close_before_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Async ``sandbox.close()`` is awaited and runs before ``db.close()``."""
    settings = _settings(tmp_path, monkeypatch)
    runtime = await Runtime.build(
        settings,
        model_adapter=_StubModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )
    order: list[str] = []

    class _AsyncSandbox:
        async def close(self) -> None:
            order.append("sandbox")

    runtime.sandbox = _AsyncSandbox()
    db_close = runtime.db.close

    async def recording_db_close() -> None:
        order.append("db")
        await db_close()

    monkeypatch.setattr(runtime.db, "close", recording_db_close)
    try:
        await runtime.close()
    finally:
        reset_settings_cache()

    assert order.index("sandbox") < order.index("db")


async def test_close_prefers_aclose_over_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When both ``aclose`` and ``close`` exist, ``aclose`` is used."""
    settings = _settings(tmp_path, monkeypatch)
    runtime = await Runtime.build(
        settings,
        model_adapter=_StubModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )
    calls: list[str] = []

    class _DualSandbox:
        async def aclose(self) -> None:
            calls.append("aclose")

        def close(self) -> None:
            calls.append("close")

    runtime.sandbox = _DualSandbox()
    try:
        await runtime.close()
    finally:
        reset_settings_cache()

    assert calls == ["aclose"]


async def test_close_calls_sync_sandbox_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sync ``sandbox.close()`` is called cleanly during ``Runtime.close()``."""
    settings = _settings(tmp_path, monkeypatch)
    runtime = await Runtime.build(
        settings,
        model_adapter=_StubModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )
    closed = False

    class _SyncSandbox:
        def close(self) -> None:
            nonlocal closed
            closed = True

    runtime.sandbox = _SyncSandbox()
    try:
        await runtime.close()
    finally:
        reset_settings_cache()

    assert closed is True


async def test_close_skips_sandbox_without_close_or_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sandboxes omitting ``close``/``aclose`` (or ``None``) are safely skipped."""
    settings = _settings(tmp_path, monkeypatch)
    runtime = await Runtime.build(
        settings,
        model_adapter=_StubModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )

    class _MinimalSandbox:
        pass

    runtime.sandbox = _MinimalSandbox()
    try:
        await runtime.close()
        runtime.sandbox = None
        await runtime.close()
    finally:
        reset_settings_cache()


async def test_close_still_closes_db_when_sandbox_close_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raising ``sandbox.close()`` is contained and cannot block ``db.close()``."""
    import structlog.testing

    settings = _settings(tmp_path, monkeypatch)
    runtime = await Runtime.build(
        settings,
        model_adapter=_StubModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )
    db_closed = False

    class _RaisingSandbox:
        async def close(self) -> None:
            raise RuntimeError("sandbox teardown exploded")

    runtime.sandbox = _RaisingSandbox()
    db_close = runtime.db.close

    async def recording_db_close() -> None:
        nonlocal db_closed
        db_closed = True
        await db_close()

    monkeypatch.setattr(runtime.db, "close", recording_db_close)
    try:
        with structlog.testing.capture_logs() as captured:
            await runtime.close()
    finally:
        reset_settings_cache()

    assert db_closed is True
    assert any(
        entry.get("event") == "runtime.close_error"
        and entry.get("log_level") == "warning"
        and entry.get("component") == "sandbox"
        for entry in captured
    ), f"expected runtime.close_error warning for sandbox, got {captured}"
