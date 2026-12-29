"""The composition root's boot-time guarantees, pinned at the wiring level.

``Runtime.build`` contracts the audit campaign and the PR reviews found once
broken and now fixed live, each pinned here because the component-level
suites cannot see them: the substrate's lifecycle spans the whole
construction (a failed build used to leak the already-connected database),
the creator's drain cap must come from the runtime's *own* Settings (not the
``get_settings()`` singleton), the vault's ``anti_goals.md`` is operator
data whose encoding is nobody's contract but the reader's, and the
orchestrator's delegation thread link (#300) is wired with the engine the
composition root builds — the seam a constructor-injected component test
cannot prove is reached in production.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import paa.runtime as runtime_mod
from paa.config import Settings
from paa.core.errors import StorageError
from paa.runtime import Runtime, _load_anti_goals
from tests.integration.conftest import ScriptedModel


def _boot_settings(home: Path) -> Settings:
    settings = Settings(home=home)
    settings.sandbox.backend = "subprocess"
    return settings


async def test_a_failed_build_closes_the_already_connected_substrate(
    integration_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A boot that dies after ``connect()`` must not orphan the connection.

    Everything between ``db.connect()`` and the ``Runtime`` constructor has
    no object to own the substrate yet: an exception out of that window
    (here, an agent constructor blowing up) used to escape ``build`` with
    the connection open until GC. The build-scoped guard closes it on the
    way out — any ``BaseException`` included — so the probe read after the
    failed build answers "not connected".
    """

    async def exploding_agents(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("agent construction exploded")

    captured: dict[str, Any] = {}
    real_get_database = runtime_mod.get_database

    def capturing_get_database(settings: Settings) -> Any:
        db = real_get_database(settings)
        captured["db"] = db
        return db

    monkeypatch.setattr(runtime_mod, "get_database", capturing_get_database)
    monkeypatch.setattr(runtime_mod, "_build_agents", exploding_agents)

    with pytest.raises(RuntimeError, match="agent construction exploded"):
        await Runtime.build(
            _boot_settings(integration_home),
            model_adapter=ScriptedModel(),
            run_recovery=False,
            enable_optional_backends=False,
        )

    db = captured["db"]
    with pytest.raises(StorageError):
        await db.fetch_value("SELECT 1")


async def test_the_composition_root_forwards_the_runtime_drain_cap(
    integration_home: Path,
) -> None:
    """``MemoryCreator``'s drain cap is the runtime's Settings value, not the
    ``get_settings()`` singleton's.

    The creator resolves an absent kwarg from the process-wide singleton, so
    the composition root must forward the cap explicitly. The stub singleton
    below answers a *different* cap than the runtime's Settings: if the
    forward is dropped, the creator silently starts throttling at the
    singleton's rate and this fails.

    The stub is swapped in and restored by hand (``try``/``finally``), not
    via ``monkeypatch``: ``integration_home`` itself depends on the
    ``monkeypatch`` fixture, so an undo registered there would run only
    *after* the fixture's own ``reset_settings_cache()`` teardown — which
    calls ``get_settings.cache_clear()`` and would find the stub still in
    place.
    """
    import paa.config as config_mod

    settings = _boot_settings(integration_home)
    settings.memory.drain_max_per_second = 7

    class _AlienGlobal:
        memory = SimpleNamespace(drain_max_per_second=999)

    real_get_settings = config_mod.get_settings
    config_mod.get_settings = lambda: _AlienGlobal()
    try:
        from paa.storage.relational.database import Database

        db = Database(settings.storage.sqlite_path)
        creator = runtime_mod._build_memory_creator(settings, db, object())
        assert creator._drain_max_per_second == 7
    finally:
        config_mod.get_settings = real_get_settings


def test_a_legacy_encoded_anti_goals_file_decodes_lossily_not_fatal(
    integration_home: Path,
) -> None:
    """A vault ``anti_goals.md`` in a legacy encoding boots, garbled.

    cp1252 (the default Notepad ANSI code page on the documented Windows 11
    target) encodes é as ``0xE9``; a strict UTF-8 read raised
    ``UnicodeDecodeError`` out of ``_build_agents`` and aborted boot over a
    policy-supplement file. The reader is ``errors="replace"``: the bad
    byte becomes U+FFFD, the line survives, and boot continues.
    """
    settings = _boot_settings(integration_home)
    settings.storage.vault_path.mkdir(parents=True, exist_ok=True)
    (settings.storage.vault_path / "anti_goals.md").write_bytes(
        b"- caf\xe9 never deploys\n"
    )
    goals = _load_anti_goals(settings)
    assert goals == ["caf\ufffd never deploys"]


async def test_the_composition_root_hands_the_orchestrator_a_thread_engine(
    integration_home: Path,
) -> None:
    """The orchestrator's #300 delegation link is wired at the composition root.

    ``ChiefOrchestrator`` takes ``thread_engine`` as an optional seam, and a
    seam no production call site fills is a feature that never runs — the
    first cut of #300 shipped exactly that shape (the engine-level half
    tested, the orchestrator half dead), and no constructor-injected
    component test could see it. This pins the wiring itself: the runtime
    hands the orchestrator a real :class:`ThreadEngine` over the runtime's
    *own* ledger and home — the same two stores the run's rows land in, so
    a delegated external child's ``THREAD_LINKED_TO_TASK`` rows journal
    where the child lifecycle rows already do — with the sandbox the
    runtime's own containment backend resolved to.
    """
    from paa.thread.engine import ThreadEngine

    runtime = await Runtime.build(
        _boot_settings(integration_home),
        model_adapter=ScriptedModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )
    try:
        engine = runtime.orchestrator._thread_engine
        assert isinstance(engine, ThreadEngine)
        assert engine._ledger is runtime.ledger
        assert engine._home == runtime.settings.home
        assert engine._sandbox is runtime.sandbox
    finally:
        await runtime.close()


async def test_runtime_persists_finished_span_and_metrics_with_run_row(
    integration_home: Path,
) -> None:
    """The composition root must persist telemetry after the span is finished."""
    runtime = await Runtime.build(
        _boot_settings(integration_home),
        model_adapter=ScriptedModel(),
        run_recovery=False,
        enable_optional_backends=False,
    )
    try:
        outcome = await runtime.submit_and_run("summarise telemetry wiring")
        runs = await runtime.runs.query_runs(correlation_id=outcome.correlation_id)
        assert len(runs) == 1
        telemetry = runs[0].telemetry
        assert telemetry["schema"] == "paa-run-telemetry/1"
        assert telemetry["scope"] == "run"
        assert telemetry["span"]["duration_ms"] > 0
        assert telemetry["metrics_scope"] == "runtime_process_cumulative"
        assert (
            telemetry["metrics"]["histograms"]["span_duration_ms{span=task.run}"]["count"]
            >= 1
        )
        assert telemetry["resource_usage"]["scope"] == "sandbox_steps"
        assert telemetry["resource_usage"]["availability"] in {
            "measured",
            "not_reported",
            "measurement_unavailable",
        }
        assert runs[0].peak_rss_mb == telemetry["resource_usage"]["peak_rss_mb"]
        assert telemetry["skill_attribution"]["availability"] in {
            "single_skill",
            "multiple_skills",
            "not_reported",
        }
        assert runtime.metrics.get_histogram("span_duration_ms", span="task.run") is not None
    finally:
        await runtime.close()
