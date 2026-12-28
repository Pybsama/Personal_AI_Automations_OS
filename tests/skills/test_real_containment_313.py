"""Security tests requiring real containment (NAMESPACE+) for third-party skills (#313)."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest

from paa.chat.extensions import ChatExtensionSurface
from paa.core.errors import PermissionDeniedError
from paa.core.types import EventType, Permission, PermissionMode
from paa.ledger.store import LedgerStore
from paa.marketplace.installer import InstallGate, PackageInstaller
from paa.marketplace.package import PackageManifest, SkillPackage
from paa.sandbox.base import IsolationLevel, Sandbox, SandboxResult, SandboxSpec
from paa.sandbox.subprocess_backend import SubprocessSandbox
from paa.skills.adapters.base import SkillAdapter, SkillResult
from paa.skills.contracts import SkillContract, SkillInvocation
from paa.skills.registry import SkillRegistry
from paa.skills.usa import UnifiedSkillAdapter
from paa.storage.relational.database import Database
from paa.validation.ast_scanner import AstSecurityScanner


class _RecordingSandbox:
    """Fake sandbox with configurable IsolationLevel that records whether run() was invoked."""

    def __init__(self, level: IsolationLevel) -> None:
        self.isolation_level = level
        self.run_called = False

    def python_interpreter(self) -> str:
        return "python3"

    async def healthcheck(self) -> bool:
        return True

    async def run(self, spec: SandboxSpec) -> SandboxResult:
        self.run_called = True
        return SandboxResult(
            exit_code=0,
            stdout=json.dumps({"ok": True}),
            stderr="",
            duration_ms=1,
            isolation_level=self.isolation_level,
        )


class _SpyAdapter(SkillAdapter):
    provider = "claw_hub"

    def __init__(self) -> None:
        self.invoked = False

    async def discover(self) -> list[SkillContract]:
        return []

    async def invoke(
        self,
        contract: SkillContract,
        arguments: dict[str, Any],
        *,
        sandbox: Sandbox | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - the adapter API's own per-call budget
        secret_broker: Any = None,
    ) -> SkillResult:
        self.invoked = True
        return SkillResult(ok=True, output={"ok": True})


def _sample_package() -> SkillPackage:
    files = {"main.py": b'import json\nprint(json.dumps({"ok": True}))\n'}
    manifest = PackageManifest(
        package_name="untrusted_probe",
        version="1.0.0",
        kind="skill",
        publisher="test-pub",
        description="Test third-party skill",
        entrypoints=["main.py"],
        required_permissions=[Permission.SANDBOX_RUN.value],
        content_hash=SkillPackage.hash_files(files),
    )
    return SkillPackage(manifest=manifest, files=files)


def _sample_contract(provider: str = "claw_hub") -> SkillContract:
    return SkillContract(
        skill_name="untrusted_probe",
        version="1.0.0",
        provider=provider,
        description="Third-party test skill",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
        required_permissions=(Permission.SANDBOX_RUN.value,),
        invocation=SkillInvocation(kind="python_entrypoint", target="main.py"),
        risk_profile=0.2,
    )


@pytest.mark.asyncio
async def test_installer_refuses_process_isolation_before_spawning(db: Database) -> None:
    sandbox = _RecordingSandbox(IsolationLevel.PROCESS)
    installer = PackageInstaller(
        db,
        scanner=AstSecurityScanner(),
        sandbox=sandbox,
        allow_unverified=True,
    )
    report = await installer.install(_sample_package(), mode=PermissionMode.ASK)
    assert not report.installed
    assert report.refused_at == InstallGate.SMOKE_TEST
    assert "REAL_CONTAINMENT_REQUIRED" in (report.reason or "")
    assert sandbox.run_called is False


@pytest.mark.asyncio
async def test_installer_allows_namespace_containment_by_default(db: Database) -> None:
    sandbox = _RecordingSandbox(IsolationLevel.NAMESPACE)
    installer = PackageInstaller(
        db,
        scanner=AstSecurityScanner(),
        sandbox=sandbox,
        allow_unverified=True,
    )
    report = await installer.install(_sample_package(), mode=PermissionMode.ASK)
    assert report.installed, report.reason
    assert sandbox.run_called is True


@pytest.mark.asyncio
async def test_usa_refuses_process_isolation_before_adapter_invoke(db: Database) -> None:
    registry = SkillRegistry(db)
    await registry.register(_sample_contract("claw_hub"))
    adapter = _SpyAdapter()
    usa = UnifiedSkillAdapter(registry, [adapter])

    with pytest.raises(PermissionDeniedError, match="REAL_CONTAINMENT_REQUIRED"):
        await usa.dispatch(
            "untrusted_probe",
            {},
            mode=PermissionMode.ASK,
            sandbox=SubprocessSandbox(),
        )
    assert adapter.invoked is False


@pytest.mark.asyncio
async def test_usa_allows_namespace_and_explicit_weak_opt_in(db: Database) -> None:
    registry = SkillRegistry(db)
    await registry.register(_sample_contract("claw_hub"))
    adapter = _SpyAdapter()
    usa = UnifiedSkillAdapter(registry, [adapter])

    res = await usa.dispatch(
        "untrusted_probe",
        {},
        mode=PermissionMode.ASK,
        sandbox=_RecordingSandbox(IsolationLevel.NAMESPACE),
    )
    assert res.ok is True
    assert adapter.invoked is True

    adapter.invoked = False
    res2 = await usa.dispatch(
        "untrusted_probe",
        {},
        mode=PermissionMode.ASK,
        sandbox=SubprocessSandbox(),
        allow_weak_isolation=True,
    )
    assert res2.ok is True
    assert adapter.invoked is True


@pytest.mark.asyncio
async def test_chat_extensions_refuses_process_dispatch_and_journals_denial(
    ledger: LedgerStore, db: Database, tmp_path: Path
) -> None:
    registry = SkillRegistry(db)
    await registry.register(_sample_contract("claw_hub"))
    surface = ChatExtensionSurface(
        ledger=ledger,
        db=db,
        home=tmp_path,
        sandbox=SubprocessSandbox(),
        scanner=AstSecurityScanner(),
        permission_mode=PermissionMode.ASK,
    )
    with pytest.raises(PermissionDeniedError, match="REAL_CONTAINMENT_REQUIRED"):
        await surface.dispatch_skill("untrusted_probe", {}, session_id=uuid.uuid4())

    events = await ledger.events_after(0)
    denied = [e for e in events if e.event_type is EventType.TOOL_CALL_DENIED]
    assert any("REAL_CONTAINMENT_REQUIRED" in str(e.payload) for e in denied)
