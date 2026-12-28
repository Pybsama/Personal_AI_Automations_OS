"""Unit tests for derived ACP handshake timeouts (Issue #420).

Verifies that both ``src/paa/cli/acp.py`` and
``src/paa/pipelines/acp_client.py`` pass the timeout derived from the
caller's turn budget via :func:`paa.acp.client.handshake_timeout_for` to
``initialize()`` and ``new_session()`` instead of leaving them at the
standalone 10.0s library default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

import paa.acp.client as acp_client_mod
import paa.cli.acp as cli_acp_mod
import paa.runtime as runtime_mod
import paa.sandbox as sandbox_mod
from paa.acp.client import _DEFAULT_TIMEOUT, handshake_timeout_for
from paa.pipelines.acp_client import AcpExchangeFacade


class _RecordingAcpClient:
    """Minimal AcpClient double that records timeout arguments."""

    instances: ClassVar[list[_RecordingAcpClient]] = []

    def __init__(self, command: Any, *, policy: Any, ledger: Any = None) -> None:
        self.command = command
        self.policy = policy
        self.ledger = ledger
        self.init_timeout: float | None = None
        self.new_session_timeout: float | None = None
        self.prompt_timeout: float | None = None
        self.agent_capabilities: dict[str, Any] = {}
        self.closed = False
        self.__class__.instances.append(self)

    async def start(self, sandbox: Any, **kwargs: Any) -> None:
        return None

    async def initialize(self, *, timeout_seconds: float = _DEFAULT_TIMEOUT) -> dict[str, Any]:
        self.init_timeout = timeout_seconds
        return {"protocolVersion": 1}

    async def new_session(self, *, timeout_seconds: float = _DEFAULT_TIMEOUT) -> str:
        self.new_session_timeout = timeout_seconds
        return "sess-1"

    async def prompt(
        self,
        session_id: str,
        text: str,
        *,
        on_update: Any = None,
        timeout_seconds: float = 120.0,
    ) -> str:
        self.prompt_timeout = timeout_seconds
        return "end_turn"

    async def close(self) -> None:
        self.closed = True
        return None


class _FakeRuntime:
    def __init__(self) -> None:
        self.ledger = None
        self.closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("turn_timeout", "expected"),
    [
        (120.0, 30.0),
        (45.0, 30.0),
        (30.0, 30.0),
        (15.0, 15.0),
        (6.0, 6.0),
    ],
)
def test_handshake_timeout_for_caps_at_30s(turn_timeout: float, expected: float) -> None:
    assert handshake_timeout_for(turn_timeout) == expected


@pytest.mark.parametrize(
    ("timeout_s", "expected_handshake"),
    [
        (120.0, 30.0),
        (6.0, 6.0),
    ],
)
def test_cli_acp_client_passes_derived_handshake_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    timeout_s: float,
    expected_handshake: float,
) -> None:
    _RecordingAcpClient.instances.clear()
    fake_rt = _FakeRuntime()
    monkeypatch.setattr(acp_client_mod, "AcpClient", _RecordingAcpClient)
    monkeypatch.setattr(sandbox_mod, "get_sandbox", AsyncMock(return_value=object()))
    monkeypatch.setattr(runtime_mod.Runtime, "build", AsyncMock(return_value=fake_rt))

    runner = CliRunner()
    result = runner.invoke(
        cli_acp_mod.app,
        [
            "client",
            "--workspace",
            str(tmp_path),
            "--prompt",
            "hello",
            "--timeout",
            str(timeout_s),
            "--",
            "fake-agent",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(_RecordingAcpClient.instances) == 1
    recorded = _RecordingAcpClient.instances[0]
    assert recorded.init_timeout == expected_handshake
    assert recorded.new_session_timeout == expected_handshake
    assert recorded.prompt_timeout == timeout_s
    assert recorded.closed is True
    assert fake_rt.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout_s", "expected_handshake"),
    [
        (120, 30.0),
        (7, 7.0),
    ],
)
async def test_pipeline_acp_client_passes_derived_handshake_timeout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    timeout_s: int,
    expected_handshake: float,
) -> None:
    import uuid

    _RecordingAcpClient.instances.clear()
    monkeypatch.setattr(acp_client_mod, "AcpClient", _RecordingAcpClient)

    journal = AsyncMock()
    journal.run_id = uuid.uuid4()
    facade = AcpExchangeFacade(
        sandbox=AsyncMock(),
        journal=journal,
        workspace=tmp_path,
    )
    outcome = await facade._drive(
        ["fake-agent"],
        prompt="hello",
        on_update=None,
        timeout_s=timeout_s,
        memory_mb=256,
    )

    assert outcome.stop_reason == "end_turn"
    assert len(_RecordingAcpClient.instances) == 1
    recorded = _RecordingAcpClient.instances[0]
    assert recorded.init_timeout == expected_handshake
    assert recorded.new_session_timeout == expected_handshake
    assert recorded.prompt_timeout == float(timeout_s)
    assert recorded.closed is True
