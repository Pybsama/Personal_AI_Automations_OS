"""Unit tests for AcpClient.load_session() (ACP session/load, issue #416)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from paa.acp.client import AcpClient
from paa.acp.protocol import INVALID_PARAMS, METHOD_SESSION_LOAD, RESOURCE_NOT_FOUND, AcpError


def _make_client(workspace: Path | None = None) -> AcpClient:
    client = object.__new__(AcpClient)
    client._workspace = workspace
    return client


async def test_load_session_success_echoed_id_and_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path)
    recorded: dict[str, Any] = {}

    async def fake_call(
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 0.0,
    ) -> dict[str, Any]:
        recorded["method"] = method
        recorded["params"] = params
        recorded["timeout_seconds"] = timeout_seconds
        return {"jsonrpc": "2.0", "id": 1, "result": {"sessionId": "agent-sess-42"}}

    monkeypatch.setattr(client, "call", fake_call)
    servers = [{"name": "docs", "command": "npx", "args": ["docs-mcp"]}]
    loaded = await client.load_session(
        "agent-sess-42",
        tmp_path,
        mcp_servers=servers,
        timeout_seconds=12.5,
    )

    assert loaded == "agent-sess-42"
    assert recorded["method"] == METHOD_SESSION_LOAD
    assert recorded["params"] == {
        "sessionId": "agent-sess-42",
        "cwd": str(tmp_path),
        "mcpServers": servers,
    }
    assert recorded["params"]["mcpServers"] is not servers
    assert recorded["timeout_seconds"] == 12.5


async def test_load_session_accepts_empty_result_and_defaults_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path)
    recorded: dict[str, Any] = {}

    async def fake_call(
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 0.0,
    ) -> dict[str, Any]:
        recorded["params"] = params
        return {"jsonrpc": "2.0", "id": 1, "result": {}}

    monkeypatch.setattr(client, "call", fake_call)
    loaded = await client.load_session("sess-99")

    assert loaded == "sess-99"
    assert recorded["params"] == {
        "sessionId": "sess-99",
        "cwd": str(tmp_path),
        "mcpServers": [],
    }


async def test_load_session_requires_start_when_cwd_omitted() -> None:
    client = _make_client(None)
    with pytest.raises(RuntimeError, match="start\\(\\) before load_session\\(\\)"):
        await client.load_session("sess-1")


@pytest.mark.parametrize("bad_id", ["", None, 123])
async def test_load_session_rejects_missing_or_invalid_session_id(
    tmp_path: Path, bad_id: Any
) -> None:
    client = _make_client(tmp_path)
    with pytest.raises(AcpError) as exc_info:
        await client.load_session(bad_id, tmp_path)
    assert exc_info.value.code == INVALID_PARAMS


@pytest.mark.parametrize("bad_returned_id", ["", 42, {}])
async def test_load_session_rejects_invalid_returned_session_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_returned_id: Any
) -> None:
    client = _make_client(tmp_path)

    async def fake_call(
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 0.0,
    ) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": 1, "result": {"sessionId": bad_returned_id}}

    monkeypatch.setattr(client, "call", fake_call)
    with pytest.raises(AcpError) as exc_info:
        await client.load_session("sess-1", tmp_path)
    assert exc_info.value.code == INVALID_PARAMS


async def test_load_session_propagates_agent_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path)

    async def fake_call(
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": 1,
            "error": {"code": RESOURCE_NOT_FOUND, "message": "unknown session"},
        }

    monkeypatch.setattr(client, "call", fake_call)
    with pytest.raises(AcpError) as exc_info:
        await client.load_session("missing-sess", tmp_path)
    assert exc_info.value.code == RESOURCE_NOT_FOUND
    assert "unknown session" in str(exc_info.value)


async def test_load_session_propagates_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _make_client(tmp_path)

    async def slow_call(
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_seconds: float = 0.0,
    ) -> dict[str, Any]:
        raise TimeoutError(f"ACP request {method!r} timed out after {timeout_seconds}s")

    monkeypatch.setattr(client, "call", slow_call)
    with pytest.raises(TimeoutError, match="session/load"):
        await client.load_session("sess-slow", tmp_path, timeout_seconds=0.05)
