"""Tests for the fail-closed Codex ACP adapter resolver and harness binding (Issue #303)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from paa.acp.codex import (
    CODEX_ACP_BINARY_NAME,
    CODEX_ACP_PINNED_SHA256,
    CODEX_ACP_PINNED_VERSION,
    resolve_codex_acp_command,
    verify_codex_acp_pin,
)
from paa.core.errors import PaaError
from paa.thread.errors import ThreadError
from paa.thread.harness import BindingContext, get_binding


def _write_fake_binary(
    directory: Path,
    content: bytes = b"#!/bin/sh\nexit 0\n",
) -> tuple[Path, str]:
    binary = directory / CODEX_ACP_BINARY_NAME
    binary.write_bytes(content)
    binary.chmod(0o755)
    return binary, hashlib.sha256(content).hexdigest()


def test_pins_are_honestly_unset_by_default() -> None:
    assert CODEX_ACP_PINNED_VERSION is None
    assert CODEX_ACP_PINNED_SHA256 is None


def test_resolve_fails_closed_when_unpinned() -> None:
    with pytest.raises(PaaError, match="CODEX_ACP_UNPINNED"):
        resolve_codex_acp_command()


@pytest.mark.parametrize(
    ("version", "digest"),
    [
        ("1.0.0", None),
        (None, "a" * 64),
        ("   ", "a" * 64),
        ("1.0.0", "   "),
    ],
)
def test_resolve_fails_closed_when_only_version_or_only_digest_given(
    version: str | None,
    digest: str | None,
) -> None:
    with pytest.raises(PaaError, match="CODEX_ACP_UNPINNED"):
        resolve_codex_acp_command(expected_version=version, expected_sha256=digest)


@pytest.mark.parametrize("bad_digest", ["not-hex", "a" * 63, "a" * 65, "g" * 64])
def test_resolve_refuses_malformed_sha256_digest(bad_digest: str) -> None:
    with pytest.raises(PaaError, match="CODEX_ACP_INVALID_DIGEST"):
        resolve_codex_acp_command(expected_version="1.0.0", expected_sha256=bad_digest)


def test_resolve_refuses_missing_binary_when_pinned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(PaaError, match="not on PATH"):
        resolve_codex_acp_command(expected_version="1.0.0", expected_sha256="0" * 64)


def test_resolve_refuses_digest_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_fake_binary(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(PaaError, match="CODEX_ACP_DIGEST_MISMATCH"):
        resolve_codex_acp_command(expected_version="1.0.0", expected_sha256="0" * 64)


def test_resolve_accepts_matching_pin_and_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    binary, digest = _write_fake_binary(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    resolved = resolve_codex_acp_command(
        expected_version="1.2.3",
        expected_sha256=digest.upper(),
    )
    assert resolved == (str(binary),)
    version, verified_digest = verify_codex_acp_pin(
        binary_path=binary,
        expected_version="1.2.3",
        expected_sha256=digest,
    )
    assert version == "1.2.3"
    assert verified_digest == digest


def test_verify_refuses_unreadable_binary_path(tmp_path: Path) -> None:
    with pytest.raises(PaaError, match="CODEX_ACP_BINARY_UNREADABLE"):
        verify_codex_acp_pin(
            binary_path=tmp_path,
            expected_version="1.0.0",
            expected_sha256="a" * 64,
        )


def test_codex_acp_binding_is_unverified_and_fails_closed(tmp_path: Path) -> None:
    binding = get_binding("codex-acp")
    assert binding.verified is False
    assert binding.verified_at is None
    assert binding.evidence_tier_cap == "T1"
    bypass_text = " ".join(binding.known_bypass_paths).lower()
    assert "unpinned" in bypass_text or "unverified" in bypass_text
    assert "readtextfile" in bypass_text

    with pytest.raises(ThreadError, match="HARNESS_FACTS_UNVERIFIED"):
        get_binding("codex-acp", require_verified=True)

    context = BindingContext(
        workspace=tmp_path,
        thread_id="11111111-2222-3333-4444-555555555555",
        segment_id="seg-1",
    )
    with pytest.raises(PaaError, match="CODEX_ACP_UNPINNED"):
        binding.command_for(context)
