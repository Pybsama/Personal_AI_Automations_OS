"""Fail-closed Codex ACP adapter resolver with explicit version & SHA-256 pinning.

Issue #303 tracks moving Codex from one-shot ``codex exec`` (the verified
``codex`` T1 fallback binding) to an ACP bridge (candidates noted in the issue:
``@agentclientprotocol/codex-acp`` and ``github.com/savid/acp-go-codex``).

Per ADR-0060 §5, PAA MUST NOT fabricate unverified third-party package versions
or binary digests. Until an operator or CI job verifies a specific release
against the live registry and binary, :data:`CODEX_ACP_PINNED_VERSION` and
:data:`CODEX_ACP_PINNED_SHA256` remain ``None`` and
:func:`resolve_codex_acp_command` fails closed with ``CODEX_ACP_UNPINNED``.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import shutil
from pathlib import Path
from typing import Final

from paa.core.errors import PaaError

__all__ = [
    "CODEX_ACP_BINARY_NAME",
    "CODEX_ACP_PINNED_SHA256",
    "CODEX_ACP_PINNED_VERSION",
    "resolve_codex_acp_command",
    "verify_codex_acp_pin",
]

CODEX_ACP_BINARY_NAME: Final = "codex-acp"

#: Verified adapter version pin. Intentionally ``None`` until a specific
#: release is verified against the live registry and installed binary (ADR-0060 §5).
CODEX_ACP_PINNED_VERSION: Final[str | None] = None

#: Verified lowercase hex SHA-256 digest of the adapter binary. Intentionally
#: ``None`` until a release binary is verified (ADR-0060 §5).
CODEX_ACP_PINNED_SHA256: Final[str | None] = None

_SHA256_HEX_RE: Final = re.compile(r"[0-9a-f]{64}\Z")
_HASH_CHUNK_BYTES: Final = 65536


def _normalize_sha256(digest: str) -> str:
    """Validate and lowercase a 64-character hexadecimal SHA-256 digest."""
    normalized = digest.strip().lower()
    if _SHA256_HEX_RE.fullmatch(normalized) is None:
        raise PaaError(
            "CODEX_ACP_INVALID_DIGEST: expected_sha256 must be a 64-character hex SHA-256 digest",
            expected_sha256=digest[:80],
        )
    return normalized


def _require_pins(
    *, expected_version: str | None, expected_sha256: str | None
) -> tuple[str, str]:
    """Return validated ``(version, normalized_sha256)`` or fail closed."""
    raw_version = (
        expected_version if expected_version is not None else CODEX_ACP_PINNED_VERSION
    )
    raw_sha256 = (
        expected_sha256 if expected_sha256 is not None else CODEX_ACP_PINNED_SHA256
    )
    if not raw_version or not raw_version.strip() or not raw_sha256 or not raw_sha256.strip():
        raise PaaError(
            "CODEX_ACP_UNPINNED: codex-acp adapter has no verified version and SHA-256 digest "
            "pin (ADR-0060 §5) — refusing to launch; use the 'codex' exec fallback instead",
            expected_version=raw_version,
            expected_sha256=raw_sha256,
        )
    return raw_version.strip(), _normalize_sha256(raw_sha256)


def _sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest of ``path`` in bounded chunks."""
    hasher = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_HASH_CHUNK_BYTES):
                hasher.update(chunk)
    except OSError as exc:
        raise PaaError(
            "CODEX_ACP_BINARY_UNREADABLE: could not read codex-acp binary for digest verification",
            binary=str(path),
            error_type=type(exc).__name__,
        ) from exc
    return hasher.hexdigest()


def _verify_binary_digest(
    *,
    binary_path: Path,
    pinned_version: str,
    normalized_expected: str,
) -> tuple[str, str]:
    """Compare ``binary_path``'s SHA-256 digest against an already-validated pin."""
    observed = _sha256_file(binary_path)
    if not hmac.compare_digest(observed, normalized_expected):
        raise PaaError(
            "CODEX_ACP_DIGEST_MISMATCH: installed codex-acp binary does not match pinned SHA-256",
            binary=str(binary_path),
            expected_version=pinned_version,
            expected=normalized_expected,
            observed=observed,
        )
    return pinned_version, observed


def verify_codex_acp_pin(
    *,
    binary_path: Path,
    expected_version: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[str, str]:
    """Verify ``binary_path`` matches the pinned version declaration and SHA-256 digest."""
    pinned_version, normalized_expected = _require_pins(
        expected_version=expected_version,
        expected_sha256=expected_sha256,
    )
    return _verify_binary_digest(
        binary_path=binary_path,
        pinned_version=pinned_version,
        normalized_expected=normalized_expected,
    )


def resolve_codex_acp_command(
    binary_name: str = CODEX_ACP_BINARY_NAME,
    *,
    expected_version: str | None = None,
    expected_sha256: str | None = None,
) -> tuple[str, ...]:
    """Resolve ``codex-acp`` only when pinned to an exact version and matching SHA-256 digest.

    Fails closed when either pin is unset, when the digest is malformed, when
    the binary is absent from ``PATH``, or when the binary's SHA-256 digest
    does not match the pin. Callers run any runtime version probe inside a
    sandbox via ``HarnessBinding.verify_installed_version``.
    """
    pinned_version, normalized_expected = _require_pins(
        expected_version=expected_version,
        expected_sha256=expected_sha256,
    )
    binary = shutil.which(binary_name)
    if binary is None:
        raise PaaError(
            "codex-acp adapter binary is not on PATH; install the verified build or use "
            "the 'codex' exec fallback",
            binary=binary_name,
            expected_version=pinned_version,
        )
    _verify_binary_digest(
        binary_path=Path(binary),
        pinned_version=pinned_version,
        normalized_expected=normalized_expected,
    )
    return (binary,)
