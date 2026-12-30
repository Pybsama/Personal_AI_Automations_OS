"""OpenCode's native ACP entrypoint, distinct from its one-shot CLI.

The adapter validates the installed binary against the vendor facts recorded
in the thread harness registry, then returns the argv consumed by PAA's
general ACP client. Permission, file-read, session, cancellation and ledger
semantics remain in :mod:`paa.acp.client`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

from paa.core.errors import PaaError
from paa.evals.harnesses import parse_reported_version, version_in_range
from paa.thread.harness import get_binding

__all__ = [
    "OpenCodeBinaryIdentity",
    "fingerprint_binary",
    "resolve_opencode_acp_command",
    "resolve_opencode_acp_target",
    "verify_opencode_binary_identity",
]


@dataclass(frozen=True, slots=True)
class OpenCodeBinaryIdentity:
    """Verified on-disk identity of a probed OpenCode binary (#290)."""

    path: str
    st_dev: int
    st_ino: int
    sha256: str


def fingerprint_binary(path: str) -> OpenCodeBinaryIdentity:
    """Capture ``(realpath, st_dev, st_ino, sha256)`` for an executable file (#290)."""
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
        digest = hashlib.sha256()
        with open(real, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PaaError(
            "OpenCode binary could not be read for identity verification",
            reason="opencode_binary_unreadable",
            error_type=type(exc).__name__,
        ) from exc
    return OpenCodeBinaryIdentity(
        path=real,
        st_dev=st.st_dev,
        st_ino=st.st_ino,
        sha256=digest.hexdigest(),
    )


def verify_opencode_binary_identity(expected: OpenCodeBinaryIdentity) -> None:
    """Refuse if the probed OpenCode binary changed before spawn (#290)."""
    current = fingerprint_binary(expected.path)
    if (
        current.path != expected.path
        or current.st_dev != expected.st_dev
        or current.st_ino != expected.st_ino
        or current.sha256 != expected.sha256
    ):
        raise PaaError(
            "OpenCode binary changed between probe and spawn",
            reason="opencode_binary_changed",
            expected_sha256=expected.sha256,
            actual_sha256=current.sha256,
        )


def _probe_opencode(
    binary_name: str,
    *,
    timeout_seconds: float,
    require_on_disk: bool,
) -> tuple[tuple[str, ...], OpenCodeBinaryIdentity | None]:
    found = shutil.which(binary_name)
    if found is None:
        raise PaaError(
            "OpenCode CLI is not on PATH; install the verified OpenCode build first",
            binary=binary_name,
        )
    # Pin the real absolute file once: the probe checks it and the returned
    # command spawns it. A relative PATH entry or a link would otherwise
    # resolve differently from the scratch cwd the probe runs in (#290).
    binary = os.path.realpath(found)
    identity: OpenCodeBinaryIdentity | None = None
    if require_on_disk or os.path.exists(binary):
        identity = fingerprint_binary(binary)

    binding = get_binding("opencode", require_verified=True)
    with tempfile.TemporaryDirectory(prefix="paa-opencode-probe-") as scratch:
        probe_env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": scratch,
            "XDG_CONFIG_HOME": scratch,
            "TMPDIR": scratch,
            "TEMP": scratch,
            "TMP": scratch,
        }
        for name in ("SYSTEMROOT", "WINDIR", "PATHEXT"):
            if value := os.environ.get(name):
                probe_env[name] = value

        try:
            # The binary is PATH-resolved; argv and flags are fixed, no shell or user input.
            version = subprocess.run(  # noqa: S603
                [binary, "--version"],
                cwd=scratch,
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            output = (version.stdout + "\n" + version.stderr).strip()
            if version.returncode != 0:
                raise PaaError(
                    "OpenCode version probe exited unsuccessfully",
                    exit_code=version.returncode,
                )
            try:
                observed = parse_reported_version(output)
            except ValueError as exc:
                raise PaaError(
                    "installed OpenCode version probe returned no parseable version",
                    version_range=binding.version_range,
                    output_chars=len(output),
                ) from exc
            if not version_in_range(observed, binding.version_range):
                message = (
                    f"installed OpenCode version {observed} is outside the "
                    f"verified ACP adapter range {binding.version_range}; "
                    "install the verified OpenCode build and retry"
                )
                raise PaaError(
                    message,
                    expected=binding.version_range,
                    observed=observed,
                    output_chars=len(output),
                    hint=f"required version range: {binding.version_range}",
                )

            help_result = subprocess.run(  # noqa: S603
                [binary, "acp", "--help"],
                cwd=scratch,
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
            raise PaaError(
                "OpenCode ACP capability probe failed",
                error_type=type(exc).__name__,
            ) from exc

        if help_result.returncode != 0:
            raise PaaError(
                "installed OpenCode does not expose the verified 'acp' subcommand",
                exit_code=help_result.returncode,
            )

    if identity is not None:
        verify_opencode_binary_identity(identity)
    return ((binary, "acp"), identity)


def resolve_opencode_acp_target(
    binary_name: str = "opencode", *, timeout_seconds: float = 5.0
) -> tuple[tuple[str, ...], OpenCodeBinaryIdentity]:
    """Resolve and fingerprint the OpenCode ACP binary fail-closed (#290).

    Requires the resolved binary to exist on disk, captures its
    ``(realpath, st_dev, st_ino, sha256)`` before probing, and re-verifies
    after probing so callers can call :func:`verify_opencode_binary_identity`
    again immediately before spawn.
    """
    command, identity = _probe_opencode(
        binary_name, timeout_seconds=timeout_seconds, require_on_disk=True
    )
    assert identity is not None
    return (command, identity)


def resolve_opencode_acp_command(
    binary_name: str = "opencode", *, timeout_seconds: float = 5.0
) -> tuple[str, ...]:
    """Resolve the installed OpenCode ACP server after checking pinned facts (#290).

    When the resolved binary exists on disk (all real invocations), its
    ``(realpath, st_dev, st_ino, sha256)`` identity is captured before
    probing and re-verified before returning.
    """
    command, _identity = _probe_opencode(
        binary_name, timeout_seconds=timeout_seconds, require_on_disk=False
    )
    return command
