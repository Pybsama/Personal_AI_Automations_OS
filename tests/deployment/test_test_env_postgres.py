"""``scripts/test-env.sh`` builds, installs, and loads pgvector before claiming it.

``up_postgres`` previously compiled ``pg_trgm`` from PostgreSQL source and then
printed ``pg_trgm + vector present`` without ever downloading, compiling,
installing, or loading ``pgvector`` (Issue #360).

This module locks the PostgreSQL section shape between the documented
``# ---- PostgreSQL`` and ``generate_garage_secret()`` boundaries:

* ``PGVECTOR_VERSION`` is pinned to an explicit semver tag and
  ``PGVECTOR_SHA256`` is pinned to a 64-character lowercase hex digest.
* The build block checks ``[ ! -f "$PGBIN/../share/postgresql/extension/vector.control" ]``,
  runs inside a subshell with ``trap 'rm -rf "$pgv_tmp"' EXIT``, downloads the
  pinned tarball with ``curl -fsSL --retry`` into a ``mktemp -d`` directory,
  verifies the tarball with ``sha256sum -c -``, and compiles/installs with
  ``PG_CONFIG="$PGBIN/pg_config"``.
* The pgvector build block precedes ``"$PGBIN/psql"``, and ``psql`` runs with
  ``ON_ERROR_STOP=1`` to execute both ``CREATE EXTENSION IF NOT EXISTS pg_trgm;``
  and ``CREATE EXTENSION IF NOT EXISTS vector;`` strictly before echoing the
  ``pg_trgm + vector present`` status line.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "test-env.sh"


def _postgres_section() -> str:
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("# ---- PostgreSQL")
    end = text.index("generate_garage_secret()")
    return text[start:end]


class TestPostgresPgvectorShape:
    """``up_postgres`` builds/installs pgvector and loads both extensions."""

    def test_pgvector_version_and_sha256_are_pinned(self) -> None:
        section = _postgres_section()
        ver_match = re.search(r'^PGVECTOR_VERSION="([^"]+)"$', section, re.MULTILINE)
        assert ver_match is not None, "PGVECTOR_VERSION must be pinned in the PostgreSQL section"
        version = ver_match.group(1)
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), (
            f"PGVECTOR_VERSION must be an explicit X.Y.Z release tag, got {version!r}"
        )

        sha_match = re.search(r'^PGVECTOR_SHA256="([^"]+)"$', section, re.MULTILINE)
        assert sha_match is not None, "PGVECTOR_SHA256 must be pinned in the PostgreSQL section"
        digest = sha_match.group(1)
        assert re.fullmatch(r"[0-9a-f]{64}", digest), (
            f"PGVECTOR_SHA256 must be a 64-hex SHA-256 digest, got {digest!r}"
        )

    def test_pgvector_build_block_verifies_checksum_and_cleans_up_on_exit(self) -> None:
        section = _postgres_section()
        guard = '[ ! -f "$PGBIN/../share/postgresql/extension/vector.control" ]'
        assert guard in section
        assert 'grep -q "^vector.control"' not in section

        guard_idx = section.index(guard)
        psql_idx = section.index('"$PGBIN/psql"')
        build_block = section[guard_idx:psql_idx]

        assert re.search(r"\(\s*\n\s*pgv_tmp=\"\$\(mktemp -d ", build_block), (
            "pgvector build must run in a subshell with mktemp -d"
        )
        assert """trap 'rm -rf "$pgv_tmp"' EXIT""" in build_block
        assert "curl -fsSL --retry" in build_block
        assert (
            "https://github.com/pgvector/pgvector/archive/refs/tags/v${PGVECTOR_VERSION}.tar.gz"
            in build_block
        )
        sha_check = 'echo "${PGVECTOR_SHA256}  $pgv_tmp/pgvector.tar.gz" | sha256sum -c -'
        extract = 'tar -xzf "$pgv_tmp/pgvector.tar.gz" -C "$pgv_tmp"'
        assert sha_check in build_block
        assert extract in build_block
        assert build_block.index(sha_check) < build_block.index(extract)
        assert 'make PG_CONFIG="$PGBIN/pg_config"' in build_block
        assert 'make PG_CONFIG="$PGBIN/pg_config" install' in build_block

    def test_build_and_extensions_precede_success_banner(self) -> None:
        section = _postgres_section()
        guard_idx = section.index('[ ! -f "$PGBIN/../share/postgresql/extension/vector.control" ]')
        psql_idx = section.index('"$PGBIN/psql"')
        pg_trgm_idx = section.index("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
        vector_idx = section.index("CREATE EXTENSION IF NOT EXISTS vector;")
        banner_idx = section.index("pg_trgm + vector present")
        assert guard_idx < psql_idx
        assert "ON_ERROR_STOP=1" in section[psql_idx:banner_idx]
        assert psql_idx < pg_trgm_idx < banner_idx
        assert psql_idx < vector_idx < banner_idx

    def test_script_passes_bash_syntax_check(self) -> None:
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
