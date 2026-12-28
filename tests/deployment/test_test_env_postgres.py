"""``scripts/test-env.sh`` builds, installs, and loads pgvector before claiming it.

``up_postgres`` previously compiled ``pg_trgm`` from PostgreSQL source and then
printed ``pg_trgm + vector present`` without ever downloading, compiling,
installing, or loading ``pgvector`` (Issue #360).

This module locks the PostgreSQL section shape between the documented
``# ---- PostgreSQL`` and ``# ---- Two distinct S3 implementations`` seams (plus
the ``generate_garage_secret`` helper boundary right before S3):

* ``PGVECTOR_VERSION`` is pinned to an explicit semver tag.
* The build block checks for ``vector.control`` (symmetric to ``pg_trgm``),
  downloads the pinned tarball with ``curl -fsSL --retry`` into a ``mktemp -d``
  directory, compiles and installs with ``PG_CONFIG="$PGBIN/pg_config"``, and
  cleans up the temp directory.
* ``psql`` runs with ``ON_ERROR_STOP=1`` to execute both
  ``CREATE EXTENSION IF NOT EXISTS pg_trgm;`` and
  ``CREATE EXTENSION IF NOT EXISTS vector;`` strictly before echoing the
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

    def test_pgvector_version_is_pinned_semver(self) -> None:
        section = _postgres_section()
        match = re.search(r'^PGVECTOR_VERSION="([^"]+)"$', section, re.MULTILINE)
        assert match is not None, "PGVECTOR_VERSION must be pinned in the PostgreSQL section"
        version = match.group(1)
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), (
            f"PGVECTOR_VERSION must be an explicit X.Y.Z release tag, got {version!r}"
        )

    def test_pgvector_build_block_is_guarded_and_uses_pinned_tarball(self) -> None:
        section = _postgres_section()
        assert 'grep -q "^vector.control"' in section
        assert "mktemp -d" in section
        assert "curl -fsSL --retry" in section
        assert (
            "https://github.com/pgvector/pgvector/archive/refs/tags/v${PGVECTOR_VERSION}.tar.gz"
            in section
        )
        assert 'tar -xzf "$pgv_tmp/pgvector.tar.gz" -C "$pgv_tmp"' in section
        assert 'make PG_CONFIG="$PGBIN/pg_config"' in section
        assert 'make PG_CONFIG="$PGBIN/pg_config" install' in section
        assert 'rm -rf "$pgv_tmp"' in section

    def test_extensions_are_created_before_success_banner(self) -> None:
        section = _postgres_section()
        psql_idx = section.index('"$PGBIN/psql"')
        pg_trgm_idx = section.index("CREATE EXTENSION IF NOT EXISTS pg_trgm;")
        vector_idx = section.index("CREATE EXTENSION IF NOT EXISTS vector;")
        banner_idx = section.index("pg_trgm + vector present")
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
