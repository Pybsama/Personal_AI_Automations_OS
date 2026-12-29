"""Guard against hardcoded developer checkout paths in agent-ops scripts."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_PREFIX = "/home/z/my-project"
SCRIPTS = (
    "scripts/acp_live_smoke.py",
    "scripts/harness_conformance_report.py",
    "scripts/routing_corpus_eval.py",
    "scripts/routing_eval.py",
    "scripts/routing_corpus_gen.py",
    "scripts/record_demo.py",
)


@pytest.mark.parametrize("rel_path", SCRIPTS)
def test_script_has_no_hardcoded_checkout_path(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    text = path.read_text(encoding="utf-8")
    assert FORBIDDEN_PREFIX not in text, (
        f"{rel_path} must derive the repository root from __file__, "
        f"not hardcode {FORBIDDEN_PREFIX!r}"
    )
    assert "Path(__file__).resolve().parents[1]" in text, (
        f"{rel_path} must resolve REPO via Path(__file__).resolve().parents[1]"
    )


def test_record_demo_out_flag_defaults_under_repo_and_accepts_override(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts/record_demo.py"
    spec = importlib.util.spec_from_file_location("record_demo_under_test", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.REPO == REPO_ROOT
    default_args = module._parse_args([])
    assert default_args.out == REPO_ROOT / "download"

    override_args = module._parse_args(["--out", str(tmp_path)])
    assert override_args.out == tmp_path
