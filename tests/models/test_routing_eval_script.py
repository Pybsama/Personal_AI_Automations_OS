"""Regression tests for scripts/routing_eval.py exit-code contract (#354)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "routing_eval.py"


def _load_routing_eval() -> ModuleType:
    spec = importlib.util.spec_from_file_location("routing_eval_under_test", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sample_row(*, match: bool) -> dict[str, object]:
    return {
        "task_id": "simple-local-01",
        "category": "simple_local",
        "modality": "simple",
        "permission_mode": "ask",
        "force_escalate": False,
        "expected": "local",
        "actual": "local" if match else "frontier",
        "match": match,
        "detail": "" if match else "unexpected escalation",
    }


def test_main_returns_zero_when_all_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    routing_eval = _load_routing_eval()
    md_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"

    async def fake_run() -> tuple[int, list[dict[str, object]]]:
        return 1, [_sample_row(match=True)]

    monkeypatch.setattr(routing_eval, "REPORT_MD", str(md_path))
    monkeypatch.setattr(routing_eval, "REPORT_JSON", str(json_path))
    monkeypatch.setattr(routing_eval, "_run", fake_run)

    assert routing_eval.main() == 0
    assert md_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["matches"] == 1
    assert payload["total"] == 1


def test_main_returns_one_when_any_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    routing_eval = _load_routing_eval()
    md_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"

    async def fake_run() -> tuple[int, list[dict[str, object]]]:
        return 1, [_sample_row(match=True), _sample_row(match=False)]

    monkeypatch.setattr(routing_eval, "REPORT_MD", str(md_path))
    monkeypatch.setattr(routing_eval, "REPORT_JSON", str(json_path))
    monkeypatch.setattr(routing_eval, "_run", fake_run)

    assert routing_eval.main() == 1
    out = capsys.readouterr().out
    assert "MISMATCH simple-local-01" in out
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["matches"] == 1
    assert payload["total"] == 2
