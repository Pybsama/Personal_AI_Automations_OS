"""Shared fixtures for the eval suite (C7.4).

The eval harness's integration rows run real children under the real
subprocess sandbox with a real home — the same shape ``tests/recorder``
uses — because the acceptance line is about the evidence boundary, and a
mocked boundary would prove nothing about it. Everything here is
offline: the shipped harnesses are scripted fakes, and the suite pins
that they stay that way.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated PAA_HOME on the subprocess backend.

    The backend is pinned in the environment (not just in the test's
    own objects) because the mediated rows spawn a proxy grandchild
    that builds its own runtime from these very variables — the child
    must land on the same containment the scorer scored under.
    """
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("PAA_HOME", str(h))
    monkeypatch.setenv("PAA_SANDBOX__BACKEND", "subprocess")
    from paa.config import reset_settings_cache

    reset_settings_cache()
    yield h
    reset_settings_cache()


def src_dir() -> str:
    """Return the checkout's ``src/`` directory for direct subprocess tests."""
    import paa

    return str(Path(paa.__file__).resolve().parents[1])


def src_on_path() -> dict[str, str]:
    """The non-reserved child env for eval tests.

    ``build_child_env`` refuses ``PYTHONPATH`` and other ``RESERVED_CHILD_ENV``
    keys at the sandbox boundary (#338); tests run inside the editable venv
    where ``sys.executable`` resolves ``paa`` directly.
    """
    return {"PAA_SANDBOX__BACKEND": "subprocess"}
