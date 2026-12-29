"""The mediated proxy grandchild imports the tree the scorer loaded (#338).

``build_child_env`` refuses ``PYTHONPATH`` in ``spec.env``, so the eval
suite's old seam — forwarding the checkout on the child env — is gone, and
the interpreter's own install cannot be trusted to be this checkout: a
shared venv's editable install points at ONE checkout, so a git-worktree run
(the scorer on ``PYTHONPATH=<worktree>/src``) would score one tree while the
sandboxed proxy grandchild imported another. Every proxy-spawning launcher
therefore names the checkout's ``src`` on the proxy's own command line
(``PROXY_BOOTSTRAP``), the one channel no reserved key governs. These tests
pin both halves of that: the name each launcher gives, and what the
grandchild's interpreter actually resolves under the sandbox's real child
env with it — the assumption the mediated rows rest on, asserted rather than
leaned on.
"""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import pytest

import paa
from paa.evals.tasks import task_set_root
from paa.sandbox.base import RESERVED_CHILD_ENV, SandboxSpec, build_child_env
from tests.evals.conftest import src_dir, src_on_path

#: Every launcher that spawns the run's MCP policy proxy. A launcher added to
#: this set must carry the same two names (``CHECKOUT_SRC``, ``PROXY_BOOTSTRAP``).
PROXY_LAUNCHERS = ("recorded_fake.py", "claude_code.py", "opencode.py")

#: The bootstrap shape, spelled here rather than imported: a launcher that
#: drifts from it (a root appended instead of inserted, a bare ``-c`` import)
#: fails the pin by name instead of by coincidence.
EXPECTED_BOOTSTRAP = (
    f"import sys; sys.path.insert(0, {src_dir()!r}); from paa.cli.main import app; app()"
)


@contextmanager
def _load_launcher(name: str) -> Iterator[ModuleType]:
    """Import a harness launcher as a module, leaving ``sys.path`` as it was.

    The launchers are repository data, not package modules, so they are loaded
    from their path under a private name; the two that import ``paa`` insert
    the checkout's ``src`` on import (that is the mechanism under test), and
    the test process's own path is restored afterwards.
    """
    path = task_set_root() / "harnesses" / name
    spec = importlib.util.spec_from_file_location(f"_proxy_launcher_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    saved_path = list(sys.path)
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path[:] = saved_path


@pytest.mark.parametrize("name", PROXY_LAUNCHERS)
def test_every_proxy_launcher_names_this_checkouts_src(name: str) -> None:
    """``CHECKOUT_SRC`` is this checkout's ``src`` and the bootstrap inserts it.

    The root is derived from the launcher's own location, which
    ``task_set_root()`` anchors to the scorer's ``paa`` — so it is the tree
    the scorer loaded, never whatever the interpreter's install resolves.
    """
    with _load_launcher(name) as launcher:
        assert Path(launcher.CHECKOUT_SRC) == Path(src_dir())
        assert launcher.PROXY_BOOTSTRAP == EXPECTED_BOOTSTRAP
        # Position 0 is the point: the named root must win over the
        # interpreter's own install, which may be another checkout's.
        assert launcher.PROXY_BOOTSTRAP.startswith("import sys; sys.path.insert(0, ")


@pytest.mark.parametrize("name", PROXY_LAUNCHERS)
def test_no_proxy_launcher_carries_the_unrooted_bootstrap_literal(name: str) -> None:
    """The bare ``"from paa.cli.main import app; app()"`` is gone from every launcher.

    That literal is the bootstrap that trusts the interpreter's own install —
    the thing these tests exist to retire — and a venv run would never notice
    its return, because there the install IS this checkout. ``PROXY_BOOTSTRAP``
    is an f-string, so its literal parts start with ``"import sys; ..."`` and
    ``"); from paa..."``; a plain string constant naming the app import is the
    regression, caught by construction rather than by coincidence.
    """
    path = task_set_root() / "harnesses" / name
    tree = ast.parse(path.read_text(encoding="utf-8"))
    unrooted = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("from paa.cli.main import app")
    ]
    assert unrooted == [], f"{name} spawns the proxy without naming a checkout: {unrooted}"


def test_the_grandchild_interpreter_resolves_this_checkout_under_the_child_env(
    tmp_path: Path,
) -> None:
    """Under the sandbox's real child env, the named root lands the scorer's ``paa``.

    The env is ``build_child_env``'s own, built over the suite's ``src_on_path()``
    seam — built from scratch, so it carries no reserved key and in particular
    no ``PYTHONPATH`` (#338) — and the probe is the grandchild's shape: THIS
    interpreter, ``-c``, the root inserted first. The ``paa`` it resolves must
    be the ``paa`` this process scores under, or the mediated rows would
    exercise a tree the scorer never loaded.
    """
    seam = src_on_path()
    assert not {key.upper() for key in seam} & RESERVED_CHILD_ENV, (
        "the suite's child env seam must stay non-reserved: build_child_env "
        "refuses a reserved key at spawn (#338)"
    )
    child_env = build_child_env(
        SandboxSpec(command=("true",), workspace_path=tmp_path, env=seam)
    )
    # Built from scratch: the grandchild's interpreter gets no import path
    # from its environment — the named root on its command line is all it has.
    assert "PYTHONPATH" not in child_env
    with _load_launcher("recorded_fake.py") as launcher:
        root = str(launcher.CHECKOUT_SRC)
    probe = f"import sys; sys.path.insert(0, {root!r}); import paa; print(paa.__file__)"
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=child_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert Path(completed.stdout.strip()).resolve() == Path(paa.__file__).resolve()
