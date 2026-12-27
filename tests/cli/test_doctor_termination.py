"""The ``paa doctor`` process-level exit contract (issue #379).

The doctor's charter on this file is the one the issue demanded: the command
**terminates**, and it prints its report. Both are process-level properties
— an in-process ``CliRunner`` invocation can never fail on a hang, because
the harness and the command share one lifetime — so these tests drive the
real thing: a child ``python`` running the typer app, spawned with the CI
conditions the issue names (stdin at EOF, no tty anywhere) and watched with
a harness's own bounded wait.

Two contracts are pinned:

* **the happy path** — stdin ``/dev/null``, stdout and stderr plain pipes:
  the doctor finishes, exits 0, and the report is on stdout;
* **the dead-reader path** — the read end of the child's stdout is closed
  before the child ever writes to it, which is what a verification harness
  that has gone away (or a ``| head`` that already exited) leaves behind.
  Every write the report attempts then fails with EPIPE; typer's own EPIPE
  exit answers with status 1, and what these tests pin is that the doctor
  *reaches* that exit — quietly, with its teardown completed. The
  mid-report variant of a dead stream (the one that hung #379: teardown
  aborted before the substrate closed, aiosqlite's non-daemon worker
  threads never stopped, and the process never left
  ``threading._shutdown``) is pinned deterministically in
  ``tests/runtime/test_close_survives_dead_output_stream.py`` — closing a
  live pipe at the exact moment a child is mid-report races the child's
  own write scheduling, so the in-process seam is where the mechanism is
  asserted without a race.

The subprocess is spawned against the ``src`` the test process itself
imported ``paa`` from, so a subprocess cannot silently resolve a different
installation of the package than the one under test.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import paa

_SRC = Path(paa.__file__).resolve().parents[1]
_CHILD = "import sys; sys.argv=['paa','doctor']; from paa.cli.main import app; app()"

# The doctor's own boot is ~1-2 s on a laptop; CI machinery is slower, so
# the wait is generous. It is the *harness's* bound on the wait, not a
# property of the command: what is pinned is that the doctor needs no one
# reading its output to reach an exit.
_DEADLINE = 120.0


def _child_env(home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "HOME": str(home),
            "PAA_HOME": str(home / ".paa"),
            "PAA_MODELS__LOCAL_PROVIDER": "echo",
            "PAA_MODELS__ESCALATION_PROVIDER": "none",
            "PAA_POLICY__MODE": "AUTO",
            "PAA_SANDBOX__BACKEND": "subprocess",
            "COLUMNS": "200",
            "PYTHONPATH": str(_SRC),
        }
    )
    return env


@pytest.mark.slow
class TestTermination:
    def test_terminates_and_prints_the_report_with_stdin_at_eof(
        self, tmp_path: Path
    ) -> None:
        """The issue's own pre-flight: run it, get the report, get exit 0."""
        with subprocess.Popen(
            [sys.executable, "-c", _CHILD],
            env=_child_env(tmp_path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                out, err = proc.communicate(timeout=_DEADLINE)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                pytest.fail(f"paa doctor did not terminate within {_DEADLINE}s")

        assert proc.returncode == 0, err
        # The report itself — the three things the issue said the doctor
        # must finish by reporting: the substrate rows (relational), the
        # sandbox row, and the table they are rows of.
        assert "component" in out
        assert "relational" in out
        assert "sandbox" in out

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="the closed-pipe write surfaces as OSError Errno 22 (EINVAL) on "
        "Windows, not EPIPE, so the quiet-exit contract pinned here is the "
        "POSIX one; the happy-path termination test above runs everywhere",
    )
    def test_exits_when_the_output_reader_is_gone_before_the_report(
        self, tmp_path: Path
    ) -> None:
        """A dead stdout from the start is an exit, never a hang.

        The read end of stdout is closed before the child can write to it,
        so the report's first write fails with EPIPE — the condition the
        #379 harness left behind, only made deterministic (mid-report
        closures race the child's own write scheduling; the in-process
        seam in ``tests/runtime`` pins that variant). stderr is kept alive
        and captured separately, so the assertion can see what the
        operator would: no traceback, no interpreter-shutdown noise —
        just the quiet status-1 exit typer's EPIPE handling provides.
        """
        with subprocess.Popen(
            [sys.executable, "-c", _CHILD],
            env=_child_env(tmp_path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            # The reader is gone before the doctor prints anything: close
            # the read end now, immediately after the spawn.
            proc.stdout.close()
            try:
                _, err = proc.communicate(timeout=_DEADLINE)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                pytest.fail(
                    f"paa doctor did not terminate within {_DEADLINE}s after its "
                    "output reader went away (the issue #379 hang)"
                )

        # The report could not be delivered; the process still ended, with
        # the quiet EPIPE exit rather than an unhandled traceback.
        assert proc.returncode == 1, err
        assert "Traceback" not in err
        assert "Exception ignored" not in err
