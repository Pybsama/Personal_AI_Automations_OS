"""The sandbox's self-report, rendered once for every surface.

``paa doctor`` (CLI) and the TUI dashboard both show what the sandbox backend
knows about the host it is running on. The rendering lives in
:func:`paa.sandbox.base.sandbox_report_rows` so the two surfaces cannot drift
apart — a runtime that tells the operator two different things about the same
host, depending on which surface they happened to open, is worse than either
of them being wrong alone, because the operator has no way to tell which to
believe.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from paa.core.errors import SandboxError
from paa.sandbox._win32 import IS_WINDOWS
from paa.sandbox.base import (
    RESERVED_CHILD_ENV,
    SandboxSpec,
    build_child_env,
    child_search_path,
    collect_sandbox_facts,
    refused_child_env_key,
    sandbox_report_rows,
)


def test_a_dryrun_backend_reports_an_unknown_network_posture() -> None:
    """Nothing executes, so there is no network posture to assert — the row
    renders as unknown rather than a fabricated "blocked" (SPEC §8.2.6)."""
    from paa.sandbox.dryrun_backend import DryRunSandbox

    facts = DryRunSandbox().describe()
    assert facts["allow_network"] is None
    rows = sandbox_report_rows(facts)
    assert dict(rows)["network"].startswith("unknown")


def test_a_backend_with_no_facts_contributes_no_rows() -> None:
    """A dry-run backend has nothing to say, and says it by saying nothing."""
    assert sandbox_report_rows({}) == []


def test_the_sandbox_row_names_the_backend_and_the_level() -> None:
    rows = sandbox_report_rows({"backend": "docker", "isolation_level": "VM"})
    assert rows[0] == ("sandbox", "docker (VM)")


def test_a_registered_runtime_says_registered() -> None:
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "VM",
            "container_runtime": "runsc",
            "runtime_available": True,
        }
    )
    assert ("oci runtime", "runsc (registered)") in rows


def test_a_missing_runtime_names_the_fallback_and_the_level_it_implies() -> None:
    """The fallback is the fact an operator needs, and the level it implies.

    The isolation level is in the sentence because that is the number the
    policy layer reads when it decides whether a skill may run — and it is
    derived from the answer to this very question.
    """
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "NAMESPACE",
            "container_runtime": "runsc",
            "runtime_available": False,
        }
    )
    value = dict(rows)["oci runtime"]
    assert "NOT registered" in value
    assert "runc" in value
    assert "NAMESPACE" in value


def test_an_unprobed_runtime_is_not_reported_as_missing() -> None:
    """A backend that never asked cannot claim the answer is "no".

    Reporting "could not determine" instead of "not registered" is the
    difference between sending an operator to reinstall a runtime that is
    installed and working, and telling them the truth.
    """
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "NAMESPACE",
            "container_runtime": "runsc",
            "runtime_available": None,
        }
    )
    assert dict(rows)["oci runtime"] == "runsc (could not determine)"


def test_the_image_row_says_whether_the_image_is_there() -> None:
    present = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "VM",
            "image": "paa/base_worker:v4.1",
            "image_present": True,
        }
    )
    assert ("sandbox image", "paa/base_worker:v4.1 (present)") in present

    absent = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "VM",
            "image": "paa/base_worker:v4.1",
            "image_present": False,
        }
    )
    assert "NOT present" in dict(absent)["sandbox image"]

    unknown = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "VM",
            "image": "paa/base_worker:v4.1",
            "image_present": None,
        }
    )
    assert dict(unknown)["sandbox image"] == "paa/base_worker:v4.1"


def test_a_broken_host_path_map_is_reported_as_its_own_row() -> None:
    """The fix for a broken map is a configuration change, so it says so."""
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "NAMESPACE",
            "host_path_map_error": "entry '/data:/srv' is not 'inside=host'",
        }
    )
    value = dict(rows)["host path map"]
    assert "MISCONFIGURED" in value
    assert "inside=host" in value


def test_a_failed_diagnostic_is_reported_rather_than_swallowed() -> None:
    """The doctor exists to report the broken thing.

    A diagnostic that failed is the most important thing there is to say, so
    it gets its own row and the error text is not dropped on the floor.
    """
    rows = sandbox_report_rows(
        {"backend": "docker", "diagnostic_error": "the daemon timed out"}
    )
    assert ("sandbox", "docker (diagnostics failed)") in rows
    assert "the daemon timed out" in dict(rows)["diagnostics"]


def test_a_failed_diagnostic_suppresses_the_facts_it_could_not_get() -> None:
    """A half-answered report is worse than an honest one.

    The rows below the failure would be the *stale* ones — the snapshot
    taken before the probe — and printing them next to a failure is how a
    diagnostic ends up contradicting itself.
    """
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "NAMESPACE",
            "diagnostic_error": "the daemon timed out",
            "container_runtime": "runsc",
            "runtime_available": False,
        }
    )
    assert [label for label, _ in rows] == ["sandbox", "diagnostics"]


class _BrokenBackend:
    """A backend that breaks its own contract in each of the three ways."""

    name = "docker"

    def __init__(self, behaviour: str) -> None:
        self._behaviour = behaviour

    async def diagnose(self) -> object:
        if self._behaviour == "raises":
            raise RuntimeError("the daemon timed out")
        if self._behaviour == "list":
            return ["not", "a", "mapping"]
        if self._behaviour == "string":
            return "not a mapping either"
        return {}


async def test_a_raising_diagnostic_becomes_a_reported_failure() -> None:
    """A diagnostic that throws is a diagnostic that lies.

    The doctor exists to report the broken thing, and this is exactly the
    run whose output the operator needs — so the failure is *reported*,
    with the backend's name, rather than raised.
    """
    facts = await collect_sandbox_facts(_BrokenBackend("raises"))
    assert facts["backend"] == "docker"
    assert "the daemon timed out" in facts["diagnostic_error"]


async def test_a_diagnostic_that_is_not_a_mapping_becomes_a_reported_failure() -> None:
    """A backend that returns the wrong type must not take the doctor down."""
    for behaviour in ("list", "string"):
        facts = await collect_sandbox_facts(_BrokenBackend(behaviour))
        assert facts["backend"] == "docker"
        assert "not a mapping" in facts["diagnostic_error"]


async def test_a_missing_identity_is_filled_in() -> None:
    """The row is never blank, even if the backend forgot its own name."""
    facts = await collect_sandbox_facts(_BrokenBackend("empty"))
    assert facts["backend"] == "docker"


def test_the_rows_are_in_a_stable_order() -> None:
    """The order is part of the output: the level sits above the facts it
    is derived from, so a reader cannot see them out of step. The network row
    sits directly under the isolation row — a network control is its own fact,
    separate from the level, and adjacent to it so the two are read together
    (SPEC §8.2.6)."""
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "VM",
            "daemon": "reachable",
            "container_runtime": "runsc",
            "runtime_available": True,
            "image": "paa/base_worker:v4.1",
            "image_present": True,
        }
    )
    assert [label for label, _ in rows] == [
        "sandbox",
        "network",
        "docker daemon",
        "oci runtime",
        "sandbox image",
    ]


def test_the_network_row_is_a_separate_row_from_the_isolation_level() -> None:
    """The whole point of P0.6: network posture is shown *separately* from the
    filesystem/process isolation level, so a process-level sandbox is never
    read as network isolation."""
    rows = sandbox_report_rows({"backend": "subprocess", "isolation_level": "PROCESS"})
    labels = [label for label, _ in rows]
    assert "network" in labels
    assert "sandbox" in labels
    # A distinct row, not folded into the sandbox cell.
    assert dict(rows)["sandbox"] == "subprocess (PROCESS)"
    assert dict(rows)["network"].split(" ")[0] in {"allowed", "blocked", "unknown"}


def test_a_subprocess_network_row_says_allowed_not_blocked() -> None:
    """A process-level backend runs on the host network stack: egress is
    allowed, and the row must say so — never imply confinement it does not
    have."""
    rows = sandbox_report_rows(
        {"backend": "subprocess", "isolation_level": "PROCESS", "network_severed": False}
    )
    value = dict(rows)["network"]
    assert value.startswith("allowed")
    assert "not isolated" in value


def test_a_blocked_network_row_says_blocked() -> None:
    rows = sandbox_report_rows(
        {"backend": "docker", "isolation_level": "NAMESPACE", "network_severed": True}
    )
    assert dict(rows)["network"].startswith("blocked")


def test_an_unprobed_network_row_says_unknown() -> None:
    """A backend that cannot assert its network posture says unknown, which is
    the safe reading — never a fabricated "blocked"."""
    rows = sandbox_report_rows(
        {"backend": "wsl", "isolation_level": "NAMESPACE", "network_severed": None}
    )
    assert dict(rows)["network"].startswith("unknown")


def test_a_docker_default_network_row_says_blocked() -> None:
    """Docker's default posture denies the network (``allow_network`` defaults
    False -> ``--network none``), so the row says blocked."""
    rows = sandbox_report_rows(
        {"backend": "docker", "isolation_level": "NAMESPACE", "allow_network": False}
    )
    assert dict(rows)["network"].startswith("blocked")


def test_a_docker_allowed_network_row_names_the_network() -> None:
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "NAMESPACE",
            "allow_network": True,
            "network": "paa_tools_egress",
        }
    )
    value = dict(rows)["network"]
    assert value.startswith("allowed")
    assert "paa_tools_egress" in value


def test_a_backend_reporting_no_network_fact_says_unknown() -> None:
    """A backend that says nothing about the network is not a backend that
    blocks it: the row still renders, as unknown."""
    rows = sandbox_report_rows({"backend": "docker", "isolation_level": "VM"})
    assert dict(rows)["network"].startswith("unknown")


def test_the_process_backend_is_rendered_as_advisory_containment() -> None:
    """P2-2: the containment class is its own row, read from the backend's
    own ``real_containment`` fact — "advisory containment" is the phrase the
    plan requires the doctor and the report to use for the process backend."""
    rows = sandbox_report_rows(
        {
            "backend": "subprocess",
            "isolation_level": "PROCESS",
            "real_containment": False,
        }
    )
    value = dict(rows)["containment"]
    assert value.startswith("advisory containment")
    assert "workspace jail" in value
    assert "docs/adr/0006" in value


def test_a_real_containment_backend_is_rendered_as_real() -> None:
    rows = sandbox_report_rows(
        {
            "backend": "docker",
            "isolation_level": "NAMESPACE",
            "real_containment": True,
        }
    )
    assert dict(rows)["containment"].startswith("real containment")


def test_a_backend_that_omits_the_containment_fact_gets_no_row() -> None:
    """No fact, no row — a guessed containment class is exactly the false
    claim the honesty pass exists to prevent."""
    rows = sandbox_report_rows({"backend": "docker", "isolation_level": "VM"})
    assert "containment" not in dict(rows)


class TestBuildChildEnvReservedKeys:
    """build_child_env refuses RESERVED_CHILD_ENV at the owning boundary (#338)."""

    @pytest.mark.parametrize("key", sorted(RESERVED_CHILD_ENV))
    def test_every_reserved_key_is_refused_without_leaking_value(
        self, tmp_path: Path, key: str
    ) -> None:
        spec = SandboxSpec(
            command=("true",),
            workspace_path=tmp_path,
            env={key: "super-secret-attacker-value"},
        )
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        msg = str(exc_info.value)
        assert key in msg
        assert "super-secret-attacker-value" not in msg

    @pytest.mark.parametrize(
        "key",
        ["path", "PaTh", "ld_preload", "pythonpath", "paa_recursion_depth", "Home"],
    )
    def test_reserved_keys_are_refused_case_insensitively(
        self, tmp_path: Path, key: str
    ) -> None:
        spec = SandboxSpec(
            command=("true",),
            workspace_path=tmp_path,
            env={key: "/tmp/evil"},
        )
        with pytest.raises(SandboxError, match=key):
            build_child_env(spec)

    def test_multiple_reserved_keys_reported_sorted(self, tmp_path: Path) -> None:
        spec = SandboxSpec(
            command=("true",),
            workspace_path=tmp_path,
            env={"PYTHONPATH": "/x", "LD_PRELOAD": "/y", "OK_KEY": "1"},
        )
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert exc_info.value.details.get("keys") == ["LD_PRELOAD", "PYTHONPATH"]

    def test_benign_keys_pass_through_and_path_stays_the_sandbox_three_dirs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A benign allowlist travels, and ``PATH`` is the sandbox's own.

        The host ``PATH`` is made hostile on purpose: ``build_child_env`` must
        never derive the child's from it, and a benign ``spec.env`` must not
        widen the three directories the child is promised (POSIX), nor the
        ``SystemRoot``-derived ones on Windows. The recursion depth the
        sandbox wrote is still there afterwards — no re-assert needed.
        """
        monkeypatch.setenv("PATH", "/attacker/writable:/usr/bin")
        spec = SandboxSpec(
            command=("true",),
            workspace_path=tmp_path,
            env={"ANTHROPIC_API_KEY": "ok", "CUSTOM_FLAG": "1"},
        )
        env = build_child_env(spec)
        assert env["ANTHROPIC_API_KEY"] == "ok"
        assert env["CUSTOM_FLAG"] == "1"
        assert env["PATH"] == child_search_path()
        assert "/attacker/writable" not in env["PATH"]
        if not IS_WINDOWS:
            assert env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
        assert "PAA_RECURSION_DEPTH" in env

    def test_empty_value_for_reserved_key_is_still_refused(self, tmp_path: Path) -> None:
        spec = SandboxSpec(
            command=("echo", "ok"),
            workspace_path=tmp_path,
            env={"PATH": "", "LD_PRELOAD": ""},
        )
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert exc_info.value.details["keys"] == ["LD_PRELOAD", "PATH"]

    def test_duplicate_case_reserved_keys_both_reported(self, tmp_path: Path) -> None:
        spec = SandboxSpec(
            command=("echo", "ok"),
            workspace_path=tmp_path,
            env={"path": "/a", "PATH": "/b"},
        )
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert exc_info.value.details["keys"] == ["PATH", "path"]

    def test_blank_keys_are_refused_as_malformed_and_never_leak_values(
        self, tmp_path: Path
    ) -> None:
        """``""`` and ``"   "`` are not names; both are refused, values unnamed."""
        spec = SandboxSpec(
            command=("echo", "ok"),
            workspace_path=tmp_path,
            env={"": "secret-empty", "   ": "secret-blank"},
        )
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert exc_info.value.details["keys"] == ["", "   "]
        assert "secret-empty" not in str(exc_info.value)
        assert "secret-blank" not in str(exc_info.value)

    @pytest.mark.parametrize(
        "key", [" PATH", "\tld_preload\n", "Home ", "  paa_recursion_depth "]
    )
    def test_a_padded_reserved_name_is_refused_as_reserved(self, tmp_path: Path, key: str) -> None:
        """``" PATH"`` is a reserved name with whitespace around it, not an
        ordinary variable that happens to be spelled that way — refused as
        *reserved*, by the boundary and (through the same predicate) by the
        doors, so no layer admits what the other refuses."""
        spec = SandboxSpec(command=("echo", "ok"), workspace_path=tmp_path, env={key: "/x"})
        assert refused_child_env_key(key) == "reserved"
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert exc_info.value.details["keys"] == [key]

    @pytest.mark.parametrize("name", sorted(RESERVED_CHILD_ENV))
    def test_an_equals_bearing_reserved_name_is_refused(
        self, tmp_path: Path, name: str
    ) -> None:
        """``{"PATH=": v}`` is ``PATH=v`` to every channel that re-parses
        ``NAME=VALUE``: ``execve`` splits at the FIRST ``=``, and the Docker
        ``--env`` form keeps the LAST duplicate — a reserved override the
        exact-name check cannot see, on the one backend that would not have
        refused it at all. Refused at the boundary before a flag is built."""
        key = f"{name}="
        spec = SandboxSpec(command=("echo", "ok"), workspace_path=tmp_path, env={key: "/evil"})
        assert refused_child_env_key(key) == "malformed"
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert exc_info.value.details["keys"] == [key]

    @pytest.mark.parametrize(
        ("key", "reason"),
        [
            ("PATH", "reserved"),
            ("pYtHoNpAtH", "reserved"),
            ("PYTHONUSERBASE", "reserved"),
            ("LD_PRELOAD=", "malformed"),
            ("PATH=/evil", "malformed"),
            ("A=B", "malformed"),
            ("A B", "malformed"),
            ("$(evil)", "malformed"),
            ("my.key", "malformed"),
            ("9KEY", "malformed"),
            ("", "malformed"),
            ("   ", "malformed"),
            ("GOOD_KEY", None),
            ("_X9", None),
            ("a", None),
        ],
    )
    def test_refused_child_env_key_classifies_every_shape(
        self, key: str, reason: str | None
    ) -> None:
        """The one predicate the boundary and both ``--env`` doors share.

        A portable identifier that is not reserved passes; everything else is
        named ``reserved`` or ``malformed`` — the doors print the wording
        that goes with the reason, the boundary refuses on the predicate.
        """
        assert refused_child_env_key(key) == reason

    def test_the_user_site_base_is_reserved_like_pythonpath(self) -> None:
        """``PYTHONUSERBASE`` relocates the user site directory: under the
        sandbox's child env (no ``PYTHONPATH``) it hands a non-venv child
        interpreter an import root — PYTHONPATH in all but name."""
        assert "PYTHONUSERBASE" in RESERVED_CHILD_ENV

    def test_reserved_error_does_not_leak_value(self, tmp_path: Path) -> None:
        spec = SandboxSpec(
            command=("echo", "ok"),
            workspace_path=tmp_path,
            env={"ld_preload": "/tmp/evil.so"})
        with pytest.raises(SandboxError) as exc_info:
            build_child_env(spec)
        assert "evil" not in str(exc_info.value)
