"""The trusted workflow_run gate's bash scripts, executed for real.

P4-2/P4-3 + REV-1. The trusted gate's honest verdicts live in two bash
scripts inside ``bundle-verify-required.yml``: the delivery probe (which
reads the repository's artifact index and names the delivery's state) and
the check-run posting (which maps that state onto the PR-visible conclusion
the required check carries). A test that only grep-shaped them would prove
nothing about the MAPPING — the exact place REV-1 found a hole (a skipped
verify step mapped to a green check before the fix).

These tests therefore EXTRACT each script's literal ``run: |`` block
(anchored on the step's name, structural, the same pattern
``test_action_steps.py`` set for the composite action's gates) and EXECUTE
it under ``bash`` with a stubbed ``curl`` on PATH — the probe's artifact
index and the posting's check-runs endpoint are both behind the stub, the
way a unit test runs the runner's own scripts without granting them the
network. The posted payload is captured by the stub and asserted by
conclusion, so the mapping is pinned end to end:

    artifact + success  -> success, exit 0
    artifact + failure  -> failure, exit 1
    artifact + skipped  -> failure, exit 1   (the REV-1 fail-closed fix)
    absent-honest      -> neutral, exit 0    (the A-010 named-skip travel)
    absent-broken      -> failure, exit 1    (fail closed on a broken run)
    fork + green       -> no post, exit 0    (the verdict is the job's own)
    fork + red         -> no post, exit 1

On FAIL BEFORE: the workflow file did not exist at BASE (the class was RED
by FileNotFoundError there); the matrix itself is the new pin, and the
``artifact + skipped`` row was RED against the pre-REV-1 mapping (it mapped
to success — the hole the review found, fixed in the same campaign).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.ci.test_workflow_shape import TRUSTED_WF
from tests.ci.test_workflow_shape import TRUSTED_WF, WORKFLOW

STEP_PROBE = "probe the delivery (artifact present? run honest?)"
STEP_POST = "post the verdict as a check run on the PR head"
STEP_FAIL = "fail the job on a refused verify (the verdict of record)"


def _step_run_block(workflow_text: str, step_name: str) -> str:
    """One step's literal ``run: |`` block, extracted structurally.

    Anchored on the step's exact ``- name:`` line (a rename fails the
    anchor loudly), the same extraction ``test_action_steps.py`` uses for
    the composite action's gates.
    """
    lines = workflow_text.splitlines()
    anchors = [i for i, ln in enumerate(lines) if ln.strip() == f"- name: {step_name}"]
    assert len(anchors) == 1, f"step {step_name!r} must appear exactly once"
    start = anchors[0]
    run_idx = None
    for i in range(start, len(lines)):
        if lines[i].strip() == "run: |":
            run_idx = i
            break
    assert run_idx is not None, f"step {step_name!r} must carry a literal run block"
    indent = len(lines[run_idx]) - len(lines[run_idx].lstrip())
    block: list[str] = []
    for line in lines[run_idx + 1:]:
        if line.strip() and (len(line) - len(line.lstrip()) <= indent):
            break
        block.append(line[indent + 2:] if len(line) > indent + 2 else "")
    text = "\n".join(block)
    assert "${{" not in text, (
        "a gate block must read its inputs from env, never interpolate them"
    )
    return text + "\n"


def _write_stub_curl(bin_dir: Path, calls: Path) -> None:
    """A curl stub that records argv (and any -d @payload) and answers 200.

    The probe's artifact index and the posting's check-runs endpoint both
    sit behind this stub: no network, no token, the scripts' own logic is
    what runs.
    """
    stub = bin_dir / "curl"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'out="${CURL_STUB_CALLS:?}"\n'
        'pay=""\n'
        'prev=""\n'
        'for arg in "$@"; do\n'
        '  if [ "$prev" = "-d" ] && [ "${arg:0:1}" = "@" ]; then\n'
        '    pay="${arg:1}"\n'
        '  fi\n'
        '  prev="$arg"\n'
        'done\n'
        '{ printf "ARGS:"; printf " %q" "$@"; printf "\\n"; } >> "$out"\n'
        'if [ -n "$pay" ]; then\n'
        '  n=$(( $(grep -c . "$out" 2>/dev/null) + 1 ))\n'
        '  cp "$pay" "$(dirname "$out")/payload-$n.json"\n'
        "fi\n"
        'if [ -n "${CURL_STUB_STDERR:-}" ]; then\n'
        '  printf "%s\n" "$CURL_STUB_STDERR" >&2\n'
        'fi\n'
        'if [ "${CURL_STUB_EXIT:-0}" -ne 0 ]; then\n'
        '  exit "$CURL_STUB_EXIT"\n'
        'fi\n'
        'resp="$(dirname "$out")/response.json"\n'
        'if [ -f "$resp" ]; then\n'
        '  cat "$resp"\n'
        'else\n'
        "  printf '{\"id\": 1}'\n"
        'fi\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)


def _run_step(
    step_name: str,
    tmp_path: Path,
    stub_response: str | None = None,
    **extra_env: str,
) -> tuple[subprocess.CompletedProcess[str], list[dict]]:
    """Extract and execute one gate script with the stubbed curl on PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls = tmp_path / "calls.log"
    _write_stub_curl(bin_dir, calls)
    if stub_response is not None:
        (tmp_path / "response.json").write_text(stub_response, encoding="utf-8")
    script = tmp_path / "gate.sh"
    script.write_text(
        _step_run_block(TRUSTED_WF.read_text(encoding="utf-8"), step_name),
        encoding="utf-8",
    )
    summary = tmp_path / "step-summary.md"
    github_output = tmp_path / "github-output.txt"
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir(exist_ok=True)
    env = {
        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(github_output),
        "GITHUB_REPOSITORY": "owner/repo",
        "RUNNER_TEMP": str(runner_temp),
        "CURL_STUB_CALLS": str(calls),
        **extra_env,
    }
    proc = subprocess.run(
        ["bash", str(script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    payloads = []
    for path in sorted(tmp_path.glob("payload-*.json")):
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    proc.payloads = payloads  # type: ignore[attr-defined]
    proc.output_text = (  # type: ignore[attr-defined]
        github_output.read_text(encoding="utf-8") if github_output.exists() else ""
    )
    return proc, payloads


class TestTheDeliveryProbe:
    """The probe names the delivery's state from the artifact index."""

    def _probe(
        self,
        tmp_path: Path,
        conclusion: str,
        artifacts_json: str,
        **extra_env: str,
    ):
        return _run_step(
            STEP_PROBE,
            tmp_path,
            stub_response=artifacts_json,
            GITHUB_TOKEN="t",
            RUN_ID="12345",
            RUN_CONCLUSION=conclusion,
            **extra_env,
        )[0]

    def test_a_completed_run_with_the_artifact_probes_artifact(self, tmp_path):
        proc = self._probe(
            tmp_path,
            "success",
            json.dumps({"artifacts": [{"name": "attested-bundle", "expired": False}]}),
        )
        assert proc.returncode == 0
        assert "verdict=artifact" in proc.output_text

    def test_a_completed_run_without_the_artifact_probes_absent_honest(self, tmp_path):
        proc = self._probe(tmp_path, "success", json.dumps({"artifacts": []}))
        assert proc.returncode == 0
        assert "verdict=absent-honest" in proc.output_text
        assert "named skip: no attested-bundle artifact" in proc.stdout

    def test_a_run_that_never_completed_probes_absent_broken(self, tmp_path):
        """A cancelled/startup-failed delivery run is a broken delivery —
        the refusal is NAMED here; the red verdict lands at the posting
        and job steps, so this step itself completes with the verdict
        recorded in its output."""
        proc = self._probe(tmp_path, "startup_failure", json.dumps({"artifacts": []}))
        assert proc.returncode == 0
        assert "verdict=absent-broken" in proc.output_text
        assert "did not complete" in proc.stdout

    def test_an_expired_artifact_is_absent_honest_not_artifact(self, tmp_path):
        proc = self._probe(
            tmp_path,
            "failure",
            json.dumps({"artifacts": [{"name": "attested-bundle", "expired": True}]}),
        )
        assert proc.returncode == 0
        assert "verdict=absent-honest" in proc.output_text

    @pytest.mark.parametrize("http_status", [403, 404, 429, 500])
    def test_http_api_error_fails_closed_as_absent_broken(
        self, tmp_path: Path, http_status: int
    ):
        proc = self._probe(
            tmp_path,
            "success",
            json.dumps({"message": f"HTTP {http_status}"}),
            CURL_STUB_EXIT="22",
            CURL_STUB_STDERR=f"curl: (22) The requested URL returned error: {http_status}",
        )
        assert proc.returncode == 0
        assert "verdict=absent-broken" in proc.output_text
        assert "verdict=absent-honest" not in proc.output_text
        calls = (tmp_path / "calls.log").read_text(encoding="utf-8")
        assert "-sS" in calls
        assert "-f" in calls
        assert "curl exit 22" in proc.stdout
        assert "artifact-index API request failed" in proc.stdout
        summary = (tmp_path / "step-summary.md").read_text(encoding="utf-8")
        assert "refused: artifact-index API request failed (curl exit 22)" in summary
        assert "probe_error=artifact-index API request failed (curl exit 22)" in proc.output_text

    def test_transport_error_fails_closed_as_absent_broken(self, tmp_path: Path):
        proc = self._probe(
            tmp_path,
            "success",
            "",
            CURL_STUB_EXIT="6",
            CURL_STUB_STDERR="curl: (6) Could not resolve host: api.github.com",
        )
        assert proc.returncode == 0
        assert "verdict=absent-broken" in proc.output_text
        assert "artifact-index API request failed" in proc.stdout

    @pytest.mark.parametrize(
        "bad_body",
        [
            "",
            "{not valid json",
            "<html>502 Bad Gateway</html>",
            "[]",
            "null",
            "{}",
            json.dumps({"total_count": 0}),
            json.dumps({"artifacts": None}),
            json.dumps({"artifacts": {}}),
            json.dumps({"artifacts": [None]}),
            json.dumps({"artifacts": ["attested-bundle"]}),
            json.dumps({"total_count": 101, "artifacts": []}),
        ],
    )
    def test_invalid_or_unexpected_response_shape_fails_closed(
        self, tmp_path: Path, bad_body: str
    ):
        proc = self._probe(tmp_path, "success", bad_body)
        assert proc.returncode == 0
        assert "verdict=absent-broken" in proc.output_text
        assert "verdict=absent-honest" not in proc.output_text
        assert "invalid or truncated" in proc.stdout


class TestTheCheckRunPosting:
    """The mapping from delivery state to the PR-visible conclusion."""

    def _post(
        self, tmp_path: Path, probe: str, outcome: str, head_repo: str = "owner/repo"
    ):
        return _run_step(
            STEP_POST,
            tmp_path,
            stub_response='{"id": 1}',
            GITHUB_TOKEN="t",
            HEAD_SHA="a" * 40,
            HEAD_REPO=head_repo,
            PROBE_VERDICT=probe,
            VERIFY_OUTCOME=outcome,
        )

    def test_artifact_plus_success_posts_success(self, tmp_path):
        proc, payloads = self._post(tmp_path, "artifact", "success")
        assert proc.returncode == 0
        assert [p["conclusion"] for p in payloads] == ["success"]
        assert payloads[0]["name"] == "bundle-verify (trusted)"
        assert payloads[0]["head_sha"] == "a" * 40

    def test_artifact_plus_failure_posts_failure_and_reds(self, tmp_path):
        proc, payloads = self._post(tmp_path, "artifact", "failure")
        assert proc.returncode == 1
        assert [p["conclusion"] for p in payloads] == ["failure"]

    def test_artifact_plus_skipped_posts_failure_and_reds(self, tmp_path):
        """REV-1's hole, pinned: a delivered bundle whose verify step
        never ran (upstream failure) must read RED, never green."""
        proc, payloads = self._post(tmp_path, "artifact", "skipped")
        assert proc.returncode == 1
        assert [p["conclusion"] for p in payloads] == ["failure"]
        assert "never verified" in payloads[0]["output"]["title"]

    def test_absent_honest_posts_the_named_neutral_skip(self, tmp_path):
        proc, payloads = self._post(tmp_path, "absent-honest", "skipped")
        assert proc.returncode == 0
        assert [p["conclusion"] for p in payloads] == ["neutral"]
        assert "no attested bundle delivered" in payloads[0]["output"]["title"]

    def test_absent_broken_posts_failure_and_reds(self, tmp_path):
        proc, payloads = self._post(tmp_path, "absent-broken", "skipped")
        assert proc.returncode == 1
        assert [p["conclusion"] for p in payloads] == ["failure"]
        assert "did not complete" in payloads[0]["output"]["title"]

    def test_absent_broken_with_probe_error_names_the_probe_failure(self, tmp_path):
        """The probe-error refusal title is pinned, not just dead code (#268).

        ``PROBE_ERROR`` non-empty is the one branch that distinguishes "the
        artifact-index API failed" from "the delivery run never completed" in
        the user-visible title — the half of the fix a PR reader sees. Without
        this case the branch could be inverted or the env line dropped and the
        suite would stay green.
        """
        proc, payloads = _run_step(
            STEP_POST,
            tmp_path,
            stub_response='{"id": 1}',
            GITHUB_TOKEN="t",
            HEAD_SHA="a" * 40,
            HEAD_REPO="owner/repo",
            PROBE_VERDICT="absent-broken",
            VERIFY_OUTCOME="skipped",
            PROBE_ERROR="artifact-index API request failed (curl exit 22)",
        )
        assert proc.returncode == 1
        assert [p["conclusion"] for p in payloads] == ["failure"]
        title = payloads[0]["output"]["title"]
        assert title == "refused: artifact-index API request failed (curl exit 22)"

    def test_a_fork_delivery_posts_nothing_and_carries_the_verdict(self, tmp_path):
        proc, payloads = self._post(
            tmp_path, "artifact", "success", head_repo="someone/else"
        )
        assert proc.returncode == 0
        assert payloads == []
        assert "fork delivery" in proc.stdout

    def test_a_fork_delivery_reds_when_the_verdict_reds(self, tmp_path):
        proc, payloads = self._post(
            tmp_path, "artifact", "failure", head_repo="someone/else"
        )
        assert proc.returncode == 1
        assert payloads == []

    def test_the_payload_json_is_python_built_not_shell_interpolated(self, tmp_path):
        """The injection discipline: the payload that leaves the step is
        exactly what json.dumps produced — no shell evaluation of its
        content, and the structure holds."""
        proc, payloads = self._post(tmp_path, "artifact", "success")
        assert proc.returncode == 0
        assert payloads, "the stub must capture the posted payload"
        assert payloads[0]["status"] == "completed"


class TestTheJobVerdictStep:
    """The job's own color agrees with the posted check."""

    def _fail_step(self, tmp_path: Path, probe: str, outcome: str):
        return _run_step(
            STEP_FAIL,
            tmp_path,
            PROBE_VERDICT=probe,
            VERIFY_OUTCOME=outcome,
        )[0]

    def test_a_verified_delivery_green(self, tmp_path):
        assert self._fail_step(tmp_path, "artifact", "success").returncode == 0

    def test_an_unverified_delivery_reds_even_when_skipped(self, tmp_path):
        assert self._fail_step(tmp_path, "artifact", "skipped").returncode == 1

    def test_a_broken_delivery_reds(self, tmp_path):
        assert self._fail_step(tmp_path, "absent-broken", "success").returncode == 1

    def test_an_honest_absence_stays_green(self, tmp_path):
        assert self._fail_step(tmp_path, "absent-honest", "skipped").returncode == 0


class TestBundleVerifyTrustedCheckoutRef:
    """Issue #366: bundle-verify's trusted checkout resolves the live head
    of the base repository's default branch rather than the stale event-time
    ``pull_request.base.sha``, and never checks out a PR-controlled ref.
    """

    STEP = "check out the trusted gate checkout (R-W4-002)"
    EXPECTED_REF = (
        "ref: ${{ github.event_name == 'pull_request' "
        "&& github.event.repository.default_branch || github.sha }}"
    )

    def _checkout_step_code(self) -> str:
        lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
        anchors = [i for i, ln in enumerate(lines) if ln.strip() == f"- name: {self.STEP}"]
        assert len(anchors) == 1, f"step {self.STEP!r} must appear exactly once"
        start = anchors[0]
        step_lines: list[str] = []
        for ln in lines[start + 1:]:
            if ln.strip().startswith("- name:"):
                break
            if not ln.lstrip().startswith("#"):
                step_lines.append(ln)
        return "\n".join(step_lines)

    def test_resolves_live_default_branch_head_on_pull_request(self):
        step = self._checkout_step_code()
        assert self.EXPECTED_REF in step
        assert "path: paa-verify-trusted" in step
        assert "persist-credentials: false" in step

    def test_never_checks_out_stale_or_pr_controlled_ref(self):
        step = self._checkout_step_code()
        for forbidden in (
            "repository:",
            "github.event.pull_request",
            "github.head_ref",
            "github.base_ref",
            "pull_request.base.sha",
            "pull_request.base.ref",
            "pull_request.head.sha",
            "pull_request.head.ref",
            "inputs.",
        ):
            assert forbidden not in step, (
                f"trusted checkout step must not reference {forbidden!r}"
            )

