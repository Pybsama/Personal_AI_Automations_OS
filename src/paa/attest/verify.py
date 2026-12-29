"""The offline verifier — ``paa verify`` (C7.2, H3.1).

This module is the consumer side of the attested change bundle, and its
one discipline is **what it never does**: no settings are loaded, no
store is opened, no ledger is queried, no cold-lake *service* is built,
no database of any kind is touched. A reviewer copies a bundle to a
clean checkout, runs ``paa verify <dir>``, and the answer comes from
the bundle's own bytes — hashes recomputed, chain re-walked, signature
checked against the public key the manifest carries. The producer's
machine could explode and the verdict would not change, which is the
whole point of an offline-verifiable artifact: the spec's acceptance
line is *"a reviewer can verify one on a machine without PAA's
database"*, and this module is where that is true.

Six checks, each named so a failure says which door was breached:

``manifest``
    The manifest parses, carries the ``paa-attest-bundle/1`` schema tag,
    and is ``phase="final"`` — a ``started`` manifest is the build's own
    crash marker and is refused, never silently upgraded.
``blobs``
    Every blob the *signed* index declares exists, hashes to its own name,
    matches its declared size, and is exactly the digest set referenced
    by the signed sections and evidence rows. This is where "flip one
    byte" lands, and where deleting an evidence row from the index can no
    longer quietly change the verdict.
``chain``
    The chain re-walked over the declared sections, in the declared
    order, reproduces ``chain_root`` — a substituted section, a renamed
    section or a reordered walk all break it.
``signature``
    The signature verifies over the canonical signed header using the
    algorithm the manifest *declares*. An HMAC tag relabelled ``ed25519``
    never reaches the HMAC branch, and the symmetric fallback is refused
    unless the caller explicitly opts into insecure mode.
``key``
    Origin, kept separate from integrity on purpose. With ``--trust``
    the embedded key must be the pinned one, else the check fails. With
    no pin the result is reported as ``self-asserted key`` — intact,
    unsigned-by-anyone-you-named — and never as ``trusted``, because a
    bundle that re-signs itself with a fresh key is *intact and
    untrusted at the same time*, and collapsing the two would let a
    forger buy trust with a keygen.

An optional sixth check, ``workspace``, is what makes the bundle a
reviewer's tool rather than a curiosity: given ``--workspace``, the
verifier recomputes the workspace's content manifest and compares it to
the diff section's, reporting the drift (files created, modified,
deleted since the attestation) instead of a bare mismatch — so "verify
on a clean checkout" means *this checkout, shown to match or shown how
it doesn't*.

An optional seventh check, ``consistency``, is what binds the evidence
to the attested identity: for every embedded ``paa-observe-bundle/1`` evidence
blob it recomputes the observe bundle's content hash and compares the git
head the run ended on to the diff section's ``git.head``. A test bundle
witnessing a *different* final tree than the one attested fails this door —
"these tests ran against this change" becomes a checked fact, not a claim.

The verdict is also graded onto the spec's six report states (§6.3):
``state`` is derived from the checks and warnings and never exceeds the
weakest required component (§3.2) — a T1-only or all-asserted run is
``VERIFIED_WITH_WARNINGS``, never a bare green ``VERIFIED``. ``state`` is a
verifier OUTPUT, not a bundle field; the artifact is unchanged.

Every hostile input is a failed check, never an exception for the CLI
to turn into a traceback. The verifier treats the entire bundle as
untrusted bytes: shapes are checked before they are used, blob reads
are bounded, and details carry field/type names rather than raw
attacker-controlled text where a value would add no meaning.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import zstandard

from paa.attest.format import (
    ATTEST_SCHEMA,
    SECTION_ORDER,
    chain_steps,
    verify_attestation_signature,
)
from paa.ledger.events import canonical_json
from paa.ledger.repo_policy import (
    RepoPolicy,
    RepoPolicyMissing,
    RepoPolicyRefusal,
    exclusion_matcher,
    load_repo_policy,
    repo_policy_digest,
)
from paa.marketplace.signing import signing_is_secure

__all__ = [
    "STATE_INCOMPLETE",
    "STATE_INVALID",
    "STATE_POLICY_REJECTED",
    "STATE_UNKNOWN_OUTCOME",
    "STATE_VERIFIED",
    "STATE_VERIFIED_WITH_WARNINGS",
    "CheckResult",
    "VerificationResult",
    "evidence_chain_defect",
    "read_section",
    "validate_observed_row_against_evidence",
    "verify_bundle",
]

#: The CAS's on-disk layout, mirrored read-only: a blob named by digest
#: lives at ``blobs/<aa>/<bb>/<digest><suffix>``, written raw (``.bin``)
#: or compressed (``.zst``). The builder writes raw — a transparency
#: artifact should be inspectable with ``sha256sum`` and a text editor —
#: and the compressed spelling is read too so a future writer that
#: compresses remains readable without a format bump.
_RAW_SUFFIX = ".bin"
_COMPRESSED_SUFFIX = ".zst"

#: A failed verification must never be able to exhaust the reviewer's
#: memory with a hand-built zstd bomb. Attestation payloads are small;
#: 64 MiB leaves generous room for a source tree's manifest while
#: making an unbounded expansion impossible.
MAX_BLOB_BYTES = 64 * 1024 * 1024

#: JSON permits far deeper nesting than the canonicaliser can walk, and a
#: hostile manifest can use that to turn a verdict into a ``RecursionError``.
#: A legitimate bundle nests a handful of levels; 64 is generous and keeps
#: every later recursive walk (encoding, canonical JSON) inside the limit.
MAX_MANIFEST_DEPTH = 64

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
#: P4-1: the two git commit digest shapes (40-hex SHA-1, 64-hex SHA-256
#: repositories), the same pair binding_check.py's ``_FULL_SHA_RE`` names —
#: the two doors must accept the same expectations.
_FULL_SHA_RE = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")

#: The shape of a legal evidence index role: ``evidence:<door>:<ref>`` —
#: the door names which builder input stored the blob (``observe`` for
#: T1 observe bundles, ``record`` for the recorder's flight records), the
#: ref names the run. A row may carry its own ``index_role`` (stamped by
#: the builder, covered by the section hash chain and the signature);
#: rows without one are observe rows, the only evidence door the format
#: had before C7.3 added the recorder's.
_EVIDENCE_ROLE_RE = re.compile(r"^evidence:[a-z0-9_.-]+:[^\s]+$")
_B64_KEY_RE = re.compile(r"[A-Za-z0-9+/]{32,128}={0,2}")

#: The observe bundle's schema tag, mirrored as a literal (never imported):
#: the consistency door must recognise an embedded ``paa-observe-bundle/1``
#: blob without dragging the observe package into the verifier's import
#: surface. The two strings are pinned equal by the consistency tests.
_OBSERVE_SCHEMA = "paa-observe-bundle/1"

#: The recorder's flight-record schema tag, mirrored the same way: the
#: T1-only derivation needs to know whether a recorded (T2) flight record
#: is embedded without importing the recorder into the verifier.
_RECORD_SCHEMA = "paa-record/1"
_IMPROVE_VALIDATION_SCHEMA = "improve-validation/1"
_SUPPORTED_OBSERVED_EVIDENCE_KINDS = frozenset(
    {_OBSERVE_SCHEMA, _RECORD_SCHEMA, _IMPROVE_VALIDATION_SCHEMA}
)
_RECORD_GENESIS = "genesis"
#: The event envelope's fields, mirrored the same way: the chain check
#: recomputes the digest over exactly the fields record.py's ``_event_digest``
#: hashes, so the tuple is pinned equal to ``record._ENVELOPE`` by the
#: consistency tests — a silent drift breaks every honest record's chain.
_RECORD_ENVELOPE = ("schema", "seq", "at", "kind", "data", "prev")
_RECORD_EVENT_KINDS = frozenset(
    {
        "run_started",
        "policy_config",
        "snapshot_before",
        "child_spawned",
        "proxy_started",
        "tool_call",
        "tool_result",
        "policy_denied",
        "proxy_closed",
        "child_exit",
        "snapshot_after",
        "record_finalised",
    }
)

#: The redaction rule document's schema tag and target vocabulary, mirrored
#: as literals the same way: the redaction door validates the signed summary
#: without importing the producer-side redaction module into the verifier.
#: The producer's constants are pinned equal to these by the redaction tests.
_REDACTION_SCHEMA = "paa-redaction-rules/1"
_REDACTION_V = 1
_REDACTION_TARGETS = (
    "transcript",
    "diff",
    "git_status",
    "evidence_file",
    "argv",
)

# -- the §6.3 report-state vocabulary ---------------------------------------
# The spec's six unambiguous states (NEW_PRODUCT_SPEC.md §6.3). They are a
# *verifier output*, never a bundle field: the artifact is unchanged, and the
# verdict is projected from the checks and warnings at read time. The order of
# the constants is the precedence order the derivation below applies — the
# strongest state a bundle can honestly claim, bounded by its weakest required
# component (§3.2). A caller (CI, the GitHub Action, a report renderer) reads
# ``VerificationResult.state`` and maps it to a stable exit code; the numbers
# live in ``cli/attest.py`` and are documented in the interface spec.
STATE_VERIFIED = "VERIFIED"
STATE_VERIFIED_WITH_WARNINGS = "VERIFIED_WITH_WARNINGS"
STATE_POLICY_REJECTED = "POLICY_REJECTED"
STATE_INCOMPLETE = "INCOMPLETE"
STATE_UNKNOWN_OUTCOME = "UNKNOWN_OUTCOME"
STATE_INVALID = "INVALID"


class _BlobProblem(Exception):
    """A blob could not be read safely; the detail names the failure type."""


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One named check: what door, whether it held, what was seen."""

    name: str
    ok: bool
    detail: str


@dataclass(frozen=True, slots=True)
class VerificationResult:
    """The verdict, as facts rather than a boolean.

    ``ok`` is the conjunction of the checks that ran (the workspace
    check runs only when a workspace was given). ``checks`` carries each
    named result so a failure says which door was breached, and the
    summary fields (bundle id, chain root, key id, counts) let a
    reviewer quote the artifact they verified in the very line that says
    they verified it.
    """

    ok: bool
    checks: tuple[CheckResult, ...]
    bundle_id: str = ""
    chain_root: str = ""
    key_id: str = ""
    algorithm: str = ""
    created_at: str = ""
    evidence_count: int = 0
    observed_tests: int = 0
    asserted_tests: int = 0
    approvals: int = 0
    warnings: tuple[str, ...] = field(default_factory=tuple)
    #: The §6.3 report state, derived from ``ok`` + ``warnings`` + the
    #: evidence rows. Never a bundle field; a verifier OUTPUT. ``ok`` is the
    #: integrity conjunction and stays the boolean CI already reads; ``state``
    #: is the honest grade that never exceeds the weakest required component.
    state: str = STATE_INVALID


def _encodable(value: object, encoding: str = "utf-8") -> bool:
    """A manifest is not usable if its text cannot be re-encoded or its
    nesting is too deep to walk safely.

    JSON accepts escaped lone surrogates that Python holds as ``str`` but
    cannot encode to UTF-8, and accepts nesting far past Python's recursion
    limit. Both would turn a verdict into an exception, so the manifest
    door refuses them before any later door uses the structure. The walk is
    iterative on purpose: using recursion here would be the very crash it
    is meant to prevent.
    """
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        current, depth = stack.pop()
        if depth > MAX_MANIFEST_DEPTH:
            return False
        if isinstance(current, str):
            try:
                current.encode(encoding)
            except UnicodeEncodeError:
                return False
        elif isinstance(current, dict):
            stack.extend((key, depth + 1) for key in current)
            stack.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, list):
            stack.extend((item, depth + 1) for item in current)
    return True


def _mapping(value: object) -> dict[str, Any]:
    """Only a JSON object is a mapping; every other shape is empty."""
    return value if isinstance(value, dict) else {}


def _rows(value: object) -> list[dict[str, Any]]:
    """A JSON array of objects; non-members and non-objects are omitted."""
    if not isinstance(value, list):
        return []
    return [_mapping(item) for item in value]


def _summary(problems: list[str], limit: int = 5) -> str:
    return "; ".join(problems[:limit]) + (
        f" (+{len(problems) - limit} more)" if len(problems) > limit else ""
    )


def _read_blob(root: Path, digest: str) -> bytes:
    """Read one blob read-only and within a hard size bound.

    Mirrors the CAS's two-candidate lookup (raw first, then compressed)
    without constructing the store — the store's constructor creates its
    ``staging/`` directory, and a verifier that mutates the bundle it is
    verifying, or fails on a read-only bundle, is not a verifier.
    """
    if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
        raise _BlobProblem("malformed content digest")
    for suffix in (_RAW_SUFFIX, _COMPRESSED_SUFFIX):
        candidate = root / "blobs" / digest[:2] / digest[2:4] / f"{digest}{suffix}"
        if not candidate.is_file():
            continue
        try:
            size = candidate.stat().st_size
        except OSError as exc:
            raise _BlobProblem(f"unreadable blob metadata ({type(exc).__name__})") from exc
        if size > MAX_BLOB_BYTES:
            raise _BlobProblem("blob exceeds the verifier's size bound")
        try:
            data = candidate.read_bytes()
        except OSError as exc:
            raise _BlobProblem(f"unreadable blob ({type(exc).__name__})") from exc
        if len(data) > MAX_BLOB_BYTES:
            raise _BlobProblem("blob exceeds the verifier's size bound")
        if suffix == _COMPRESSED_SUFFIX:
            try:
                with zstandard.ZstdDecompressor().stream_reader(data) as reader:
                    data = reader.read(MAX_BLOB_BYTES + 1)
            except (zstandard.ZstdError, OSError, EOFError, ValueError) as exc:
                raise _BlobProblem(
                    f"undecodable compressed blob ({type(exc).__name__})"
                ) from exc
            if len(data) > MAX_BLOB_BYTES:
                raise _BlobProblem("decompressed blob exceeds the verifier's size bound")
        return data
    raise _BlobProblem("missing blob")


def _load_section(
    root: Path, sha256: str
) -> tuple[bytes | None, dict[str, Any] | None, str | None]:
    """Read and parse one section blob; the bytes come back for hashing."""
    try:
        data = _read_blob(root, sha256)
    except _BlobProblem as exc:
        return None, None, str(exc)
    try:
        value = json.loads(data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        return data, None, f"section is not UTF-8 JSON ({type(exc).__name__})"
    if not isinstance(value, dict):
        return data, None, "section is not a JSON object"
    return data, value, None


def _resolve_trust_key(trust_key: str) -> str | None:
    """A public key from a base64 string or a file path holding one.

    Accepts a raw base64 public key, a producer's key file (the JSON
    ``KeyFile`` shape, whose *public* half is the pin — the private half
    stays home), or a file holding one bare base64 key. ``None`` when
    nothing readable is there: an unreadable pin is a failed pin, never
    a skipped one.
    """
    text = trust_key.strip()
    if not text:
        return None
    if _B64_KEY_RE.fullmatch(text):
        return text
    path = Path(text)
    if not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if _B64_KEY_RE.fullmatch(content):
        return content
    try:
        raw = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    candidate = raw.get("public_key_b64") or raw.get("public_b64")
    return str(candidate) if candidate else None


def _policy_check(
    parsed_sections: dict[str, dict[str, Any]],
    trusted: RepoPolicy,
) -> tuple[CheckResult, bool]:
    """Grade the bundle against the trusted repository policy (issue #110).

    Three bindings, each a named refusal on failure:

    * **the digest door** — the signed mandate's ``repo_policy.digest``
      must be the trusted policy's canonical digest. This is the
      "policy changed between run and verification" check: the digest
      covers the declaration *and where it lived*, so changed content
      and a moved file both mismatch, by design — a bundle that names a
      digest the trusted file does not recompute was produced under a
      different policy than the reviewer is holding.
    * **the required-checks door** — every ``[tests] required`` command
      must appear in the commands or tests section as an *observed*,
      green row (the recorder journalls each required check as a
      boundary-witnessed command, and the bundle carries those rows).
      Splitting the command string with :mod:`shlex` is parsing, not
      execution — no command here runs.

    The approvals group is enforced where the runtime implements it: the
    loader's no-waiver ceiling (a file that waives the human gate is
    refused), the run boundary's bypass refusal (a policy-governed run
    cannot waive its gates with ``--mode bypass``), and the existing
    ``POLICY_REJECTED`` grading of a rejected approval row. A presence
    demand is deliberately NOT added here: the recorder's bundles carry
    no approval rows by construction, and requiring one would be a door
    the runtime does not possess.

    Returns ``(check, violated)``: ``violated`` is ``True`` only when the
    trusted file loaded and the *bundle* failed it — an input that was
    itself refused is an operator error graded ``INVALID`` upstream, not
    a policy rejection.
    """
    problems: list[str] = []
    mandate = _mapping(parsed_sections.get("mandate"))
    binding = _mapping(mandate.get("repo_policy"))
    trusted_digest = repo_policy_digest(trusted)
    if not binding:
        problems.append(
            "the bundle's mandate declares no repository policy — the run "
            "this bundle attests was not governed by one, and the trusted "
            "policy the verifier holds pins one"
        )
    else:
        recorded_digest = str(binding.get("digest") or "")
        if recorded_digest != trusted_digest:
            problems.append(
                f"the bundle's policy digest {recorded_digest[:16]}… is not the "
                f"trusted policy's {trusted_digest[:16]}… — the policy changed "
                "between run and verification (its content, or where the file "
                "lives)"
            )
        recorded_source = str(binding.get("source") or "")
        if recorded_source and trusted.source and Path(recorded_source) != trusted.source:
            problems.append(
                f"the bundle names its policy at {recorded_source}, the trusted "
                f"file lives at {trusted.source} — the origin half of the digest"
            )

    # The required-checks door: observed green rows only.
    rows: list[dict[str, Any]] = []
    for section_name in ("commands", "tests"):
        rows.extend(_rows((parsed_sections.get(section_name) or {}).get("entries")))
    for command_text in trusted.required_commands:
        try:
            argv = list(shlex.split(command_text))
        except ValueError:
            problems.append(
                f"the trusted policy's required command {command_text!r} is not "
                "splittable into an argv — the file is malformed where it "
                "matters to this door"
            )
            continue
        green = any(
            row.get("source") == "observed"
            and row.get("command") == argv
            and row.get("command_green") is True
            for row in rows
        )
        if not green:
            problems.append(
                f"the required command {command_text!r} has no observed green row "
                "in the bundle's commands/tests sections — the repository policy "
                "declares it mandatory and nothing witnessed it passing"
            )

    if problems:
        return CheckResult("policy", False, _summary(problems)), True
    return (
        CheckResult(
            "policy",
            True,
            f"the bundle was produced under the trusted repository policy "
            f"({trusted_digest[:16]}…), required checks witnessed green",
        ),
        False,
    )


def _expected_head_check(
    parsed_sections: dict[str, dict[str, Any]],
    expect_head: str,
) -> CheckResult:
    """P4-1 (A-009, the verifier side): bind the signed diff head to the
    expected commit sha.

    The expectation comes from a trusted source outside the bundle (the
    CI event's head sha, a base-ref file, a signed PR annotation or a
    dispatch input — the plan's P4-1 list); the head it is compared
    against is the diff section's ``git.head``, which rides the chain and
    the signature, so a bundle cannot relabel itself past this door
    without breaking integrity. The refusal vocabulary mirrors the
    report-side binding (``binding_check.py``'s ``cmd_check``) on
    purpose: one refusal language, two doors — the report-side door binds
    the *rendered report's* identity line, this one the signed section
    itself, and a reviewer who reads both should never meet two
    vocabularies for the same fact.

    ``expect_head`` of ``None`` means the caller asked for no binding:
    the check does not run at all (backward compatibility is the A-009
    note's own condition). Every non-None value — empty, shape-invalid,
    or simply not the bundle's head — is a failed check with a named
    reason, never a silent pass and never an exception: an operator who
    asked for commit binding gets a named verdict, not a traceback.
    The sha shapes are the two git digests (40-hex SHA-1, 64-hex SHA-256
    repositories), matched case-insensitively after a strip, exactly as
    the report-side door normalizes. ``expect_head`` is a ``str`` by the
    caller's guard (``verify_bundle`` appends this check only for a
    non-None expectation): ``None`` means no binding was requested and
    runs no door at all.
    """
    expected = expect_head.strip().lower()
    if not expected:
        return CheckResult(
            "expected-head",
            False,
            "no expected head provided: commit binding cannot be skipped -- "
            "pass a full 40/64-hex commit sha to --expect-head",
        )
    if not _FULL_SHA_RE.fullmatch(expected):
        return CheckResult(
            "expected-head",
            False,
            f"expected head is not a full 40/64-hex commit sha: {expected!r}",
        )
    diff_section = parsed_sections.get("diff") or {}
    diff_git = _mapping(diff_section.get("git"))
    head = str(diff_git.get("head") or "").strip().lower()
    if not head:
        return CheckResult(
            "expected-head",
            False,
            "bundle carries no attested git head (git was unavailable when "
            "it was built): commit binding cannot be checked",
        )
    if head != expected:
        return CheckResult(
            "expected-head",
            False,
            f"head mismatch: bundle head {head[:12]}… != expected "
            f"{expected[:12]}… -- the bundle was produced on a different "
            "commit than expected",
        )
    return CheckResult(
        "expected-head",
        True,
        f"bundle head is bound to the expected head {expected[:12]}…",
    )


def _expected_command_green(exit_code: Any) -> bool | None:
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        return exit_code == 0
    return None


def _extract_witnessed_commands(
    kind: str,
    data: bytes,
    *,
    allow_redacted_chain: bool = False,
) -> tuple[list[tuple[list[str], Any, Any]], str | None]:
    """Parse and validate an evidence blob, returning witnessed (command, exit_code, state) rows.

    Returns ``(witnessed_rows, error_reason)``. Only the three supported evidence
    kinds are accepted; unsupported kinds, malformed payloads, and broken
    ``paa-record/1`` hash chains fail closed with an explicit reason string.
    """
    if kind not in _SUPPORTED_OBSERVED_EVIDENCE_KINDS:
        return [], f"unsupported evidence kind {kind!r} for observed row"

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return [], f"{kind} blob is not valid UTF-8"

    if kind == _RECORD_SCHEMA:
        # Event lines are separated by "\n" alone, the way the recorder
        # writes and reads them (record.py's _scan_events): canonical_json
        # is ensure_ascii=False, so U+0085/U+2028/U+2029 ride a JSON string
        # literally, and a str.splitlines() split would cut such an honest
        # line mid-JSON (#298). The trailing empty line a final "\n" leaves
        # behind is dropped, and interior blank lines are skipped below —
        # the recorder's own reader behaves the same way.
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines = lines[:-1]
        if not lines:
            return [], "paa-record/1 blob is empty"
        prev_sha = _RECORD_GENESIS
        expected_seq = 0
        witnessed: list[tuple[list[str], Any, Any]] = []
        for idx, raw_line in enumerate(lines):
            if not raw_line.strip():
                continue
            try:
                ev = json.loads(raw_line)
            except (json.JSONDecodeError, ValueError, RecursionError):
                return [], f"paa-record/1 line {idx} is not valid JSON"
            if not isinstance(ev, dict):
                return [], f"paa-record/1 line {idx} is not a JSON object"
            # A JSON escape can carry a lone surrogate into a str that UTF-8
            # cannot encode, and the digest is UTF-8 bytes over the envelope;
            # the manifest door's walk guards the manifest, not blob text.
            # Checked here, before the chain branch, so the refusal is the
            # same under redaction (where the digest is not recomputed). The
            # recorder replaces such text before hashing, so an honest line
            # never reaches it.
            if not _encodable(ev):
                return [], (
                    f"paa-record/1 line {idx} carries text that cannot be "
                    "encoded as UTF-8 or is nested too deeply"
                )
            if ev.get("schema") != _RECORD_SCHEMA:
                return [], f"paa-record/1 line {idx} has wrong schema {ev.get('schema')!r}"
            # A str test precedes the set membership: an unhashable ``kind``
            # (a JSON array or object) would otherwise raise on ``in`` and turn
            # the verdict into an exception instead of a named refusal.
            event_kind = ev.get("kind")
            if not isinstance(event_kind, str) or event_kind not in _RECORD_EVENT_KINDS:
                return [], f"paa-record/1 line {idx} has unknown event kind {event_kind!r}"
            seq = ev.get("seq")
            if not isinstance(seq, int) or isinstance(seq, bool) or seq != expected_seq:
                return [], f"paa-record/1 line {idx} has bad seq {seq!r}"
            expected_seq += 1
            missing_env = [k for k in _RECORD_ENVELOPE if k not in ev]
            if missing_env or not isinstance(ev.get("sha256"), str) or not ev.get("sha256"):
                return [], f"paa-record/1 line {idx} missing required envelope field(s)"
            if not allow_redacted_chain:
                if ev.get("prev") != prev_sha:
                    return [], f"paa-record/1 line {idx} prev link does not match chain"
                envelope = {k: ev.get(k) for k in _RECORD_ENVELOPE}
                expected_sha = hashlib.sha256(
                    canonical_json(envelope).encode("utf-8")
                ).hexdigest()
                if ev.get("sha256") != expected_sha:
                    return [], f"paa-record/1 line {idx} sha256 does not match envelope"
                prev_sha = expected_sha
            if event_kind == "tool_result":
                ev_data = ev.get("data")
                if isinstance(ev_data, dict) and ev_data.get("tool") == "bash":
                    argv = ev_data.get("argv")
                    if isinstance(argv, list) and all(isinstance(p, str) for p in argv):
                        state = "tool_executed" if ev_data.get("ok") else "tool_failed"
                        witnessed.append((list(argv), ev_data.get("exit_code"), state))
        if expected_seq == 0:
            return [], "paa-record/1 blob is empty"
        return witnessed, None

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return [], f"{kind} blob is not valid JSON"
    if not isinstance(payload, dict):
        return [], f"{kind} blob is not a JSON object"

    if kind == _OBSERVE_SCHEMA:
        run = _mapping(payload.get("run"))
        child = _mapping(payload.get("child"))
        classification = _mapping(payload.get("classification"))
        if (
            payload.get("schema") != _OBSERVE_SCHEMA
            or payload.get("phase") != "final"
            or run.get("evidence_tier") != "T1"
            or run.get("resume") != "none"
            or not isinstance(run.get("run_id"), str)
            or not run.get("run_id")
        ):
            return [], "paa-observe-bundle/1 blob failed schema validation"
        cmd = run.get("command")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(p, str) for p in cmd):
            return [], "paa-observe-bundle/1 blob has invalid run.command"
        return [(list(cmd), child.get("exit_code"), classification.get("state"))], None

    # improve-validation/1
    version = payload.get("v")
    if (
        isinstance(version, bool)
        or version != 1
        or payload.get("kind") != _IMPROVE_VALIDATION_SCHEMA
    ):
        return [], "improve-validation/1 blob failed schema validation"
    cmd_obj = payload.get("command")
    if not isinstance(cmd_obj, dict):
        return [], "improve-validation/1 blob missing command object"
    argv = cmd_obj.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(p, str) for p in argv):
        return [], "improve-validation/1 blob has invalid command.argv"
    return [(list(argv), cmd_obj.get("exit_code"), None)], None


def _same_scalar(a: Any, b: Any) -> bool:
    """Exact type-and-value equality so ``bool`` never aliases ``int`` (True != 1)."""
    return type(a) is type(b) and bool(a == b)


def _valid_exit_code(value: Any) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool))


def _check_row_against_witnessed(
    kind: str,
    witnessed: list[tuple[list[str], Any, Any]],
    row: Mapping[str, Any],
) -> str | None:
    cmd = row.get("command")
    exit_code = row.get("exit_code")
    state = row.get("state")

    if not _valid_exit_code(exit_code):
        return f"observed row has invalid exit_code {exit_code!r}"

    if "command_green" in row:
        expected_green = _expected_command_green(exit_code)
        if not _same_scalar(row.get("command_green"), expected_green):
            return (
                f"command_green={row.get('command_green')!r} disagrees with "
                f"exit_code={exit_code!r}"
            )

    if not isinstance(cmd, list) or not all(isinstance(p, str) for p in cmd):
        return f"observed row has invalid command {cmd!r}"

    cmd_list = list(cmd)
    matched = any(
        w_cmd == cmd_list and _same_scalar(w_exit, exit_code) and _same_scalar(w_state, state)
        for w_cmd, w_exit, w_state in witnessed
    )
    if not matched:
        return (
            f"observed row (command={cmd!r}, exit_code={exit_code!r}, state={state!r}) "
            f"is not witnessed by cited {kind} evidence"
        )
    return None


def validate_observed_row_against_evidence(
    kind: str,
    data: bytes,
    row: Mapping[str, Any],
    *,
    allow_redacted_chain: bool = False,
) -> str | None:
    """Verify one ``source: observed`` row matches its cited evidence blob.

    Returns ``None`` on match, or a human-readable defect description on mismatch.
    Shared by :func:`paa.attest.bundle.build_bundle` and :func:`verify_bundle`
    so the producer and offline verifier enforce the exact same contract (#298).
    """
    witnessed, err = _extract_witnessed_commands(
        kind, data, allow_redacted_chain=allow_redacted_chain
    )
    if err is not None:
        return err
    return _check_row_against_witnessed(kind, witnessed, row)


def evidence_chain_defect(kind: str, data: bytes) -> str | None:
    """Why ``data`` is not a sound evidence blob, its chain checked in FULL.

    The producer's instrument for evidence it is about to *redact*: redaction
    rewrites bytes inside the digests the chain is made of, so the redacted
    copy can no longer be chain-checked — neither by :func:`build_bundle`
    nor offline. The builder holds the original, and must prove its chain
    here before discarding it (#298); otherwise a tampered flight record
    that happens to carry a redactable secret rides into the bundle
    unchecked, and redaction becomes a downgrade of the evidence rather
    than a disclosure on top of it. Never relaxes the chain: a blob the
    original of which does not verify is not made trustworthy by scrubbing.

    Returns ``None`` when the blob is sound; an unsupported kind is a defect.
    """
    _, err = _extract_witnessed_commands(kind, data, allow_redacted_chain=False)
    return err


def _redacted_evidence_digests(redaction_raw: object) -> frozenset[str]:
    """Return the signed set of evidence blob digests rewritten by redaction."""
    if not isinstance(redaction_raw, dict):
        return frozenset()
    digests = redaction_raw.get("redacted_evidence_digests")
    if not isinstance(digests, list):
        return frozenset()
    return frozenset(d for d in digests if isinstance(d, str) and d)


def _consistency_check(
    bundle_dir: Path,
    parsed_sections: dict[str, dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    *,
    redacted_digests: frozenset[str] = frozenset(),
) -> CheckResult:
    """Cross-check embedded evidence against the attested identity and rows.

    Two jobs, one door — both compare a *claim* in the signed sections to
    the bytes of a blob the bundle carries:

    * **Observe bundles vs. the attested diff** — the spec's §4.2 step 4:
      *test records refer to the same final workspace/diff/commit
      identity*. For each ``paa-observe-bundle/1`` evidence blob the
      verifier recomputes the identity the run ended on — its workspace, the
      git head it finished at, and the file count it saw — and compares each
      to the diff section's. A test bundle that witnessed a *different*
      final tree than the one attested fails this door, so "these tests ran
      against this change" is a checked fact rather than a claim.
    * **Observed rows vs. their cited evidence (#298)** — every
      ``source: observed`` row in the commands and tests sections must be
      *witnessed* by the blob its ``evidence_sha256`` names: the same argv,
      the same exit code, the same state, each by exact type (``True`` never
      passes for ``1``), with ``command_green`` agreeing with the exit code.
      The cited blob is parsed under the kind its signed evidence row
      declares; an unsupported kind, a malformed payload, or a broken
      ``paa-record/1`` chain is a refusal, never a skip. A digest declared
      under two kinds is refused outright: a row cannot say which artifact
      it cites, and nothing may decide on its behalf.

    The blobs are read through the same bounded, read-only path as every
    other payload (``MAX_BLOB_BYTES``), and only ``json.loads`` is applied
    to them — a bundle's embedded commands are never executed (§4.2
    security rule). Evidence rows that are not observe bundles (the
    recorder's ``paa-record/1`` flight records) carry no comparable
    workspace identity and are skipped by the first job only, on the signed
    kind and before the parse; the second job parses them as the JSONL they
    are, one event per line. No parse failure is ever a skip. The
    observed-row refusals for an undeclared citation or an unreadable blob
    repeat what the integrity door already refuses; both doors report, so
    the refusal stands even when this door is run on its own.
    """
    diff_section = parsed_sections.get("diff") or {}
    diff_git = _mapping(diff_section.get("git"))
    diff_head = diff_git.get("head")
    diff_manifest = _mapping(diff_section.get("manifest"))
    diff_count = diff_manifest.get("count")
    diff_workspace = str(diff_section.get("workspace") or "")

    problems: list[str] = []
    compared = 0
    for row in evidence_rows:
        digest = str(row.get("sha256") or "")
        run_id = str(row.get("run_id") or "")
        kind = str(row.get("kind") or "")
        if kind and kind != _OBSERVE_SCHEMA:
            # Not an observe bundle (the recorder's ``paa-record/1`` flight
            # record above all): it carries no workspace/git identity to
            # compare, so it is not this door's subject — skipped, never
            # failed. The kind is signed (it rides the evidence section,
            # inside the chain and the signature), so a row cannot relabel
            # itself out of the cross-check without breaking the bundle.
            continue
        try:
            data = _read_blob(bundle_dir, digest)
        except _BlobProblem as exc:
            problems.append(f"evidence:{run_id}: unreadable ({exc})")
            continue
        try:
            observed = json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError):
            problems.append(f"evidence:{run_id}: not UTF-8 JSON")
            continue
        if not isinstance(observed, dict) or observed.get("schema") != _OBSERVE_SCHEMA:
            # The row claimed to be (or defaulted to) an observe bundle but
            # the bytes are not one: that is a consistency failure, not a
            # skip — a lying row is exactly what this door exists to catch.
            problems.append(
                f"evidence:{run_id}: not a {_OBSERVE_SCHEMA} blob as its row claims"
            )
            continue
        compared += 1
        obs_run = _mapping(observed.get("run"))
        obs_git = _mapping(observed.get("git"))
        obs_head = obs_git.get("head_after")
        obs_manifest = _mapping(observed.get("manifest"))
        obs_count = obs_manifest.get("after_count")
        obs_workspace = str(obs_run.get("workspace") or "")

        drift: list[str] = []
        if diff_workspace and obs_workspace and obs_workspace != diff_workspace:
            drift.append("the run's workspace is not the attested workspace")
        if diff_head and obs_head and obs_head != diff_head:
            drift.append(
                f"run head {str(obs_head)[:12]}… != attested head {str(diff_head)[:12]}…"
            )
        if (
            isinstance(diff_count, int)
            and isinstance(obs_count, int)
            and obs_count != diff_count
        ):
            drift.append(f"run saw {obs_count} files, diff attests {diff_count}")
        if drift:
            problems.append(f"evidence:{run_id}: " + "; ".join(drift))

    # Issue #298: verify every source='observed' command/test row against its
    # cited evidence blob's witnessed events/records (command, exit_code, state,
    # command_green), rejecting unsupported evidence kinds.
    evidence_by_digest: dict[str, dict[str, Any]] = {}
    conflicting_digests: set[str] = set()
    for erow in evidence_rows:
        edigest = str(erow.get("sha256") or "")
        if not edigest:
            continue
        existing_row = evidence_by_digest.get(edigest)
        if existing_row is not None:
            existing_kind = str(existing_row.get("kind") or _OBSERVE_SCHEMA)
            new_kind = str(erow.get("kind") or _OBSERVE_SCHEMA)
            if existing_kind != new_kind:
                conflicting_digests.add(edigest)
                problems.append(
                    f"evidence digest {edigest[:12]!r} declared with conflicting kinds "
                    f"({existing_kind!r} vs {new_kind!r})"
                )
        else:
            evidence_by_digest[edigest] = erow

    parsed_cache: dict[tuple[str, str], tuple[list[tuple[list[str], Any, Any]], str | None]] = {}
    observed_checked = 0
    for section_name in ("commands", "tests"):
        entries = _rows((parsed_sections.get(section_name) or {}).get("entries"))
        for idx, crow in enumerate(entries):
            if crow.get("source") != "observed":
                continue
            observed_checked += 1
            ref = str(crow.get("evidence_sha256") or "")
            if ref in conflicting_digests:
                continue
            cited_erow = evidence_by_digest.get(ref)
            if cited_erow is None:
                problems.append(
                    f"{section_name}[{idx}]: observed row cites undeclared evidence {ref[:12]!r}"
                )
                continue
            ekind = str(cited_erow.get("kind") or _OBSERVE_SCHEMA)
            cache_key = (ref, ekind)
            if cache_key not in parsed_cache:
                try:
                    blob_bytes = _read_blob(bundle_dir, ref)
                except _BlobProblem as exc:
                    parsed_cache[cache_key] = ([], f"unreadable evidence blob ({exc})")
                else:
                    parsed_cache[cache_key] = _extract_witnessed_commands(
                        ekind,
                        blob_bytes,
                        allow_redacted_chain=ref in redacted_digests,
                    )
            witnessed, parse_err = parsed_cache[cache_key]
            if parse_err is not None:
                problems.append(f"{section_name}[{idx}]: {parse_err}")
                continue
            defect = _check_row_against_witnessed(ekind, witnessed, crow)
            if defect is not None:
                problems.append(f"{section_name}[{idx}]: {defect}")

    if problems:
        return CheckResult("consistency", False, _summary(problems))
    if compared == 0 and observed_checked == 0:
        return CheckResult(
            "consistency",
            True,
            "no embedded observe bundles to cross-check (not applicable)",
        )
    if compared == 0:
        return CheckResult(
            "consistency",
            True,
            f"{observed_checked} observed row(s) match their cited evidence payloads",
        )
    if observed_checked > 0:
        return CheckResult(
            "consistency",
            True,
            f"{compared} embedded observe bundle(s) match the attested identity; "
            f"{observed_checked} observed row(s) match their cited evidence payloads",
        )
    return CheckResult(
        "consistency",
        True,
        f"{compared} embedded observe bundle(s) match the attested identity",
    )


def _redaction_check(redaction_raw: object) -> tuple[CheckResult, list[str]]:
    """Validate the signed redaction summary and derive its warnings.

    The summary rides the signed header, so a *tampered* ledger breaks the
    signature before this door ever runs; what this door catches is a
    *producer-side* inconsistency that was signed as-is — an omission
    entry citing a rule the manifest never declared, a target outside the
    closed vocabulary, a foreign schema tag. Those refuse by name: a
    summary a reader cannot interpret is the same failure mode as an
    anonymous evidence row.

    Returns the named check plus the warnings the summary owes the
    reviewer: the omissions are disclosed, and the absence of redacted
    material is stated as *omitted by rule*, never as proof that no
    activity occurred. An absent block (no rules supplied at build) runs
    no door at all — the pre-#111 verdict shape is unchanged.
    """
    block = _mapping(redaction_raw)
    problems: list[str] = []
    if redaction_raw is None or not isinstance(redaction_raw, dict):
        problems.append("the redaction summary is not a JSON object")
        block = {}
    if block.get("schema") != _REDACTION_SCHEMA:
        problems.append(
            f"the redaction summary's schema is not {_REDACTION_SCHEMA!r}"
        )
    if block.get("v") != _REDACTION_V:
        problems.append("the redaction summary's version is not 1")
    rules = block.get("rules")
    declared_ids: set[str] = set()
    if not isinstance(rules, list) or not rules:
        problems.append("the redaction summary declares no rules")
    else:
        for item in rules:
            rule = _mapping(item)
            rule_id = str(rule.get("id") or "")
            target = str(rule.get("target") or "")
            if not rule_id:
                problems.append("a declared redaction rule carries no id")
            elif rule_id in declared_ids:
                problems.append(f"redaction rule id {rule_id[:24]!r} is declared twice")
            else:
                declared_ids.add(rule_id)
            if target not in _REDACTION_TARGETS:
                problems.append(
                    f"rule {rule_id[:24]!r} targets {target[:24]!r}, outside the "
                    "closed vocabulary"
                )
    omissions = block.get("omissions")
    omission_rows = _rows(omissions) if isinstance(omissions, list) else []
    if not isinstance(omissions, list):
        problems.append("the omission ledger is not an array")
    else:
        for entry in omission_rows:
            rule_id = str(entry.get("rule") or "")
            target = str(entry.get("target") or "")
            if rule_id and rule_id not in declared_ids:
                problems.append(
                    f"an omission cites rule {rule_id[:24]!r}, which the "
                    "summary does not declare"
                )
            if target and target not in _REDACTION_TARGETS:
                problems.append(
                    f"an omission targets {target[:24]!r}, outside the closed "
                    "vocabulary"
                )
            if not rule_id or not str(entry.get("where") or ""):
                problems.append("an omission entry carries no rule or no where")
            matches = entry.get("matches")
            if not isinstance(matches, int) or isinstance(matches, bool) or matches < 0:
                problems.append("an omission entry carries a non-count 'matches'")
    if problems:
        return CheckResult("redaction", False, _summary(problems)), []
    rule_ids = [str(_mapping(item).get("id") or "") for item in rules or []]
    total = sum(
        int(entry.get("matches") or 0) for entry in omission_rows
    )
    warnings: list[str] = []
    if omission_rows:
        shown = ", ".join(rule_ids[:5]) + (
            f" (+{len(rule_ids) - 5} more)" if len(rule_ids) > 5 else ""
        )
        warnings.append(
            f"evidence was redacted before signing: {len(omission_rows)} "
            f"omission(s) ({total} replacement(s)) under {len(rule_ids)} "
            f"rule(s) ({shown}); the redacted material is omitted by rule — "
            "its absence is not proof that no activity occurred"
        )
    detail = (
        f"{len(rule_ids)} rule(s) in force, {len(omission_rows)} omission(s) "
        "recorded"
        if omission_rows
        else f"{len(rule_ids)} rule(s) in force, no omissions recorded"
    )
    return CheckResult("redaction", True, detail), warnings


def _derive_state(
    ok: bool,
    warnings: tuple[str, ...],
    approval_entries: list[dict[str, Any]],
    parsed_sections: dict[str, dict[str, Any]],
    evidence_rows: list[dict[str, Any]],
    bundle_dir: Path,
    policy_violated: bool = False,
) -> str:
    """Project the checks and warnings onto the spec's §6.3 report state.

    The grade never exceeds the weakest required component (§3.2), so the
    precedence is the honest one: a broken byte (``INVALID``) outranks
    everything, because a policy or evidence signal in an artifact that does
    not verify is itself untrustworthy; a bundle that violates the trusted
    repository policy (``POLICY_REJECTED``, issue #110) is a definite
    negative with an intact artifact — the bytes verify, the policy says no;
    a recorded policy denial (``POLICY_REJECTED``) is a definite negative;
    an unreconciled side effect (``UNKNOWN_OUTCOME``) is uncertainty;
    missing required evidence (``INCOMPLETE``) is a gap; and only an intact
    bundle with no caveat is ``VERIFIED``. A T1-only or all-asserted run is
    ``VERIFIED_WITH_WARNINGS``, never a bare green ``VERIFIED`` — the
    forbidden-failure fix.
    """
    if not ok:
        return STATE_POLICY_REJECTED if policy_violated else STATE_INVALID
    # A recorded rejection is a policy denial the run is graded on, even
    # though the bundle is intact (the format records rejections, never
    # refuses them).
    if any(entry.get("decision") == "rejected" for entry in approval_entries):
        return STATE_POLICY_REJECTED
    # An embedded observe bundle whose child was killed mid-run and left the
    # workspace changed is an effect that may have occurred and cannot be
    # reconciled.
    for row in evidence_rows:
        digest = str(row.get("sha256") or "")
        try:
            data = _read_blob(bundle_dir, digest)
            observed = json.loads(data.decode("utf-8"))
        except (_BlobProblem, json.JSONDecodeError, UnicodeDecodeError, ValueError,
                RecursionError):
            continue
        if not isinstance(observed, dict) or observed.get("schema") != _OBSERVE_SCHEMA:
            continue
        classification = _mapping(observed.get("classification"))
        if (
            classification.get("state")
            in ("signalled", "timed_out", "resource_killed")
            and classification.get("workspace_changed") is True
        ):
            return STATE_UNKNOWN_OUTCOME
    # The full file manifest is a required piece of the exact-binding
    # evidence; a truncated one is missing required evidence.
    diff_manifest = _mapping((parsed_sections.get("diff") or {}).get("manifest"))
    if diff_manifest.get("truncated") is True:
        return STATE_INCOMPLETE
    if warnings:
        return STATE_VERIFIED_WITH_WARNINGS
    return STATE_VERIFIED


def verify_bundle(
    bundle_dir: Path,
    *,
    trust_key: str | None = None,
    workspace: Path | None = None,
    expect_head: str | None = None,
    policy: Path | None = None,
) -> VerificationResult:
    """Verify one attested change bundle, offline, against its own bytes.

    ``trust_key`` is a public key in base64 (or the path of a key file
    / public-key file carrying one); when given, the embedded key must
    match it or the ``key`` check fails. ``workspace`` adds the
    checkout-equivalence check. ``expect_head`` (P4-1) adds the
    commit-binding door: the signed diff head must carry exactly this
    sha, so *a valid bundle for the wrong run is refused by name*.
    ``None`` (the default) runs no binding — the historical verdict is
    unchanged. None of the arguments reaches for a database.

    ``policy`` (issue #110) is the trusted repository policy — the
    ``.paa/policy.toml`` a reviewer holds, against which the bundle is
    graded. It is an *explicit trusted input*, never discovered: the
    verifier loads it with the strict loader (a refused file is a named
    failed check, fail closed), pins the bundle to it three ways — the
    signed mandate's ``repo_policy.digest`` must be the trusted policy's
    canonical digest (the "policy changed between run and verification"
    door), the policy's single trust root pins the signer like a second
    ``--trust``, and every required command must appear as an observed
    green row — and applies the policy's exclusions to the workspace
    equivalence check so the comparison is like-for-like with the
    manifests the producer captured. Loading a TOML file and splitting
    its command strings is the whole capability this door adds: no
    network, no command execution, no settings, no store.
    """
    checks: list[CheckResult] = []
    manifest_path = bundle_dir / "manifest.json"

    # -- the manifest door ---------------------------------------------------
    try:
        loaded: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        return VerificationResult(
            ok=False,
            checks=(
                CheckResult(
                    "manifest",
                    False,
                    f"manifest.json unreadable ({type(exc).__name__})",
                ),
            ),
        )
    if not isinstance(loaded, dict):
        return VerificationResult(
            ok=False,
            checks=(CheckResult("manifest", False, "manifest.json is not an object"),),
        )
    raw: dict[str, Any] = loaded
    if not _encodable(raw):
        return VerificationResult(
            ok=False,
            checks=(
                CheckResult(
                    "manifest",
                    False,
                    "manifest contains text that cannot be encoded as UTF-8 "
                    "or is too deeply nested",
                ),
            ),
        )
    if raw.get("schema") != ATTEST_SCHEMA:
        return VerificationResult(
            ok=False,
            checks=(
                CheckResult(
                    "manifest",
                    False,
                    f"not a {ATTEST_SCHEMA} manifest (schema tag refused)",
                ),
            ),
        )
    if raw.get("phase") != "final":
        return VerificationResult(
            ok=False,
            checks=(
                CheckResult(
                    "manifest",
                    False,
                    "phase is not final: a started manifest is the builder's "
                    "crash marker, not a bundle — nothing verifies",
                ),
            ),
        )
    checks.append(
        CheckResult(
            "manifest",
            True,
            "paa-attest-bundle/1, final, id "
            f"{str(raw.get('bundle_id') or '')[:24]}",
        )
    )

    # -- parse the signed structure, refusing every hostile shape -----------
    sections_raw = raw.get("sections")
    sections_shape_ok = isinstance(sections_raw, list)
    sections_declared: list[tuple[str, str]] = []
    if sections_shape_ok:
        for item in sections_raw or []:
            if not isinstance(item, dict):
                sections_shape_ok = False
                continue
            sections_declared.append(
                (str(item.get("name") or ""), str(item.get("sha256") or ""))
            )

    blobs_raw = raw.get("blobs")
    blobs_shape_ok = isinstance(blobs_raw, list)
    blob_problems: list[str] = []
    declared_pairs: set[tuple[str, str]] = set()
    if not blobs_shape_ok:
        blob_problems.append("blob index is not an array")
    else:
        for item in blobs_raw or []:
            if not isinstance(item, dict):
                blob_problems.append("blob entry is not an object")
                continue
            digest = str(item.get("sha256") or "")
            role = str(item.get("role") or "?")
            try:
                data = _read_blob(bundle_dir, digest)
            except _BlobProblem as exc:
                blob_problems.append(f"{role}: {exc} {digest[:12]}")
                continue
            if hashlib.sha256(data).hexdigest() != digest:
                blob_problems.append(f"{role}: content does not hash to its name")
                continue
            declared_bytes = item.get("bytes")
            if declared_bytes != len(data):
                blob_problems.append(f"{role}: declared size does not match the blob")
            if (digest, role) in declared_pairs:
                blob_problems.append(f"{role}: duplicate blob index entry")
            declared_pairs.add((digest, role))

    parsed_sections: dict[str, dict[str, Any]] = {}
    for name, digest in sections_declared:
        _, parsed, problem = _load_section(bundle_dir, digest)
        if parsed is not None:
            parsed_sections[name] = parsed
        elif problem:
            blob_problems.append(f"section:{name}: {problem}")

    # The signed section digests and evidence rows are the authority for
    # which blobs may be indexed. An index that omits one, adds one, or
    # relabels one is a different artifact even when its own entries hash.
    # A digest can legitimately appear under two section roles (two empty
    # sections, for instance), so the authority is the (digest, role) pair,
    # not a digest-keyed dict that would silently overwrite the first role.
    expected_pairs = {
        (digest, f"section:{name}") for name, digest in sections_declared
    }
    evidence_digests: set[str] = set()
    evidence_rows = _rows((parsed_sections.get("evidence") or {}).get("bundles"))
    for row in evidence_rows:
        digest = str(row.get("sha256") or "")
        run_id = str(row.get("run_id") or "")
        if _HEX64_RE.fullmatch(digest) and run_id:
            # A row may name its own index role (the recorder's flight
            # records are evidence:record:<run>, not observe bundles); a
            # row without one is an observe row — the format's original
            # and still only builder-populated door.
            role = str(row.get("index_role") or "")
            if role:
                if not _EVIDENCE_ROLE_RE.fullmatch(role):
                    blob_problems.append(
                        f"evidence:{run_id}: malformed index_role {role[:48]!r}"
                    )
                else:
                    expected_pairs.add((digest, role))
            else:
                expected_pairs.add((digest, f"evidence:observe:{run_id}"))
            evidence_digests.add(digest)
    for section_name in ("commands", "tests"):
        for row in _rows((parsed_sections.get(section_name) or {}).get("entries")):
            ref = str(row.get("evidence_sha256") or "")
            if ref and ref not in evidence_digests:
                blob_problems.append(
                    f"{section_name}: cites undeclared evidence {ref[:12]}"
                )
    for digest, role in sorted(expected_pairs - declared_pairs):
        blob_problems.append(f"{role}: signed blob missing from index {digest[:12]}")
    for digest, role in sorted(declared_pairs - expected_pairs):
        blob_problems.append(f"{role}: unreferenced blob in index {digest[:12]}")

    if blob_problems:
        checks.append(CheckResult("blobs", False, _summary(blob_problems)))
    else:
        checks.append(
            CheckResult(
                "blobs",
                True,
                f"{len(declared_pairs)} signed index entries match their bytes",
            )
        )

    # -- the chain door ------------------------------------------------------
    names = [name for name, _ in sections_declared]
    if not sections_shape_ok or names != list(SECTION_ORDER):
        checks.append(
            CheckResult(
                "chain",
                False,
                f"sections are {names}, not the fixed order {list(SECTION_ORDER)}",
            )
        )
    else:
        recomputed = chain_steps(sections_declared)
        if recomputed[-1] != raw.get("chain_root"):
            checks.append(
                CheckResult(
                    "chain",
                    False,
                    "re-walked root does not match the declared chain_root",
                )
            )
        elif recomputed != (raw.get("chain") or []):
            checks.append(CheckResult("chain", False, "chain steps do not match the walk"))
        else:
            checks.append(CheckResult("chain", True, "root reproduced from sections"))

    # -- the signature door --------------------------------------------------
    signature = _mapping(raw.get("signature"))
    claims = _mapping(signature.get("claims"))
    claim_algorithm = str(claims.get("algorithm") or "")
    claim_key_id = str(claims.get("key_id") or "")
    claim_public = str(claims.get("public_key_b64") or "")
    try:
        recomputed_key_id = (
            hashlib.sha256(claim_public.encode("ascii")).hexdigest()
            if claim_public
            else ""
        )
    except UnicodeEncodeError:
        recomputed_key_id = ""
    claims_consistent = (
        claim_algorithm in ("ed25519", "hmac-dev-fallback")
        and signature.get("algorithm") == claim_algorithm
        and signature.get("key_id") == claim_key_id
        and signature.get("public_key_b64") == claim_public
        and claim_key_id == recomputed_key_id
    )
    signed_header: dict[str, Any] = {
        "schema": raw.get("schema"),
        "bundle_id": raw.get("bundle_id"),
        "created_at": raw.get("created_at"),
        "tool_version": raw.get("tool_version"),
        "sections": raw.get("sections") if sections_shape_ok else [],
        "chain_root": raw.get("chain_root"),
        # Both of these were unsigned once; a reviewer could edit them
        # without breaking the signature. They are part of the signed
        # bytes now, so a claim cannot be swapped after the fact.
        "blobs": raw.get("blobs") if blobs_shape_ok else [],
        "notes": _mapping(raw.get("notes")),
        "signature_claims": claims,
    }
    # The signed redaction summary (#111): inside the signed bytes exactly
    # when the manifest carries it. A rule-less bundle has no key at all,
    # so this recomputation stays byte-identical to the pre-#111 form for
    # every existing bundle; a manifest that grows a redaction block (or
    # loses one) after signing breaks ``signed_over`` here.
    if "redaction" in raw:
        signed_header["redaction"] = raw.get("redaction")
    signed_bytes = canonical_json(signed_header).encode("utf-8")
    signed_over = hashlib.sha256(signed_bytes).hexdigest()
    signature_problems: list[str] = []
    if not claims_consistent:
        signature_problems.append("signature claims disagree with the signed claims")
    if str(signature.get("signed_over") or "") != signed_over:
        signature_problems.append("signed_over does not match the signed header")
    # P3-drill fix-on-touch (Track B honesty): a missing ed25519 backend is
    # NOT a signature that "does not verify" — on a clean machine without
    # the cryptography extra, the old refusal stated a falsehood (the
    # signature does verify; the BACKEND is absent). The named truth:
    # the signature cannot be checked HERE, and installing the extra is
    # the act that makes the check possible. Still fail-closed — an
    # unverifiable signature is never a green verdict.
    ed25519_backend_absent = claim_algorithm == "ed25519" and not signing_is_secure()
    if not verify_attestation_signature(
        signed_bytes,
        str(signature.get("value_b64") or ""),
        claim_public,
        claim_algorithm,
    ):
        if ed25519_backend_absent:
            signature_problems.append(
                "the ed25519 signing backend is unavailable (install the "
                "cryptography extra, e.g. paa[attest]): the signature cannot "
                "be checked on this machine — refuse, never guess"
            )
        else:
            signature_problems.append(
                "signature does not verify under the declared algorithm "
                f"({claim_algorithm or 'unlabelled'})"
            )
    if signature_problems:
        checks.append(CheckResult("signature", False, _summary(signature_problems)))
    else:
        checks.append(
            CheckResult(
                "signature",
                True,
                f"{claim_algorithm} over the signed header holds",
            )
        )

    # -- the trusted policy (issue #110): loaded once, before every door that
    # -- consults it (the key pin, the policy binding, the exclusions) ------
    trusted: RepoPolicy | None = None
    policy_violated = False
    if policy is not None:
        try:
            trusted = load_repo_policy(policy)
        except RepoPolicyMissing as exc:
            checks.append(
                CheckResult(
                    "policy",
                    False,
                    f"no trusted policy file at {exc.path} — an explicit policy "
                    "input is a pin, and a missing pin is a failed check, "
                    "never a skipped one",
                )
            )
        except RepoPolicyRefusal as exc:
            checks.append(
                CheckResult(
                    "policy",
                    False,
                    "the trusted policy file is refused: "
                    + "; ".join(exc.reasons),
                )
            )

    # -- the key door --------------------------------------------------------
    # Every origin pin in force — the operator's ``--trust`` and, when a
    # trusted policy is loaded, the policy's single approved trust root —
    # must be the embedded key. Two pins that disagree with each other
    # fail the door too: a reviewer pinning one key while the repo's
    # policy approves another is a disagreement, not a coincidence.
    key_problems: list[str] = []
    pins: list[tuple[str, str]] = []
    if trust_key is None and trusted is None:
        checks.append(
            CheckResult(
                "key",
                True,
                "self-asserted key (no --trust pin supplied): integrity is "
                "checked, origin is not claimed",
            )
        )
    else:
        if trust_key is not None:
            pinned = _resolve_trust_key(trust_key)
            if pinned is None:
                key_problems.append("could not read a public key from the pin")
            else:
                pins.append(("the --trust pin", pinned))
        if trusted is not None:
            # [trust] roots — the policy's approved signer, pinned exactly
            # like --trust. Unresolvable material is a failed pin, never a
            # skipped one (the door's own rule).
            policy_root = _resolve_trust_key(trusted.trust_root)
            if policy_root is None:
                key_problems.append(
                    "the repository policy's trust root is not a readable "
                    "public key — the pin is refused, never skipped"
                )
            else:
                pins.append(("the policy's trust root", policy_root))
        for label, value in pins:
            if value != claim_public:
                key_problems.append(
                    f"embedded key is not {label}: intact bundle, wrong signer"
                )
        if key_problems:
            checks.append(CheckResult("key", False, _summary(key_problems)))
        else:
            if trusted is not None and trust_key is None:
                checks.append(
                    CheckResult(
                        "key",
                        True,
                        "embedded key is the repository policy's approved trust "
                        "root",
                    )
                )
            elif trusted is not None:
                checks.append(
                    CheckResult(
                        "key",
                        True,
                        "embedded key is the pinned key and the repository "
                        "policy's approved trust root",
                    )
                )
            else:
                checks.append(CheckResult("key", True, "embedded key is the pinned key"))

    # -- the policy door (issue #110): the bundle graded against the trusted
    # -- file — digest binding, required checks, approvals ---------------------
    if policy is not None and trusted is not None:
        policy_check, policy_violated = _policy_check(parsed_sections, trusted)
        checks.append(policy_check)

    # -- the workspace door (optional) ---------------------------------------
    if workspace is not None:
        # The policy's exclusions apply here too (issue #110): the producer
        # captured both manifests under the predicate, so the reviewer's
        # checkout walk must filter the same paths or every excluded file
        # reads as drift.
        exclude = exclusion_matcher(trusted.exclusions) if trusted is not None else None
        checks.append(
            _workspace_check(bundle_dir, sections_declared, workspace, exclude=exclude)
        )

    # -- the consistency door: evidence bound to the attested identity -------
    checks.append(
        _consistency_check(
            bundle_dir,
            parsed_sections,
            evidence_rows,
            redacted_digests=_redacted_evidence_digests(raw.get("redaction")),
        )
    )

    # -- the expected-head door (P4-1): the signed identity bound to the run --
    if expect_head is not None:
        checks.append(_expected_head_check(parsed_sections, expect_head))

    # -- the redaction door (#111): the signed omission ledger ---------------
    # Runs only when the manifest carries a redaction block — a rule-less
    # bundle keeps the pre-#111 verdict shape, check-for-check.
    redaction_warnings: list[str] = []
    if "redaction" in raw:
        redaction_check, redaction_warnings = _redaction_check(raw.get("redaction"))
        checks.append(redaction_check)

    # -- the summary, so the verdict quotes what it verified ----------------
    test_entries = _rows((parsed_sections.get("tests") or {}).get("entries"))
    command_entries = _rows((parsed_sections.get("commands") or {}).get("entries"))
    approval_entries = _rows((parsed_sections.get("approvals") or {}).get("entries"))
    observed = sum(1 for e in test_entries if e.get("source") == "observed")
    warnings: list[str] = []
    if claim_algorithm == "hmac-dev-fallback":
        warnings.append(
            "signed with the symmetric dev fallback — forgeable by anyone "
            "who can verify"
        )
    if test_entries and observed == 0:
        warnings.append(
            "every test row is asserted: no observe bundle witnessed a test run"
        )
    # The T1-only half of the same forbidden-failure fix (§6.3): a witnessed
    # row is only as strong as the tier that witnessed it, and an observe
    # bundle is T1 — it saw the effect, never the calls. When the evidence
    # carries no recorded flight record (``paa-record/1``, the T2 capture)
    # the run is T1-only, and a T1-only run must never read as a plain
    # green VERIFIED — the module docstring's own promise, which the
    # all-asserted warning alone only half kept.
    witnessed_rows = observed + sum(
        1 for e in command_entries if e.get("source") == "observed"
    )
    has_flight_record = any(
        str(row.get("kind") or "") == _RECORD_SCHEMA for row in evidence_rows
    )
    if witnessed_rows and not has_flight_record:
        warnings.append(
            "the run is T1-only: observe bundles (T1) witnessed it, but no "
            "recorded flight record (paa-record/1, the T2 capture) is embedded"
        )
    # A redacted bundle is a caveat-bearing bundle: the omission ledger
    # itself is integrity-checked (it is inside the signature), and the
    # reviewer is told what it means — omitted by rule, never absent
    # because nothing happened. The warning is derived from signed facts
    # only, so it cannot be stripped without breaking the signature.
    warnings.extend(redaction_warnings)
    # The builder's honesty caveats are signed in the diff section. A green
    # integrity verdict must still tell the reviewer that git was absent or
    # the diff was empty — integrity says the caveat is genuine, not that it
    # can be dropped from the summary.
    git_block = _mapping((parsed_sections.get("diff") or {}).get("git"))
    git_notes = [
        note for note in (git_block.get("warnings") or []) if isinstance(note, str)
    ]
    if git_block.get("available") is False and not git_notes:
        git_notes.append(
            "git was unavailable when this bundle was built; empty status and "
            "diff are not evidence of a clean tree"
        )
    warnings.extend(git_notes)

    ok = all(c.ok for c in checks)
    final_checks = tuple(checks)
    final_warnings = tuple(warnings)
    state = _derive_state(
        ok,
        final_warnings,
        approval_entries,
        parsed_sections,
        evidence_rows,
        bundle_dir,
        policy_violated=policy_violated,
    )
    return VerificationResult(
        ok=ok,
        checks=final_checks,
        bundle_id=str(raw.get("bundle_id") or ""),
        chain_root=str(raw.get("chain_root") or ""),
        key_id=claim_key_id,
        algorithm=claim_algorithm,
        created_at=str(raw.get("created_at") or ""),
        evidence_count=len(evidence_rows),
        observed_tests=observed,
        asserted_tests=len(test_entries) - observed,
        approvals=len(approval_entries),
        warnings=final_warnings,
        state=state,
    )


def read_section(bundle_dir: Path, sha256: str) -> dict[str, Any] | None:
    """One section's parsed payload, read-only — for consumers (the PR
    body, reports) that want the content without re-verifying first.

    ``None`` when the blob is absent or not JSON: a consumer that needs
    certainty calls :func:`verify_bundle` and reads only when it held.
    """
    _, parsed, _ = _load_section(bundle_dir, sha256)
    return parsed


def _workspace_check(
    bundle_dir: Path,
    sections_declared: list[tuple[str, str]],
    workspace: Path,
    exclude: Callable[[str], bool] | None = None,
) -> CheckResult:
    """Recompute the workspace manifest and compare it to the attested one.

    ``exclude`` (issue #110) applies the trusted policy's exclusion
    predicate to the reviewer's own walk — the producer captured the
    attested manifest under the same filter, so comparing like-for-like
    is the only honest comparison.
    """
    diff_sha = next((d for n, d in sections_declared if n == "diff"), "")
    _, diff_section, problem = _load_section(bundle_dir, diff_sha)
    if diff_section is None:
        return CheckResult(
            "workspace", False, f"the diff section is unreadable: {problem}"
        )
    manifest = _mapping(diff_section.get("manifest"))
    attested = {
        str(f.get("path")): str(f.get("sha256"))
        for f in _rows(manifest.get("files"))
        if isinstance(f.get("path"), str) and isinstance(f.get("sha256"), str)
    }
    if not attested:
        return CheckResult(
            "workspace",
            False,
            "the attested manifest is empty; workspace equivalence cannot be "
            "checked",
        )

    # Local import on purpose: the manifest walk is the observe bundle's
    # own instrument, and the verifier stays importable without dragging
    # the walk's dependencies into every caller that never asks for it.
    try:
        from paa.observe.bundle import snapshot_manifest

        if not workspace.is_dir():
            # A path that is not a directory walks to an empty manifest,
            # which would report every attested file as deleted — checkout
            # drift that is really a failed walk. Say what happened.
            return CheckResult(
                "workspace",
                False,
                "workspace could not be walked (the path is not a directory)",
            )
        current = snapshot_manifest(workspace.resolve(), exclude=exclude).by_path()
    except (OSError, ValueError, TypeError) as exc:
        return CheckResult(
            "workspace", False, f"workspace could not be walked ({type(exc).__name__})"
        )
    created = sorted(current.keys() - attested.keys())
    deleted = sorted(attested.keys() - current.keys())
    modified = sorted(
        path
        for path in attested.keys() & current.keys()
        if attested[path] != current[path].sha256
    )
    if created or deleted or modified:
        parts = []
        if created:
            parts.append(f"+{len(created)} created ({created[0]}, …)")
        if deleted:
            parts.append(f"-{len(deleted)} deleted ({deleted[0]}, …)")
        if modified:
            parts.append(f"~{len(modified)} modified ({modified[0]}, …)")
        return CheckResult(
            "workspace",
            False,
            f"checkout drifts from the attestation: {'; '.join(parts)}",
        )
    return CheckResult(
        "workspace",
        True,
        f"checkout matches the attested manifest ({len(attested)} files)",
    )
