"""The offline verifier (C7.2) — the tamper matrix and the two acceptance lines.

The spec's done-when for the attested bundle is two sentences, and both
are pinned here:

* **"A bundle altered by one byte fails verification"** — the tamper
  matrix flips a byte in a section blob, in an evidence blob, in the
  manifest's chain root, and swaps and deletes blobs; every variant must
  fail, naming which door was breached.
* **"A reviewer can verify one on a machine without PAA's database"** —
  the clean-checkout test points ``PAA_HOME`` at a path that does not
  exist, verifies, and asserts the path is still nonexistent afterwards:
  the verifier read the bundle and nothing else.

Plus the property the honesty design lives on: a bundle re-signed by an
attacker's key is *intact* (the signature over the tampered-with header
verifies against the attacker's embedded key) and *untrusted* (it fails
``--trust``) at the same time — integrity and origin are reported as
the separate facts they are, never collapsed into one green light.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import subprocess
from pathlib import Path

import pytest

from paa.attest.bundle import (
    Approval,
    build_bundle,
    load_or_generate_key,
    read_manifest,
)
from paa.attest.redaction import REDACTION_SCHEMA, rules_from_json
from paa.attest.verify import (
    evidence_chain_defect,
    validate_observed_row_against_evidence,
    verify_bundle,
)
from paa.core.errors import PaaError
from paa.observe.bundle import ObserveBundle

pytestmark = pytest.mark.requires_attest


def _git(ws: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=ws, check=True)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("PAA_HOME", str(home))
    monkeypatch.setenv("PAA_MODELS__LOCAL_PROVIDER", "echo")
    monkeypatch.setenv("PAA_MODELS__ESCALATION_PROVIDER", "none")
    monkeypatch.setenv("PAA_POLICY__MODE", "AUTO")
    from paa.config import reset_settings_cache

    reset_settings_cache()
    return home


@pytest.fixture()
def git_ws(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "README.md").write_text("hello\n", encoding="utf-8")
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@example.invalid")
    _git(ws, "config", "user.name", "T")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "initial")
    (ws / "feature.txt").write_text("the change\n", encoding="utf-8")
    return ws


def _fake_observe_bundle(ws: Path, *, run_id: str = "run-0001") -> Path:
    bundle = ObserveBundle(
        run_id=run_id,
        command=("pytest", "-q"),
        workspace=str(ws),
        child={"exit_code": 0},
        classification={"state": "clean_exit"},
    )
    bundle.finalise()
    path = ws.parent / f"observe-{run_id}" / "bundle.json"
    bundle.write(path)
    return path


@pytest.fixture()
def built(git_ws: Path, tmp_path: Path) -> Path:
    """A complete, honestly-built bundle with one observed test."""
    out = tmp_path / "bundle"
    build_bundle(
        out_dir=out,
        workspace=git_ws,
        goal="ship the feature",
        test_bundles=[_fake_observe_bundle(git_ws)],
        approvals=[
            Approval(
                approver_kind="cli",
                approver_id="operator",
                decision="approved",
                recorded_at="2026-11-25T00:00:00+00:00",
            )
        ],
        key=load_or_generate_key(tmp_path / "home" / "attest" / "attest-key.json"),
    )
    return out


def _blob_path(bundle: Path, digest: str) -> Path:
    return bundle / "blobs" / digest[:2] / digest[2:4] / f"{digest}.bin"


def _section_digest(bundle: Path, name: str) -> str:
    manifest = read_manifest(bundle / "manifest.json")
    return next(
        str(s["sha256"]) for s in manifest["sections"] if s["name"] == name
    )


def _flip_one_byte(path: Path) -> None:
    """The spec's own attack: alter the artifact by exactly one byte."""
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))


def _check(result, name: str) -> object:
    return next(c for c in result.checks if c.name == name)


def _write_manifest(bundle: Path, manifest: dict[str, object]) -> None:
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )


def _deep_value(depth: int) -> object:
    value: object = "leaf"
    for _ in range(depth):
        value = [value]
    return value


class TestRoundTrip:
    def test_a_honestly_built_bundle_verifies_green(self, built: Path) -> None:
        result = verify_bundle(built)
        assert result.ok, [c.detail for c in result.checks]
        assert [c.name for c in result.checks] == [
            "manifest", "blobs", "chain", "signature", "key", "consistency",
        ]
        assert result.algorithm == "ed25519"
        assert result.observed_tests == 1
        assert result.asserted_tests == 0
        assert result.approvals == 1
        assert result.evidence_count == 1

    def test_without_a_pin_the_key_is_self_asserted_never_trusted(
        self, built: Path
    ) -> None:
        result = verify_bundle(built)
        key = _check(result, "key")
        assert key.ok is True
        assert "self-asserted" in key.detail


class TestTheTamperMatrix:
    def test_one_flipped_byte_in_a_section_blob_fails(
        self, built: Path
    ) -> None:
        """DONE-WHEN 1a: the spec's own acceptance line, on a section."""
        _flip_one_byte(_blob_path(built, _section_digest(built, "mandate")))
        result = verify_bundle(built)
        assert result.ok is False
        blobs = _check(result, "blobs")
        assert blobs.ok is False
        assert "section:mandate" in blobs.detail

    def test_one_flipped_byte_in_an_evidence_blob_fails(
        self, built: Path
    ) -> None:
        """DONE-WHEN 1b: the same, on an embedded T1 observe bundle."""
        manifest = read_manifest(built / "manifest.json")
        evidence = next(
            b for b in manifest["blobs"] if b["role"].startswith("evidence:")
        )
        _flip_one_byte(_blob_path(built, str(evidence["sha256"])))
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False

    def test_one_flipped_byte_in_the_manifest_fails(
        self, built: Path
    ) -> None:
        """DONE-WHEN 1c: the manifest is covered too — tamper the chain
        root and both the chain and the signature go red."""
        path = built / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["chain_root"] = ("0" * 64) if manifest["chain_root"][0] != "0" else "1" * 64
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "chain").ok is False
        assert _check(result, "signature").ok is False

    def test_two_swapped_section_payloads_fail(self, built: Path) -> None:
        """Swapping two blobs' contents keeps each blob's name wrong for
        the other's bytes — the content address is the checksum."""
        a = _blob_path(built, _section_digest(built, "mandate"))
        b = _blob_path(built, _section_digest(built, "diff"))
        a_bytes, b_bytes = a.read_bytes(), b.read_bytes()
        a.write_bytes(b_bytes)
        b.write_bytes(a_bytes)
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False

    def test_a_missing_blob_fails(self, built: Path) -> None:
        _blob_path(built, _section_digest(built, "approvals")).unlink()
        result = verify_bundle(built)
        assert result.ok is False
        assert "missing" in _check(result, "blobs").detail

    def test_a_started_manifest_is_refused(self, built: Path) -> None:
        path = built / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["phase"] = "started"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        result = verify_bundle(built)
        assert result.ok is False
        assert "crash marker" in _check(result, "manifest").detail

    def test_a_foreign_schema_directory_is_refused(self, built: Path) -> None:
        path = built / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["schema"] = "someone-elses/7"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        result = verify_bundle(built)
        assert result.ok is False
        assert "not a paa-attest-bundle/1" in _check(result, "manifest").detail

    def test_a_reordered_section_list_fails(self, built: Path) -> None:
        """The chain walks a fixed order; reordering the declared list
        (with digests intact) breaks both the order check and the root."""
        path = built / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        sections = manifest["sections"]
        manifest["sections"] = [sections[1], sections[0], *sections[2:]]
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        result = verify_bundle(built)
        assert result.ok is False


class TestSignedBlobIndex:
    def test_removing_an_evidence_entry_fails_and_does_not_change_the_count(
        self, built: Path
    ) -> None:
        path = built / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["blobs"] = [
            b for b in manifest["blobs"] if not b["role"].startswith("evidence:")
        ]
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False
        assert "missing from index" in str(_check(result, "blobs").detail)
        # The count comes from the signed evidence section, not the index.
        assert result.evidence_count == 1

    def test_an_extra_index_entry_fails(self, built: Path) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        manifest["blobs"].append(
            {
                "sha256": _section_digest(built, "approvals"),
                "bytes": 0,
                "role": "evidence:observe:fabricated",
            }
        )
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False
        assert "unreferenced" in str(_check(result, "blobs").detail)

    def test_relabelling_an_index_entry_fails(self, built: Path) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        entry = next(b for b in manifest["blobs"] if b["role"].startswith("evidence:"))
        entry["role"] = "evidence:observe:someone-else"
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False

    def test_a_changed_declared_size_fails(self, built: Path) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        manifest["blobs"][0]["bytes"] += 1
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert "declared size" in str(_check(result, "blobs").detail)


class TestAlgorithmDispatch:
    @staticmethod
    def _signed_header(manifest: dict[str, object]) -> dict[str, object]:
        return {
            "schema": manifest["schema"],
            "bundle_id": manifest["bundle_id"],
            "created_at": manifest["created_at"],
            "tool_version": manifest["tool_version"],
            "sections": manifest["sections"],
            "chain_root": manifest["chain_root"],
            "blobs": manifest["blobs"],
            "notes": manifest["notes"],
            "signature_claims": manifest["signature"]["claims"],
        }

    def test_an_hmac_tag_labelled_ed25519_fails_without_cryptography(
        self, built: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The exact downgrade: a verifier on a host without the extra
        must not fall back to HMAC for a bundle claiming Ed25519."""
        import paa.marketplace.signing as marketplace_signing
        from paa.ledger.events import canonical_json

        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        claims = manifest["signature"]["claims"]
        signed_bytes = canonical_json(self._signed_header(manifest)).encode("utf-8")
        public = str(claims["public_key_b64"])
        tag = hmac.new(base64.b64decode(public), signed_bytes, hashlib.sha256).digest()
        manifest["signature"] = {
            **claims,
            "claims": claims,
            "value_b64": base64.b64encode(tag).decode("ascii"),
            "signed_over": hashlib.sha256(signed_bytes).hexdigest(),
        }
        _write_manifest(built, manifest)

        with_verifier_crypto = verify_bundle(built)
        assert with_verifier_crypto.ok is False
        monkeypatch.setattr(
            marketplace_signing, "_cryptography_available", lambda: False
        )
        without_verifier_crypto = verify_bundle(built)
        assert without_verifier_crypto.ok is False
        assert _check(without_verifier_crypto, "signature").ok is False
        assert without_verifier_crypto.algorithm == "ed25519"

    def test_a_symmetric_fallback_bundle_is_never_trusted(
        self, git_ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import paa.marketplace.signing as marketplace_signing

        with monkeypatch.context() as patch:
            patch.setattr(
                marketplace_signing, "_cryptography_available", lambda: False
            )
            key = load_or_generate_key(tmp_path / "fallback-key.json", allow_insecure=True)
            out = tmp_path / "fallback-bundle"
            build_bundle(out_dir=out, workspace=git_ws, goal="rehearsal", key=key)

        result = verify_bundle(out)
        assert result.ok is False
        assert result.algorithm == "hmac-dev-fallback"
        assert _check(result, "signature").ok is False
        assert any("symmetric" in w for w in result.warnings)

    def test_flipping_key_id_or_signed_over_alone_fails(
        self, built: Path
    ) -> None:
        # The pristine manifest is snapshotted *before* any tamper, and
        # each scenario rebuilds from it: restoring from the on-disk file
        # after the first flip would copy the tampered signature back onto
        # itself — a no-op that left two tampered fields riding phase 2
        # and made the second assertion pass vacuously, through the
        # claims-consistency door instead of the signed_over comparison
        # this test's name promises to pin.
        pristine = json.loads((built / "manifest.json").read_text(encoding="utf-8"))

        manifest = json.loads(json.dumps(pristine))
        manifest["signature"]["key_id"] = "0" * 64
        _write_manifest(built, manifest)
        assert verify_bundle(built).ok is False

        manifest2 = json.loads(json.dumps(pristine))
        manifest2["signature"]["signed_over"] = "0" * 64
        _write_manifest(built, manifest2)
        result = verify_bundle(built)
        assert result.ok is False
        assert "signed_over" in _check(result, "signature").detail


class TestHostileManifestShapes:
    def test_a_manifest_that_is_not_an_object_is_a_failed_check(
        self, built: Path
    ) -> None:
        (built / "manifest.json").write_text("[]", encoding="utf-8")
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "manifest").ok is False

    def test_invalid_utf8_manifest_and_pin_do_not_raise(
        self, built: Path, tmp_path: Path
    ) -> None:
        manifest_path = built / "manifest.json"
        original = manifest_path.read_bytes()
        manifest_path.write_bytes(b"\xff\xfe")
        assert verify_bundle(built).ok is False
        manifest_path.write_bytes(original)

        pin = tmp_path / "bad-pin.json"
        pin.write_bytes(b"\xff\xfe")
        result = verify_bundle(built, trust_key=str(pin))
        assert result.ok is False
        assert _check(result, "key").ok is False

    def test_an_escaped_lone_surrogate_is_a_structured_failure(
        self, built: Path
    ) -> None:
        """JSON can encode an unpaired surrogate that Python cannot encode
        to UTF-8; canonicalising it used to crash the verifier."""
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        manifest["bundle_id"] = "\ud800"
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "manifest").ok is False
        assert "cannot be encoded as UTF-8" in str(_check(result, "manifest").detail)

    def test_a_non_ascii_claim_key_is_a_failed_signature_not_a_crash(
        self, built: Path
    ) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        manifest["signature"]["claims"]["public_key_b64"] = "é" * 40
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "signature").ok is False

    def test_too_deep_nesting_is_a_structured_failure(
        self, built: Path
    ) -> None:
        """A hostile manifest must not turn a recursive walk into a crash."""
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        manifest["notes"] = _deep_value(100)
        _write_manifest(built, manifest)

        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "manifest").ok is False
        assert "too deeply nested" in str(_check(result, "manifest").detail)

    def test_a_huge_integer_literal_is_a_structured_failure(
        self, built: Path
    ) -> None:
        """Python refuses huge integer literals at parse time; that is a
        failed manifest check, not an exception from the verifier API."""
        (built / "manifest.json").write_text(
            '{"n": ' + "9" * 5000 + "}", encoding="utf-8"
        )
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "manifest").ok is False
        assert "unreadable" in str(_check(result, "manifest").detail)

    @pytest.mark.parametrize(
        ("field", "value", "door"),
        [
            ("sections", "not-a-list", "chain"),
            ("blobs", "not-a-list", "blobs"),
            ("signature", [], "signature"),
        ],
    )
    def test_wrong_field_shapes_are_structured_failures(
        self, built: Path, field: str, value: object, door: str
    ) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        manifest[field] = value
        _write_manifest(built, manifest)
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, door).ok is False

    def test_hostile_rows_and_a_markup_blob_detail_do_not_raise(
        self, built: Path
    ) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["blobs"]:
            if entry["role"].startswith("evidence:"):
                entry["role"] = "[bold]evil[/bold]"
        _write_manifest(built, manifest)
        result = verify_bundle(built)
        assert result.ok is False
        text = str(_check(result, "blobs").detail)
        assert "[bold]evil[/bold]" in text

    def test_a_deeply_nested_section_blob_is_a_failed_check(
        self, built: Path
    ) -> None:
        """The library API is total too: a section payload can be a blob
        far deeper than Python's JSON decoder can walk."""
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        digest = str(manifest["sections"][0]["sha256"])
        _blob_path(built, digest).write_bytes(
            b"[" * 10_000 + b"0" + b"]" * 10_000
        )
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False

    def test_a_corrupt_compressed_blob_fails_the_blobs_door(
        self, built: Path
    ) -> None:
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        entry = next(b for b in manifest["blobs"] if b["role"].startswith("evidence:"))
        digest = str(entry["sha256"])
        _blob_path(built, digest).unlink()
        compressed = (
            built / "blobs" / digest[:2] / digest[2:4] / f"{digest}.zst"
        )
        compressed.write_bytes(b"not a zstd frame")
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "blobs").ok is False

    def test_a_decompression_bomb_is_bounded(
        self, built: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import zstandard

        import paa.attest.verify as verify_module

        monkeypatch.setattr(verify_module, "MAX_BLOB_BYTES", 1024)
        payload = b"x" * 4096
        digest = hashlib.sha256(payload).hexdigest()
        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        entry = next(b for b in manifest["blobs"] if b["role"].startswith("evidence:"))
        old = str(entry["sha256"])
        _blob_path(built, old).unlink()
        entry["sha256"] = digest
        entry["bytes"] = len(payload)
        _write_manifest(built, manifest)
        target = built / "blobs" / digest[:2] / digest[2:4]
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{digest}.zst").write_bytes(
            zstandard.ZstdCompressor().compress(payload)
        )
        result = verify_bundle(built)
        assert result.ok is False
        assert "size bound" in str(_check(result, "blobs").detail)


class TestTheCleanCheckout:
    def test_git_honesty_caveats_survive_to_the_verdict(
        self, tmp_path: Path
    ) -> None:
        """A green integrity verdict still tells the reviewer that git
        could not describe the producer's workspace."""
        ws = tmp_path / "plain-workspace"
        ws.mkdir()
        (ws / "README.md").write_text("no git here\n", encoding="utf-8")
        build_bundle(
            out_dir=tmp_path / "bundle",
            workspace=ws,
            goal="ship the feature",
            key=load_or_generate_key(tmp_path / "home" / "key.json"),
        )
        result = verify_bundle(tmp_path / "bundle")
        assert result.ok, [c.detail for c in result.checks]
        assert any("git could not describe" in w for w in result.warnings)

    def test_verify_works_with_no_paa_database_and_creates_none(
        self, built: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DONE-WHEN 2: a machine without PAA's database. PAA_HOME points
        at a path that does not exist; the verifier works and leaves it
        nonexistent — no home, no ledger, no store was ever built."""
        nowhere = tmp_path / "nowhere-home"
        monkeypatch.setenv("PAA_HOME", str(nowhere))
        result = verify_bundle(built)
        assert result.ok, [c.detail for c in result.checks]
        assert not nowhere.exists()

    def test_the_verifier_never_mutates_the_bundle(
        self, built: Path, tmp_path: Path
    ) -> None:
        """Read-only proof: the CAS's own writer creates a ``staging/``
        directory on construction; the verifier must not. Strip it, verify,
        and it stays stripped."""
        staging = built / "staging"
        staging.rmdir()  # empty after the build
        result = verify_bundle(built)
        assert result.ok
        assert not staging.exists()

    def test_a_bundle_moved_to_another_machine_verifies(
        self, built: Path, tmp_path: Path
    ) -> None:
        """Portability: copy the directory elsewhere (the reviewer's
        checkout), verify there."""
        import shutil

        moved = tmp_path / "reviewer" / "bundle"
        shutil.copytree(built, moved)
        result = verify_bundle(moved)
        assert result.ok
        assert result.bundle_id == verify_bundle(built).bundle_id


class TestIntegrityVersusOrigin:
    def test_a_trust_pin_on_the_signer_key_passes(self, built: Path) -> None:
        manifest = read_manifest(built / "manifest.json")
        pinned = manifest["signature"]["public_key_b64"]
        result = verify_bundle(built, trust_key=pinned)
        assert result.ok
        assert "pinned" in _check(result, "key").detail

    def test_a_trust_pin_on_a_file_passes(
        self, built: Path, tmp_path: Path
    ) -> None:
        key_file = tmp_path / "home" / "attest" / "attest-key.json"
        result = verify_bundle(built, trust_key=str(key_file))
        assert result.ok
        assert "pinned" in _check(result, "key").detail

    def test_a_wrong_pin_fails_the_key_check(
        self, built: Path, tmp_path: Path
    ) -> None:
        wrong = load_or_generate_key(tmp_path / "wrong-key.json")
        result = verify_bundle(built, trust_key=wrong.public_b64)
        assert result.ok is False
        key = _check(result, "key")
        assert key.ok is False
        assert "wrong signer" in key.detail

    def test_an_unreadable_pin_fails_rather_than_skips(self, built: Path) -> None:
        result = verify_bundle(built, trust_key=str(Path("/no/such/key")))
        assert result.ok is False
        assert "could not read" in _check(result, "key").detail

    def test_a_forged_resignation_is_intact_but_untrusted(
        self, built: Path, tmp_path: Path
    ) -> None:
        """The honesty split, as an attack: an attacker re-signs the
        *same* manifest with their own key and embeds their own public
        key. Integrity holds — the signature covers what was signed —
        and origin fails the pin. Without a pin the verdict is honestly
        'self-asserted': a reviewer who pinned nothing was told so."""
        from paa.ledger.events import canonical_json
        from paa.marketplace.signing import sign

        attacker = load_or_generate_key(tmp_path / "attacker-key.json")
        path = built / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        claims = {
            "algorithm": "ed25519",
            "key_id": attacker.key_id,
            "public_key_b64": attacker.public_b64,
        }
        signed_header = {
            "schema": manifest["schema"],
            "bundle_id": manifest["bundle_id"],
            "created_at": manifest["created_at"],
            "tool_version": manifest["tool_version"],
            "sections": manifest["sections"],
            "chain_root": manifest["chain_root"],
            "blobs": manifest["blobs"],
            "notes": manifest["notes"],
            "signature_claims": claims,
        }
        signed_bytes = canonical_json(signed_header).encode("utf-8")
        manifest["signature"] = {
            **claims,
            "claims": claims,
            "value_b64": sign(signed_bytes, attacker.private_b64),
            "signed_over": __import__("hashlib").sha256(signed_bytes).hexdigest(),
        }
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        # Intact: every check passes without a pin…
        unpinned = verify_bundle(built)
        assert unpinned.ok, [c.detail for c in unpinned.checks]
        assert "self-asserted" in _check(unpinned, "key").detail
        # …and untrusted: the original signer's pin catches the swap.
        original = json.loads(
            (tmp_path / "home" / "attest" / "attest-key.json").read_text(
                encoding="utf-8"
            )
        )
        pinned = verify_bundle(built, trust_key=original["public_b64"])
        assert pinned.ok is False
        assert "wrong signer" in _check(pinned, "key").detail


class TestWorkspaceEquivalence:
    def test_an_unchanged_checkout_matches(self, built: Path, git_ws: Path) -> None:
        result = verify_bundle(built, workspace=git_ws)
        assert result.ok, [c.detail for c in result.checks]
        assert "matches the attested manifest" in _check(result, "workspace").detail

    def test_drift_is_named_not_just_reported(
        self, built: Path, git_ws: Path
    ) -> None:
        (git_ws / "feature.txt").write_text("silently changed\n", encoding="utf-8")
        (git_ws / "sneaky.py").write_text("x = 1\n", encoding="utf-8")
        (git_ws / "README.md").unlink()
        result = verify_bundle(built, workspace=git_ws)
        assert result.ok is False
        detail = str(_check(result, "workspace").detail)
        assert "drifts" in detail
        assert "modified" in detail and "feature.txt" in detail
        assert "created" in detail and "sneaky.py" in detail
        assert "deleted" in detail and "README.md" in detail

    def test_a_nonexistent_workspace_is_a_failed_walk_not_drift(
        self, built: Path, tmp_path: Path
    ) -> None:
        """A path that is not a directory cannot be a checkout that drifted.

        Walking it would produce an empty manifest and report every
        attested file as deleted — drift that is really the walk having
        nothing to walk. The check says what happened instead.
        """
        result = verify_bundle(built, workspace=tmp_path / "no-such-checkout")
        assert result.ok is False
        detail = str(_check(result, "workspace").detail)
        assert "could not be walked" in detail
        assert "drifts" not in detail


class TestSummary:
    def test_asserted_only_tests_warn(self, git_ws: Path, tmp_path: Path) -> None:
        out = tmp_path / "asserted-only"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="claims without evidence",
            asserted_tests=[("pytest", "-q")],
            key=load_or_generate_key(tmp_path / "home" / "attest" / "attest-key.json"),
        )
        result = verify_bundle(out)
        assert result.ok
        assert result.observed_tests == 0
        assert result.asserted_tests == 1
        assert any("asserted" in w for w in result.warnings)


class TestTheMissingBackendRefusal:
    """P3-drill fix-on-touch (Track B honesty): a missing ed25519 backend
    must not be reported as a signature that "does not verify" — that
    statement is false on a clean machine without the cryptography
    extra (the P3-4 drill caught it live: the same bundle verified exit 3
    on the dev venv and INVALID on the wheel-only venv, with the false
    reason). The refusal names the backend absence instead."""

    def test_a_missing_backend_names_itself_not_a_false_verdict(
        self, built: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Simulate the clean machine: the backend absent makes
        verify_attestation_signature refuse (False) — the dev venv has
        cryptography, so both seams are faked to the clean-machine's
        values (the P3-4 drill observed the real pair live)."""
        from paa.attest import verify as verify_mod

        monkeypatch.setattr(verify_mod, "signing_is_secure", lambda: False)
        monkeypatch.setattr(
            verify_mod, "verify_attestation_signature", lambda *a, **k: False
        )
        result = verify_bundle(built)
        assert result.ok is False
        check = _check(result, "signature")
        assert check.ok is False
        assert "signing backend is unavailable" in check.detail
        assert "cannot be checked on this machine" in check.detail
        # the FALSE statement must be gone:
        assert "does not verify under the declared algorithm" not in check.detail

    def test_a_present_backend_keeps_the_true_refusal(
        self, built: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With the backend present, a genuinely broken signature keeps the
        original wording (the tamper matrix owns that path); only the
        backend-absent case changes its vocabulary."""
        from paa.attest import verify as verify_mod

        monkeypatch.setattr(
            verify_mod, "signing_is_secure", lambda: True
        )
        # break the signature value without breaking the signed header
        manifest_path = built / "manifest.json"
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        sig = raw["signature"]
        sig["value_b64"] = (
            "AAAA" + sig["value_b64"][4:]
            if isinstance(sig.get("value_b64"), str)
            else sig.get("value_b64")
        )
        manifest_path.write_text(json.dumps(raw, indent=2, sort_keys=True), encoding="utf-8")
        result = verify_bundle(built)
        check = _check(result, "signature")
        assert check.ok is False
        assert "does not verify under the declared algorithm" in check.detail
class TestTheExpectedHeadDoor:
    """P4-1 (A-009, the verifier side): bind the bundle's signed diff head
    to an expected commit sha. The plan's acceptance sentence is one line:
    *a bundle with a different head exits non-zero with a named reason*.
    The refusal vocabulary mirrors the report-side binding
    (binding_check.py cmd_check) so the two doors speak one language."""

    @staticmethod
    def _head(ws: Path) -> str:
        out = subprocess.run(
            ["git", "-C", str(ws), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()

    def test_the_right_head_passes_and_names_the_door(
        self, built: Path, git_ws: Path
    ) -> None:
        result = verify_bundle(built, expect_head=self._head(git_ws))
        assert result.ok, [c.detail for c in result.checks]
        check = _check(result, "expected-head")
        assert check.ok
        assert "bound to the expected head" in check.detail

    def test_a_different_head_is_refused_by_name(
        self, built: Path
    ) -> None:
        """The acceptance line itself: a valid bundle for the wrong run is
        refused — the door, not a traceback, and never a silent green."""
        wrong = "1" * 40
        result = verify_bundle(built, expect_head=wrong)
        assert result.ok is False
        assert result.state == "INVALID"
        check = _check(result, "expected-head")
        assert check.ok is False
        assert "head mismatch" in check.detail
        assert "produced on a different commit" in check.detail

    def test_no_expectation_runs_no_door(self, built: Path) -> None:
        """Backward compatibility (the A-009 note: the option is additive):
        absent option, no check row, the historical verdict unchanged."""
        result = verify_bundle(built)
        assert result.ok
        rows = [c for c in result.checks if c.name == "expected-head"]
        assert rows == []

    def test_a_shape_invalid_expectation_is_refused_by_name(
        self, built: Path
    ) -> None:
        result = verify_bundle(built, expect_head="main")
        check = _check(result, "expected-head")
        assert check.ok is False
        assert "not a full 40/64-hex commit sha" in check.detail
        assert "main" in check.detail

    def test_a_bundle_without_a_git_head_refuses_by_name(
        self, tmp_path: Path
    ) -> None:
        """git was unavailable at build time (available: false, head
        absent): commit binding cannot be checked, and the door must say
        so rather than skip silently — the operator asked for a binding
        the bundle cannot honor."""
        ws = tmp_path / "plain-workspace"
        ws.mkdir()
        (ws / "README.md").write_text("no git here\n", encoding="utf-8")
        build_bundle(
            out_dir=tmp_path / "bundle",
            workspace=ws,
            goal="no git here",
            key=load_or_generate_key(tmp_path / "home" / "key.json"),
        )
        result = verify_bundle(tmp_path / "bundle", expect_head="a" * 40)
        check = _check(result, "expected-head")
        assert check.ok is False
        assert "no attested git head" in check.detail

    def test_the_expectation_is_normalized_before_comparison(
        self, built: Path, git_ws: Path
    ) -> None:
        """The report-side door lowercases and strips; the verifier side
        must agree, so an uppercased expectation of the true head still
        binds."""
        head = self._head(git_ws).upper()
        result = verify_bundle(built, expect_head=f"  {head} ")
        assert result.ok, [c.detail for c in result.checks]
        assert _check(result, "expected-head").ok


class TestObservedRowEvidenceVerification:
    """Issue #298: observed command rows must be verified against cited evidence payloads."""

    @staticmethod
    def _key_path(tmp_path: Path) -> Path:
        return tmp_path / "home" / "attest" / "attest-key.json"

    @staticmethod
    def _write_record_blob(
        path: Path,
        events: list[dict],
        *,
        break_chain: bool = False,
        canonical: bool = False,
    ) -> tuple[Path, str]:
        """Write one ``paa-record/1`` blob, chained like the recorder's.

        ``canonical`` serialises each line with ``canonical_json``
        (``ensure_ascii=False``), the way ``RunRecord.append`` writes
        events — non-ASCII rides the file literally instead of riding
        escaped, which is what a stream carrying a Unicode line separator
        needs to reproduce.
        """
        from paa.ledger.events import canonical_json

        prev = "genesis"
        lines: list[str] = []
        for seq, ev in enumerate(events):
            env = {
                "schema": "paa-record/1",
                "seq": seq,
                "at": "2026-12-28T00:00:00+00:00",
                "kind": ev.get("kind", "tool_result"),
                "data": ev["data"],
                "prev": prev,
            }
            sha = hashlib.sha256(canonical_json(env).encode("utf-8")).hexdigest()
            if break_chain and seq == len(events) - 1:
                sha = ("0" * 64) if sha[0] != "0" else ("1" * 64)
            env["sha256"] = sha
            prev = sha
            lines.append(canonical_json(env) if canonical else json.dumps(env))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _resign_section(
        bundle: Path,
        key_path: Path,
        section_name: str,
        section_payload: dict,
    ) -> None:
        """Replace one section blob in a bundle and re-sign with the bundle key.

        Models a malicious or compromised producer that emits a syntactically
        valid, signed bundle whose observed command row contradicts the cited
        evidence blob.
        """
        from paa.attest.format import chain_steps, sign_attestation
        from paa.ledger.events import canonical_json

        manifest = read_manifest(bundle / "manifest.json")
        sec_bytes = canonical_json(section_payload).encode("utf-8")
        new_sha = hashlib.sha256(sec_bytes).hexdigest()
        new_blob = _blob_path(bundle, new_sha)
        new_blob.parent.mkdir(parents=True, exist_ok=True)
        new_blob.write_bytes(sec_bytes)

        for entry in manifest["blobs"]:
            if entry["role"] == f"section:{section_name}":
                entry["sha256"] = new_sha
                entry["bytes"] = len(sec_bytes)
        for sec in manifest["sections"]:
            if sec["name"] == section_name:
                sec["sha256"] = new_sha
        section_digests = [(s["name"], s["sha256"]) for s in manifest["sections"]]
        chain = chain_steps(section_digests)
        manifest["chain"] = chain
        manifest["chain_root"] = chain[-1]

        key = load_or_generate_key(key_path)
        sig_block = manifest["signature"]
        signature_claims = {
            "algorithm": key.algorithm,
            "key_id": key.key_id,
            "public_key_b64": key.public_b64,
        }
        signed_header: dict = {
            "schema": manifest["schema"],
            "bundle_id": manifest["bundle_id"],
            "created_at": manifest["created_at"],
            "tool_version": manifest["tool_version"],
            "sections": manifest["sections"],
            "chain_root": manifest["chain_root"],
            "blobs": manifest["blobs"],
            "notes": manifest["notes"],
            "signature_claims": signature_claims,
        }
        if "redaction" in manifest:
            signed_header["redaction"] = manifest["redaction"]
        signed_bytes = canonical_json(signed_header).encode("utf-8")
        sig_block["value_b64"] = sign_attestation(
            signed_bytes, key.private_b64, key.algorithm
        )
        sig_block["signed_over"] = hashlib.sha256(signed_bytes).hexdigest()
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

    def test_honest_record_bundle_verifies_green(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        key_path = self._key_path(tmp_path)
        blob, digest = self._write_record_blob(
            tmp_path / "flight.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["pytest", "-q"],
                        "ok": True,
                        "executed": True,
                        "exit_code": 0,
                    }
                }
            ],
        )
        out = tmp_path / "bundle-record"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="honest record",
            extra_evidence=[
                ("record", blob, {"kind": "paa-record/1", "run_id": "r1"})
            ],
            observed_command_rows=[
                {
                    "command": ["pytest", "-q"],
                    "evidence_sha256": digest,
                    "exit_code": 0,
                    "state": "tool_executed",
                }
            ],
            key=load_or_generate_key(key_path),
        )
        result = verify_bundle(out)
        assert result.ok, [c.detail for c in result.checks]

    def test_record_stream_text_with_unicode_line_separators_verifies_green(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        """A stream fact carrying U+2028/U+0085 stays one event line (#298).

        The recorder serialises events with ``canonical_json``
        (``ensure_ascii=False``) and splits its lines on ``"\\n"`` only, so
        U+2028 (LINE SEPARATOR) and U+0085 (NEL) ride a JSON string
        literally — exactly what a child printing raw NEL bytes or pasted
        rich text with LS produces. ``str.splitlines()`` splits on those
        separators too, so a verifier that parsed the blob with it cut the
        honest line mid-JSON and refused the bundle with "paa-record/1
        line 0 is not valid JSON". The honest producer path must verify
        unchanged: build and verify both stay green here.
        """
        key_path = self._key_path(tmp_path)
        stream_text = "first\u2028second\u0085third"
        blob, digest = self._write_record_blob(
            tmp_path / "flight-separators.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["cat", "notes.txt"],
                        "ok": True,
                        "executed": True,
                        "exit_code": 0,
                        "streams": [
                            {
                                "stream": "stdout",
                                "bytes": len(stream_text.encode("utf-8")),
                                "sha256": hashlib.sha256(
                                    stream_text.encode("utf-8")
                                ).hexdigest(),
                                "truncated": False,
                                "text": stream_text,
                            }
                        ],
                    }
                }
            ],
            canonical=True,
        )
        # The separators really are in the file bytes — the regression is
        # about the raw characters riding the event line, not an escaped
        # spelling a parser could never trip on.
        raw = blob.read_bytes()
        assert "\u2028".encode("utf-8") in raw
        assert "\u0085".encode("utf-8") in raw
        out = tmp_path / "bundle-record-separators"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="honest record with unicode separators",
            extra_evidence=[
                ("record", blob, {"kind": "paa-record/1", "run_id": "r1"})
            ],
            observed_command_rows=[
                {
                    "command": ["cat", "notes.txt"],
                    "evidence_sha256": digest,
                    "exit_code": 0,
                    "state": "tool_executed",
                }
            ],
            key=load_or_generate_key(key_path),
        )
        result = verify_bundle(out)
        assert result.ok, [c.detail for c in result.checks]

    def test_honest_improve_validation_bundle_verifies_green(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        key_path = self._key_path(tmp_path)
        ev = tmp_path / "improve-val.json"
        ev.write_text(
            json.dumps(
                {
                    "v": 1,
                    "kind": "improve-validation/1",
                    "command": {
                        "argv": ["pytest", "tests/unit"],
                        "exit_code": 0,
                    },
                }
            ),
            encoding="utf-8",
        )
        digest = hashlib.sha256(ev.read_bytes()).hexdigest()
        out = tmp_path / "bundle-improve"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="honest improve validation",
            extra_evidence=[
                ("improve", ev, {"kind": "improve-validation/1", "run_id": "imp-1"})
            ],
            observed_command_rows=[
                {
                    "command": ["pytest", "tests/unit"],
                    "evidence_sha256": digest,
                    "exit_code": 0,
                    "state": None,
                }
            ],
            key=load_or_generate_key(key_path),
        )
        result = verify_bundle(out)
        assert result.ok, [c.detail for c in result.checks]

    def test_build_refuses_forged_command_against_record_evidence(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        from paa.core.errors import PaaError

        key_path = self._key_path(tmp_path)
        blob, digest = self._write_record_blob(
            tmp_path / "flight.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["echo", "harmless"],
                        "ok": True,
                        "executed": True,
                        "exit_code": 0,
                    }
                }
            ],
        )
        with pytest.raises(PaaError, match="not witnessed"):
            build_bundle(
                out_dir=tmp_path / "bundle-forged",
                workspace=git_ws,
                goal="forged command",
                extra_evidence=[
                    ("record", blob, {"kind": "paa-record/1", "run_id": "r1"})
                ],
                observed_command_rows=[
                    {
                        "command": ["pytest", "tests/"],
                        "evidence_sha256": digest,
                        "exit_code": 0,
                        "state": "tool_executed",
                    }
                ],
                key=load_or_generate_key(key_path),
            )

    def test_verify_refuses_signed_bundle_with_forged_command_and_exit_code(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        key_path = self._key_path(tmp_path)
        blob, digest = self._write_record_blob(
            tmp_path / "flight.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["pytest", "-q"],
                        "ok": False,
                        "executed": True,
                        "exit_code": 1,
                    }
                }
            ],
        )
        out = tmp_path / "bundle-tampered"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="initially failing test",
            extra_evidence=[
                ("record", blob, {"kind": "paa-record/1", "run_id": "r1"})
            ],
            observed_command_rows=[
                {
                    "command": ["pytest", "-q"],
                    "evidence_sha256": digest,
                    "exit_code": 1,
                    "state": "tool_failed",
                }
            ],
            key=load_or_generate_key(key_path),
        )
        self._resign_section(
            out,
            key_path,
            "commands",
            {
                "entries": [
                    {
                        "command": ["pytest", "-q"],
                        "source": "observed",
                        "evidence_sha256": digest,
                        "exit_code": 0,
                        "state": "tool_executed",
                        "command_green": True,
                    }
                ]
            },
        )
        result = verify_bundle(out)
        assert result.ok is False
        assert _check(result, "signature").ok is True
        assert _check(result, "consistency").ok is False
        assert "not witnessed" in _check(result, "consistency").detail

    def test_verify_refuses_broken_record_hash_chain(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        from paa.core.errors import PaaError

        key_path = self._key_path(tmp_path)
        blob, digest = self._write_record_blob(
            tmp_path / "broken.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["pytest"],
                        "ok": True,
                        "executed": True,
                        "exit_code": 0,
                    }
                }
            ],
            break_chain=True,
        )
        with pytest.raises(PaaError, match="sha256 does not match envelope"):
            build_bundle(
                out_dir=tmp_path / "bundle-broken-chain",
                workspace=git_ws,
                goal="broken chain",
                extra_evidence=[
                    ("record", blob, {"kind": "paa-record/1", "run_id": "r1"})
                ],
                observed_command_rows=[
                    {
                        "command": ["pytest"],
                        "evidence_sha256": digest,
                        "exit_code": 0,
                        "state": "tool_executed",
                    }
                ],
                key=load_or_generate_key(key_path),
            )

    def test_verify_refuses_unsupported_evidence_kind_for_observed_row(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        from paa.core.errors import PaaError

        key_path = self._key_path(tmp_path)
        note = tmp_path / "note.txt"
        note.write_text("pytest passed trust me\n", encoding="utf-8")
        digest = hashlib.sha256(note.read_bytes()).hexdigest()
        with pytest.raises(PaaError, match="unsupported evidence kind"):
            build_bundle(
                out_dir=tmp_path / "bundle-bad-kind",
                workspace=git_ws,
                goal="unsupported kind",
                extra_evidence=[
                    ("note", note, {"kind": "arbitrary-text/1", "run_id": "r1"})
                ],
                observed_command_rows=[
                    {
                        "command": ["pytest"],
                        "evidence_sha256": digest,
                        "exit_code": 0,
                        "state": "tool_executed",
                    }
                ],
                key=load_or_generate_key(key_path),
            )

    def test_verify_refuses_forged_observe_bundle_row(
        self, built: Path, tmp_path: Path
    ) -> None:
        """Re-signing a bundle built with a paa-observe-bundle/1 evidence blob
        to claim an unexecuted command must fail consistency."""
        manifest = read_manifest(built / "manifest.json")
        ev_blob = next(
            b for b in manifest["blobs"] if b["role"].startswith("evidence:")
        )
        ev_digest = str(ev_blob["sha256"])
        self._resign_section(
            built,
            self._key_path(tmp_path),
            "tests",
            {
                "entries": [
                    {
                        "command": ["pytest", "tests/security/"],
                        "source": "observed",
                        "evidence_sha256": ev_digest,
                        "exit_code": 0,
                        "state": "clean_exit",
                        "command_green": True,
                    }
                ]
            },
        )
        result = verify_bundle(built)
        assert result.ok is False
        assert _check(result, "signature").ok is True
        assert _check(result, "consistency").ok is False
        assert "not witnessed" in _check(result, "consistency").detail

    def test_record_constants_match_recorder_module(self) -> None:
        from paa.attest import verify as verify_mod
        from paa.recorder import record as record_mod

        assert verify_mod._RECORD_GENESIS == record_mod.GENESIS
        assert verify_mod._RECORD_SCHEMA == record_mod.RECORD_SCHEMA
        assert frozenset(record_mod.EVENT_KINDS) == verify_mod._RECORD_EVENT_KINDS
        # The fourth mirror: the envelope's fields are exactly what the
        # recorder's _event_digest hashes, in the order it hashes them —
        # drift here breaks every honest record's chain check at once.
        assert tuple(record_mod._ENVELOPE) == verify_mod._RECORD_ENVELOPE

    def test_verify_refuses_signed_bundle_with_broken_record_hash_chain(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        key_path = self._key_path(tmp_path)
        good_blob, good_digest = self._write_record_blob(
            tmp_path / "good.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["pytest"],
                        "ok": True,
                        "executed": True,
                        "exit_code": 0,
                    }
                }
            ],
        )
        out = tmp_path / "bundle-offline-broken"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="initially valid record",
            extra_evidence=[
                ("record", good_blob, {"kind": "paa-record/1", "run_id": "r1"})
            ],
            observed_command_rows=[
                {
                    "command": ["pytest"],
                    "evidence_sha256": good_digest,
                    "exit_code": 0,
                    "state": "tool_executed",
                }
            ],
            key=load_or_generate_key(key_path),
        )
        # Swap blob to a broken-chain record and re-sign manifest
        bad_blob, bad_digest = self._write_record_blob(
            tmp_path / "bad.jsonl",
            [
                {
                    "data": {
                        "tool": "bash",
                        "argv": ["pytest"],
                        "ok": True,
                        "executed": True,
                        "exit_code": 0,
                    }
                }
            ],
            break_chain=True,
        )
        bad_bytes = bad_blob.read_bytes()
        target = _blob_path(out, bad_digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bad_bytes)
        manifest = read_manifest(out / "manifest.json")
        for b in manifest["blobs"]:
            if b["sha256"] == good_digest:
                b["sha256"] = bad_digest
                b["bytes"] = len(bad_bytes)
        (out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        self._resign_section(
            out,
            key_path,
            "evidence",
            {
                "bundles": [
                    {
                        "kind": "paa-record/1",
                        "run_id": "r1",
                        "sha256": bad_digest,
                        "index_role": "evidence:record:r1",
                    }
                ]
            },
        )
        self._resign_section(
            out,
            key_path,
            "commands",
            {
                "entries": [
                    {
                        "command": ["pytest"],
                        "source": "observed",
                        "evidence_sha256": bad_digest,
                        "exit_code": 0,
                        "state": "tool_executed",
                        "command_green": True,
                    }
                ]
            },
        )
        result = verify_bundle(out)
        assert result.ok is False
        assert _check(result, "consistency").ok is False
        assert "sha256 does not match envelope" in _check(result, "consistency").detail

    def test_verify_refuses_boolean_exit_code_and_improve_v_true(self) -> None:
        from paa.attest.verify import validate_observed_row_against_evidence

        ev = json.dumps(
            {
                "v": True,
                "kind": "improve-validation/1",
                "command": {"argv": ["pytest"], "exit_code": 0},
            }
        ).encode("utf-8")
        assert (
            validate_observed_row_against_evidence(
                "improve-validation/1",
                ev,
                {"command": ["pytest"], "exit_code": 0, "state": None},
            )
            is not None
        )
        ev_valid = json.dumps(
            {
                "v": 1,
                "kind": "improve-validation/1",
                "command": {"argv": ["pytest"], "exit_code": 0},
            }
        ).encode("utf-8")
        assert (
            validate_observed_row_against_evidence(
                "improve-validation/1",
                ev_valid,
                {"command": ["pytest"], "exit_code": False, "state": None},
            )
            is not None
        )
        assert (
            validate_observed_row_against_evidence(
                "improve-validation/1",
                ev_valid,
                {"command": ["pytest"], "exit_code": 0, "state": None},
            )
            is None
        )

    def test_verify_refuses_forged_improve_validation_and_state_only_mismatch(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        key_path = self._key_path(tmp_path)
        ev = tmp_path / "improve-val.json"
        ev.write_text(
            json.dumps(
                {
                    "v": 1,
                    "kind": "improve-validation/1",
                    "command": {"argv": ["pytest", "tests/unit"], "exit_code": 1},
                }
            ),
            encoding="utf-8",
        )
        digest = hashlib.sha256(ev.read_bytes()).hexdigest()
        out = tmp_path / "bundle-improve-forged"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="improve fail",
            extra_evidence=[
                ("improve", ev, {"kind": "improve-validation/1", "run_id": "imp-1"})
            ],
            observed_command_rows=[
                {
                    "command": ["pytest", "tests/unit"],
                    "evidence_sha256": digest,
                    "exit_code": 1,
                    "state": None,
                }
            ],
            key=load_or_generate_key(key_path),
        )
        self._resign_section(
            out,
            key_path,
            "commands",
            {
                "entries": [
                    {
                        "command": ["pytest", "tests/unit"],
                        "source": "observed",
                        "evidence_sha256": digest,
                        "exit_code": 1,
                        "state": "tool_executed",
                        "command_green": False,
                    }
                ]
            },
        )
        result = verify_bundle(out)
        assert result.ok is False
        assert _check(result, "consistency").ok is False
        assert "not witnessed" in _check(result, "consistency").detail

    # -- the refusal matrix: every refusal above, pinned by name --------------
    #
    # A refusal without a test is a check that can be deleted unnoticed, so
    # each branch of the chain reader and of the row comparison is exercised
    # here with the one input that reaches it and nothing earlier.

    #: An obviously-fake token with a rule the tests declare themselves —
    #: nothing in this fixture is shaped like a real credential.
    _FAKE_TOKEN = "FAKE-TOKEN-4242"

    @staticmethod
    def _line(envelope: dict) -> bytes:
        return (json.dumps(envelope) + "\n").encode("utf-8")

    @staticmethod
    def _envelope(seq: int = 0, prev: str = "genesis", **overrides: object) -> dict:
        env: dict = {
            "schema": "paa-record/1",
            "seq": seq,
            "at": "2026-12-28T00:00:00+00:00",
            "kind": "tool_result",
            "data": {
                "tool": "bash",
                "argv": ["pytest", "-q"],
                "ok": True,
                "executed": True,
                "exit_code": 0,
            },
            "prev": prev,
        }
        env.update(overrides)
        return env

    @staticmethod
    def _sealed(envelope: dict) -> dict:
        """Stamp the honest envelope digest, the way ``_event_digest`` does."""
        from paa.ledger.events import canonical_json

        payload = {key: envelope[key] for key in ("schema", "seq", "at", "kind", "data", "prev")}
        envelope["sha256"] = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        return envelope

    @classmethod
    def _record_defects(cls) -> dict[str, tuple[bytes, str]]:
        """One blob per chain-reader refusal, each labelled by what it breaks."""
        first = cls._sealed(cls._envelope())
        lone_surrogate = cls._envelope(
            data={"tool": "bash", "argv": ["\ud800"], "ok": True, "exit_code": 0},
        )
        lone_surrogate["sha256"] = "0" * 64
        missing_at = {k: v for k, v in cls._envelope().items() if k != "at"}
        missing_at["sha256"] = "0" * 64
        return {
            "prev link": (
                cls._line(first)
                + cls._line(cls._sealed(cls._envelope(seq=1, prev="genesis"))),
                "prev link does not match chain",
            ),
            "seq": (
                cls._line(first)
                + cls._line(cls._sealed(cls._envelope(seq=2, prev=first["sha256"]))),
                "bad seq",
            ),
            "missing envelope field": (cls._line(missing_at), "missing required envelope field"),
            "unknown kind": (
                cls._line(cls._sealed(cls._envelope(kind="mystery"))),
                "unknown event kind",
            ),
            "unhashable kind": (
                cls._line(cls._sealed(cls._envelope(kind=[]))),
                "unknown event kind",
            ),
            "wrong schema": (
                cls._line(cls._sealed(cls._envelope(schema="paa-record/2"))),
                "wrong schema",
            ),
            "not an object": (b"[]\n", "not a JSON object"),
            "malformed line": (b"{not json}\n", "not valid JSON"),
            "lone surrogate": (cls._line(lone_surrogate), "cannot be encoded as UTF-8"),
            "not UTF-8": (b"\xff\xfe\x00", "not valid UTF-8"),
            "empty": (b"", "blob is empty"),
            "blank only": (b"\n\n", "blob is empty"),
        }

    def test_record_chain_reader_refuses_each_defect_by_name(self) -> None:
        """Every chain-reader refusal names its defect; none raises.

        The unhashable ``kind`` and the lone surrogate are the regression
        rows: each turned the verdict into an exception (``TypeError`` on set
        membership, ``UnicodeEncodeError`` from the digest) before the
        ``isinstance`` guard and the encode refusal were added.
        """
        for label, (blob, fragment) in self._record_defects().items():
            verdict = evidence_chain_defect("paa-record/1", blob)
            assert verdict is not None, f"{label}: verified as sound"
            assert fragment in verdict, f"{label}: {verdict!r}"

    def test_chain_relaxation_skips_only_the_chain_links(self) -> None:
        """Under redaction the two chain links are relaxed; structure is not."""
        first = self._sealed(self._envelope())
        prev_broken = self._line(first) + self._line(
            self._sealed(self._envelope(seq=1, prev="genesis"))
        )
        row = {"command": ["pytest", "-q"], "exit_code": 0, "state": "tool_executed"}
        relaxed = validate_observed_row_against_evidence(
            "paa-record/1", prev_broken, row, allow_redacted_chain=True
        )
        assert relaxed is None
        assert "prev link does not match" in validate_observed_row_against_evidence(
            "paa-record/1", prev_broken, row
        )
        # The relaxation reaches ``prev`` and ``sha256`` and no further.
        for label, (blob, fragment) in self._record_defects().items():
            if label in {"prev link"}:
                continue
            verdict = validate_observed_row_against_evidence(
                "paa-record/1", blob, row, allow_redacted_chain=True
            )
            assert verdict is not None, f"{label}: relaxed into a pass"
            assert fragment in verdict, f"{label}: {verdict!r}"

    def test_row_fields_are_compared_by_exact_type(self) -> None:
        witness = self._line(self._sealed(self._envelope()))
        good = {
            "command": ["pytest", "-q"],
            "exit_code": 0,
            "state": "tool_executed",
            "command_green": True,
        }
        assert validate_observed_row_against_evidence("paa-record/1", witness, good) is None
        cases = {
            "bool exit code": ({**good, "exit_code": True}, "invalid exit_code"),
            "string exit code": ({**good, "exit_code": "0"}, "invalid exit_code"),
            "float exit code": ({**good, "exit_code": 0.0}, "invalid exit_code"),
            "string command": ({**good, "command": "pytest -q"}, "invalid command"),
            "non-str argv element": ({**good, "command": ["pytest", 1]}, "invalid command"),
            "command_green lies": ({**good, "command_green": False}, "disagrees with exit_code"),
            "command_green is int 1": ({**good, "command_green": 1}, "disagrees with exit_code"),
            "command_green on unknown exit": (
                {**good, "exit_code": None, "command_green": True},
                "disagrees with exit_code",
            ),
            "state": ({**good, "state": "tool_failed"}, "not witnessed"),
        }
        for label, (row, fragment) in cases.items():
            verdict = validate_observed_row_against_evidence("paa-record/1", witness, row)
            assert verdict is not None, f"{label}: verified"
            assert fragment in verdict, f"{label}: {verdict!r}"

    def test_improve_validation_schema_refusals(self) -> None:
        base = {
            "v": 1,
            "kind": "improve-validation/1",
            "command": {"argv": ["pytest"], "exit_code": 0},
        }
        row = {"command": ["pytest"], "exit_code": 0, "state": None}
        assert (
            validate_observed_row_against_evidence(
                "improve-validation/1", json.dumps(base).encode("utf-8"), row
            )
            is None
        )
        cases = {
            "future version": ({**base, "v": 2}, "failed schema validation"),
            "foreign kind": ({**base, "kind": "other/1"}, "failed schema validation"),
            "command absent": ({"v": 1, "kind": "improve-validation/1"}, "missing command object"),
            "command not an object": ({**base, "command": ["pytest"]}, "missing command object"),
            "argv empty": ({**base, "command": {"argv": []}}, "invalid command.argv"),
            "argv not a list": ({**base, "command": {"argv": "pytest"}}, "invalid command.argv"),
            "argv element not a string": (
                {**base, "command": {"argv": ["pytest", 1]}},
                "invalid command.argv",
            ),
            "payload is an array": (["pytest"], "not a JSON object"),
        }
        for label, (payload, fragment) in cases.items():
            verdict = validate_observed_row_against_evidence(
                "improve-validation/1", json.dumps(payload).encode("utf-8"), row
            )
            assert verdict is not None, f"{label}: verified"
            assert fragment in verdict, f"{label}: {verdict!r}"

    def test_observe_schema_refusals(self) -> None:
        base = {
            "schema": "paa-observe-bundle/1",
            "phase": "final",
            "run": {
                "evidence_tier": "T1",
                "resume": "none",
                "run_id": "r1",
                "command": ["pytest", "-q"],
            },
            "child": {"exit_code": 0},
            "classification": {"state": "clean_exit"},
        }
        row = {"command": ["pytest", "-q"], "exit_code": 0, "state": "clean_exit"}
        assert (
            validate_observed_row_against_evidence(
                "paa-observe-bundle/1", json.dumps(base).encode("utf-8"), row
            )
            is None
        )
        def with_run(**changes: object) -> dict:
            return {**base, "run": {**base["run"], **changes}}

        cases = {
            "phase not final": ({**base, "phase": "started"}, "failed schema validation"),
            "tier not T1": (with_run(evidence_tier="T2"), "failed schema validation"),
            "resumed run": (with_run(resume="auto"), "failed schema validation"),
            "anonymous run": (with_run(run_id=""), "failed schema validation"),
            "foreign schema": (
                {**base, "schema": "paa-observe-bundle/2"},
                "failed schema validation",
            ),
            "empty command": (with_run(command=[]), "invalid run.command"),
            "command as a string": (with_run(command="pytest -q"), "invalid run.command"),
            "bool exit code aliases nothing": (
                {**base, "child": {"exit_code": True}},
                "not witnessed",
            ),
        }
        for label, (payload, fragment) in cases.items():
            verdict = validate_observed_row_against_evidence(
                "paa-observe-bundle/1", json.dumps(payload).encode("utf-8"), row
            )
            assert verdict is not None, f"{label}: verified"
            assert fragment in verdict, f"{label}: {verdict!r}"
        # ``True`` in the evidence is not ``1`` in the row, whichever side.
        assert "not witnessed" in validate_observed_row_against_evidence(
            "paa-observe-bundle/1",
            json.dumps({**base, "child": {"exit_code": True}}).encode("utf-8"),
            {**row, "exit_code": 1, "state": "clean_exit"},
        )

    def test_unsupported_or_mismatched_evidence_kind_is_refused(self) -> None:
        record = self._line(self._sealed(self._envelope()))
        row = {"command": ["pytest", "-q"], "exit_code": 0, "state": "tool_executed"}
        assert validate_observed_row_against_evidence("arbitrary-text/1", record, row) == (
            "unsupported evidence kind 'arbitrary-text/1' for observed row"
        )
        # A supported kind naming the wrong artifact: flight-record bytes
        # read as an observe bundle are not one.
        as_observe = validate_observed_row_against_evidence(
            "paa-observe-bundle/1", record, row
        )
        assert as_observe is not None
        assert evidence_chain_defect("improve-validation/1", record) is not None

    # -- the same refusals through verify_bundle and build_bundle -------------

    @classmethod
    def _honest_event(cls) -> dict:
        return cls._envelope()["data"]

    @classmethod
    def _build_record_bundle(
        cls,
        ws: Path,
        out: Path,
        *,
        events: list[dict] | None = None,
        redaction=None,
    ) -> str:
        """A bundle carrying one honest flight record and a row citing it."""
        blob, digest = cls._write_record_blob(
            out.parent / f"{out.name}-flight.jsonl", events or [{"data": cls._honest_event()}]
        )
        build_bundle(
            out_dir=out,
            workspace=ws,
            goal="a recorded command",
            extra_evidence=[("record", blob, {"kind": "paa-record/1", "run_id": "r1"})],
            observed_command_rows=[
                {
                    "command": ["pytest", "-q"],
                    "evidence_sha256": digest,
                    "exit_code": 0,
                    "state": "tool_executed",
                }
            ],
            redaction=redaction,
            key=load_or_generate_key(cls._key_path(out.parent)),
        )
        return digest

    @classmethod
    def _cites(cls, digest: str, command: list[str]) -> tuple[list[dict], list[dict]]:
        """The evidence row and the observed command row citing ``digest``."""
        evidence = [
            {
                "kind": "paa-record/1",
                "run_id": "r1",
                "sha256": digest,
                "index_role": "evidence:record:r1",
            }
        ]
        commands = [
            {
                "command": command,
                "source": "observed",
                "evidence_sha256": digest,
                "exit_code": 0,
                "state": "tool_executed",
                "command_green": True,
            }
        ]
        return evidence, commands

    def _swap_record_and_resign(
        self,
        bundle: Path,
        key_path: Path,
        good_digest: str,
        new_bytes: bytes,
        *,
        evidence_rows: list[dict],
        command_rows: list[dict],
    ) -> None:
        """Replace the cited record blob and re-sign so only its content changes.

        The index, the evidence row and the command row all follow the new
        digest: signature, chain and index stay valid, so the only thing left
        to catch the swap is reading the blob.
        """
        new_digest = hashlib.sha256(new_bytes).hexdigest()
        target = _blob_path(bundle, new_digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(new_bytes)
        manifest = read_manifest(bundle / "manifest.json")
        for entry in manifest["blobs"]:
            if entry["sha256"] == good_digest:
                entry["sha256"] = new_digest
                entry["bytes"] = len(new_bytes)
        _write_manifest(bundle, manifest)
        evidence = [{**r, "sha256": new_digest} for r in evidence_rows]
        commands = [{**r, "evidence_sha256": new_digest} for r in command_rows]
        self._resign_section(bundle, key_path, "evidence", {"bundles": evidence})
        self._resign_section(bundle, key_path, "commands", {"entries": commands})

    @pytest.mark.parametrize(
        ("label", "fragment"),
        [
            ("prev link", "prev link does not match chain"),
            ("seq", "bad seq"),
            ("missing envelope field", "missing required envelope field"),
            ("unknown kind", "unknown event kind"),
            ("unhashable kind", "unknown event kind"),
            ("wrong schema", "wrong schema"),
            ("not an object", "not a JSON object"),
            ("malformed line", "not valid JSON"),
            ("lone surrogate", "cannot be encoded as UTF-8"),
            ("not UTF-8", "not valid UTF-8"),
            ("empty", "blob is empty"),
            ("blank only", "blob is empty"),
        ],
    )
    def test_verify_refuses_signed_bundle_whose_record_is_defective(
        self, git_ws: Path, tmp_path: Path, label: str, fragment: str
    ) -> None:
        """A re-signed defective record is refused by name — never a crash.

        Signed by a producer that holds the key, so integrity is intact and
        only reading the blob can refuse it. The unhashable ``kind`` and the
        lone surrogate rows raised ``TypeError`` / ``UnicodeEncodeError``
        out of ``verify_bundle`` before the guards were added.
        """
        out = tmp_path / "b"
        good = self._build_record_bundle(git_ws, out)
        assert verify_bundle(out).ok
        blob, pinned = self._record_defects()[label]
        assert pinned == fragment
        evidence, commands = self._cites(good, ["pytest", "-q"])
        self._swap_record_and_resign(
            out, self._key_path(tmp_path), good, blob, evidence_rows=evidence, command_rows=commands
        )
        result = verify_bundle(out)
        assert result.ok is False
        assert _check(result, "signature").ok is True
        assert fragment in _check(result, "consistency").detail

    def test_verify_refuses_forged_command_green_on_an_otherwise_honest_row(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        """The policy door reads ``command_green is True``; this is what backs it.

        The argv, exit code and state all match the record — only the derived
        flag lies, so nothing but the ``command_green`` cross-check refuses.
        """
        out = tmp_path / "b"
        good = self._build_record_bundle(git_ws, out)
        _, commands = self._cites(good, ["pytest", "-q"])
        commands[0]["command_green"] = False
        self._resign_section(out, self._key_path(tmp_path), "commands", {"entries": commands})
        result = verify_bundle(out)
        assert result.ok is False
        assert _check(result, "signature").ok is True
        assert "command_green=False disagrees with exit_code=0" in _check(
            result, "consistency"
        ).detail

    def test_verify_refuses_one_digest_declared_under_two_kinds(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "b"
        good = self._build_record_bundle(git_ws, out)
        # Index the same blob under a second role so the exact-set door is
        # satisfied, and declare the second kind as one the observe
        # cross-check skips — the conflict is then this door's alone.
        manifest = read_manifest(out / "manifest.json")
        manifest["blobs"].append(
            {
                "sha256": good,
                "bytes": _blob_path(out, good).stat().st_size,
                "role": "evidence:note:r1",
            }
        )
        _write_manifest(out, manifest)
        evidence, _ = self._cites(good, ["pytest", "-q"])
        evidence.append(
            {
                "kind": "improve-validation/1",
                "run_id": "r1b",
                "sha256": good,
                "index_role": "evidence:note:r1",
            }
        )
        self._resign_section(out, self._key_path(tmp_path), "evidence", {"bundles": evidence})
        result = verify_bundle(out)
        assert result.ok is False
        assert _check(result, "blobs").ok is True
        assert "conflicting kinds" in _check(result, "consistency").detail

    def test_verify_refuses_observed_row_citing_undeclared_evidence(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "b"
        self._build_record_bundle(git_ws, out)
        _, commands = self._cites("e" * 64, ["pytest", "-q"])
        self._resign_section(out, self._key_path(tmp_path), "commands", {"entries": commands})
        result = verify_bundle(out)
        assert result.ok is False
        assert "cites undeclared evidence" in _check(result, "consistency").detail
        # The integrity door refuses it too; both report.
        assert "cites undeclared evidence" in _check(result, "blobs").detail

    def test_verify_refuses_observed_row_whose_evidence_blob_is_missing(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        out = tmp_path / "b"
        good = self._build_record_bundle(git_ws, out)
        _blob_path(out, good).unlink()
        result = verify_bundle(out)
        assert result.ok is False
        assert "unreadable evidence blob" in _check(result, "consistency").detail

    def test_chain_relaxation_reaches_only_the_redacted_digest(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        """The signed ``redacted_evidence_digests`` relaxes exactly those blobs.

        Two records, one redacted (its chain cannot be checked) and one not.
        The plain one is then swapped for a broken-chain copy and re-signed:
        the bundle carries a redaction block naming the *other* digest, so no
        relaxation may reach the plain one.
        """
        redacted_blob, redacted_digest = self._write_record_blob(
            tmp_path / "red.jsonl",
            [
                {
                    "data": {
                        **self._honest_event(),
                        "argv": ["echo", "a"],
                        "note": f"ticket={self._FAKE_TOKEN}",
                    }
                }
            ],
        )
        plain_blob, plain_digest = self._write_record_blob(
            tmp_path / "plain.jsonl",
            [{"data": {**self._honest_event(), "argv": ["echo", "b"]}}],
        )
        out = tmp_path / "b"
        build_bundle(
            out_dir=out,
            workspace=git_ws,
            goal="one redacted, one plain",
            extra_evidence=[
                ("record", redacted_blob, {"kind": "paa-record/1", "run_id": "r1"}),
                ("record", plain_blob, {"kind": "paa-record/1", "run_id": "r2"}),
            ],
            observed_command_rows=[
                {
                    "command": ["echo", "a"],
                    "evidence_sha256": redacted_digest,
                    "exit_code": 0,
                    "state": "tool_executed",
                },
                {
                    "command": ["echo", "b"],
                    "evidence_sha256": plain_digest,
                    "exit_code": 0,
                    "state": "tool_executed",
                },
            ],
            redaction=self._fake_token_rules(),
            key=load_or_generate_key(self._key_path(tmp_path)),
        )
        honest = verify_bundle(out)
        assert honest.ok, [c.detail for c in honest.checks if not c.ok]
        bad, _ = self._write_record_blob(
            tmp_path / "bad.jsonl",
            [{"data": {**self._honest_event(), "argv": ["echo", "b"]}}],
            break_chain=True,
        )
        evidence = [
            {
                "kind": "paa-record/1",
                "run_id": "r1",
                "sha256": redacted_digest,
                "index_role": "evidence:record:r1",
            },
            {
                "kind": "paa-record/1",
                "run_id": "r2",
                "sha256": plain_digest,
                "index_role": "evidence:record:r2",
            },
        ]
        commands = [
            {
                "command": ["echo", "a"],
                "source": "observed",
                "evidence_sha256": redacted_digest,
                "exit_code": 0,
                "state": "tool_executed",
                "command_green": True,
            },
            {
                "command": ["echo", "b"],
                "source": "observed",
                "evidence_sha256": plain_digest,
                "exit_code": 0,
                "state": "tool_executed",
                "command_green": True,
            },
        ]
        self._swap_record_and_resign(
            out,
            self._key_path(tmp_path),
            plain_digest,
            bad.read_bytes(),
            evidence_rows=evidence,
            command_rows=commands,
        )
        result = verify_bundle(out)
        assert result.ok is False
        assert "sha256 does not match envelope" in _check(result, "consistency").detail

    # -- the producer's door --------------------------------------------------

    @classmethod
    def _fake_token_rules(cls) -> object:
        return rules_from_json(
            {
                "schema": REDACTION_SCHEMA,
                "rules": [
                    {
                        "id": "fake-token",
                        "target": "evidence_file",
                        "pattern": "FAKE-TOKEN-[0-9]{4}",
                        "reason": "review fixture",
                    }
                ],
            }
        )

    def test_build_refuses_tampered_record_that_redaction_would_hide(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        """A broken chain is not made trustworthy by carrying a redactable token.

        Redaction rewrites bytes inside the chain's digests, so the redacted
        copy can never be chain-checked; the builder holds the original and
        must prove it before discarding it. The tamper touches a field the
        row never compares, so the row matches — only the chain knows.
        Without the original's check this bundle built and verified green.
        """
        tampered = self._sealed(
            self._envelope(
                data={**self._honest_event(), "note": f"ticket={self._FAKE_TOKEN}"}
            )
        )
        tampered["data"]["duration_ms"] = 2.0  # after hashing
        blob = tmp_path / "flight.jsonl"
        blob.write_bytes(self._line(tampered))
        digest = hashlib.sha256(blob.read_bytes()).hexdigest()
        extra = [("record", blob, {"kind": "paa-record/1", "run_id": "r1"})]
        rows = [
            {
                "command": ["pytest", "-q"],
                "evidence_sha256": digest,
                "exit_code": 0,
                "state": "tool_executed",
            }
        ]
        # Without redaction the chain check refuses it by name.
        with pytest.raises(PaaError, match="sha256 does not match envelope"):
            build_bundle(
                out_dir=tmp_path / "plain",
                workspace=git_ws,
                goal="tampered",
                extra_evidence=extra,
                observed_command_rows=rows,
                key=load_or_generate_key(self._key_path(tmp_path)),
            )
        # Redaction alone must not change that verdict.
        with pytest.raises(PaaError, match="original does not verify"):
            build_bundle(
                out_dir=tmp_path / "redacted",
                workspace=git_ws,
                goal="tampered",
                extra_evidence=extra,
                observed_command_rows=rows,
                redaction=self._fake_token_rules(),
                key=load_or_generate_key(self._key_path(tmp_path)),
            )

    def test_build_refuses_extra_evidence_that_relabels_an_embedded_observe_bundle(
        self, git_ws: Path, tmp_path: Path
    ) -> None:
        """The builder refuses what its own verifier refuses: one digest, two kinds.

        The same bytes indexed as an observe bundle and declared a flight
        record signed cleanly before the check consulted every evidence row;
        the offline verifier then refused the bundle.
        """
        observe = _fake_observe_bundle(git_ws)
        with pytest.raises(PaaError, match="conflicting kinds"):
            build_bundle(
                out_dir=tmp_path / "b",
                workspace=git_ws,
                goal="relabelled",
                test_bundles=[observe],
                extra_evidence=[
                    ("note", observe, {"kind": "paa-record/1", "run_id": "run-0001"})
                ],
                key=load_or_generate_key(self._key_path(tmp_path)),
            )

    @pytest.mark.parametrize(
        ("label", "fragment"),
        [
            ("unhashable kind", "unknown event kind"),
            ("lone surrogate", "cannot be encoded as UTF-8"),
        ],
    )
    def test_build_refuses_hostile_record_lines_as_errors_not_exceptions(
        self, git_ws: Path, tmp_path: Path, label: str, fragment: str
    ) -> None:
        """The producer's door names the defect as a ``PaaError``; it never raises."""
        blob_bytes, _ = self._record_defects()[label]
        blob = tmp_path / "hostile.jsonl"
        blob.write_bytes(blob_bytes)
        with pytest.raises(PaaError, match=fragment):
            build_bundle(
                out_dir=tmp_path / "b",
                workspace=git_ws,
                goal="hostile",
                extra_evidence=[
                    (
                        "record",
                        blob,
                        {
                            "kind": "paa-record/1",
                            "run_id": "r1",
                        },
                    )
                ],
                observed_command_rows=[
                    {
                        "command": ["pytest", "-q"],
                        "evidence_sha256": hashlib.sha256(blob_bytes).hexdigest(),
                        "exit_code": 0,
                        "state": "tool_executed",
                    }
                ],
                key=load_or_generate_key(self._key_path(tmp_path)),
            )
