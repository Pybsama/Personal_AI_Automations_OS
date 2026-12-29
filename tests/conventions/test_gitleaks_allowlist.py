"""Regression test ensuring .gitleaks.toml allowlists .env.example placeholders."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GITLEAKS_CONFIG = REPO_ROOT / ".gitleaks.toml"
ENV_EXAMPLE = REPO_ROOT / ".env.example"


def _load_gitleaks_config() -> dict[str, object]:
    with GITLEAKS_CONFIG.open("rb") as handle:
        return tomllib.load(handle)


def _env_example_value(key: str) -> str:
    pattern = re.compile(rf"^{re.escape(key)}=(.*)$", re.MULTILINE)
    match = pattern.search(ENV_EXAMPLE.read_text(encoding="utf-8"))
    assert match is not None, f"{key} not found in {ENV_EXAMPLE}"
    return match.group(1).strip()


def _secret_allowlist_regexes(config: dict[str, object] | None = None) -> list[str]:
    """Collect the regexes of every secret-targeted ``[[allowlists]]`` block.

    :param config: a parsed gitleaks config; defaults to the repo's ``.gitleaks.toml``.
    :return: every regex string gitleaks applies to the matched secret.
    """
    if config is None:
        config = _load_gitleaks_config()
    allowlists = config.get("allowlists")
    assert isinstance(allowlists, list) and allowlists, (
        ".gitleaks.toml must define at least one [[allowlists]] entry"
    )

    regexes: list[str] = []
    for entry in allowlists:
        if not isinstance(entry, dict):
            continue
        # gitleaks defaults an omitted ``regexTarget`` to "secret", so a block
        # that forgets the key is honoured exactly like ``regexTarget = "secret"``
        # and must be held to the same invariants (anchoring, no wide match).
        if entry.get("regexTarget", "secret") != "secret":
            continue
        entries = entry.get("regexes", [])
        if not isinstance(entries, list):
            continue
        regexes.extend(pattern for pattern in entries if isinstance(pattern, str))

    assert regexes, ".gitleaks.toml must define at least one secret-targeted allowlist regex"
    return regexes


def _assert_secret_regexes_anchored(regexes: list[str]) -> None:
    """Every secret-targeted allowlist regex must match exactly one placeholder."""
    for pattern in regexes:
        assert pattern.startswith("^") and pattern.endswith("$"), (
            f"secret allowlist regex must be start/end anchored (^...$): {pattern!r}"
        )


def test_gitleaks_toml_parses_and_allowlists_openrouter_placeholder() -> None:
    """Ensure .gitleaks.toml is valid TOML and strictly allowlists the placeholder."""
    regexes = _secret_allowlist_regexes()
    _assert_secret_regexes_anchored(regexes)

    placeholder = _env_example_value("OPENROUTER_API_KEY")
    assert placeholder == "sk-or-v1-REPLACE_ME", (
        f"unexpected OPENROUTER_API_KEY placeholder in .env.example: {placeholder!r}"
    )

    assert any(re.fullmatch(pattern, placeholder) for pattern in regexes), (
        f".gitleaks.toml has no regexTarget='secret' allowlist matching {placeholder!r}"
    )


def test_gitleaks_allowlist_rejects_near_misses_and_real_key_shapes() -> None:
    """Ensure the secret allowlist does not match near-miss or realistic keys."""
    regexes = _secret_allowlist_regexes()
    non_matching = [
        "sk-or-v1-REPLACE_ME_EXTRA",
        "prefix-sk-or-v1-REPLACE_ME",
        "sk-or-v1-replace_me",
        "sk-or-v1-" + "0123456789abcdef" * 4,
    ]
    for candidate in non_matching:
        for pattern in regexes:
            assert re.fullmatch(pattern, candidate) is None, (
                f"allowlist regex {pattern!r} unexpectedly matched {candidate!r}"
            )


def test_guard_includes_allowlist_blocks_without_regex_target() -> None:
    """A block that omits ``regexTarget`` is secret-targeted (gitleaks' default).

    Such a block suppresses findings exactly like ``regexTarget = "secret"``, so
    the guard must inspect its regexes: an unanchored entry there would
    otherwise slip past both invariants above. A block that explicitly targets
    something other than the secret (``line``) stays out of scope.
    """
    config: dict[str, object] = {
        "allowlists": [
            {"regexTarget": "line", "regexes": ["^line-targeted-not-inspected$"]},
            {"regexes": ["sk-or-v1-REPLACE_ME$"]},
        ],
    }
    regexes = _secret_allowlist_regexes(config)
    assert regexes == ["sk-or-v1-REPLACE_ME$"], (
        "an [[allowlists]] block without regexTarget is secret-targeted and must be inspected"
    )
    with pytest.raises(AssertionError, match="start/end anchored"):
        _assert_secret_regexes_anchored(regexes)
