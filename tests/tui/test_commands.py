"""Tests for the unified command table shared across dashboard, chat, and plain REPL (#320)."""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from paa.tui.chat.app import SLASH_COMMANDS
from paa.tui.chat.plain import PLAIN_SLASH_COMMANDS
from paa.tui.commands import (
    COMMANDS,
    QUIT_SPELLINGS,
    Surface,
    commands_for,
    dashboard_help_lines,
    resolve_command,
    slash_help_map,
)
from paa.tui.dashboard import render_help
from paa.tui.dispatcher import CommandKind, dispatch
from paa.tui.snapshot import Snapshot


def test_canonical_command_names_are_unique() -> None:
    names = [entry.canonical for entry in COMMANDS]
    assert len(names) == len(set(names))


def test_chat_and_plain_slash_maps_are_generated_from_shared_table() -> None:
    assert slash_help_map(Surface.CHAT) == SLASH_COMMANDS
    assert slash_help_map(Surface.PLAIN) == PLAIN_SLASH_COMMANDS


def test_shared_verbs_are_present_on_all_three_surfaces() -> None:
    for verb in ("new", "help", "quit"):
        for surface in Surface:
            assert verb in {e.canonical for e in commands_for(surface)}
    for verb in ("ledger", "doctor"):
        assert verb in {e.canonical for e in commands_for(Surface.DASHBOARD)}
        assert verb in {e.canonical for e in commands_for(Surface.CHAT)}


@pytest.mark.parametrize(
    ("raw", "expected_kind"),
    [
        ("/new fix the bug", CommandKind.NEW),
        ("/drive 12345678-1234-1234-1234-123456789012", CommandKind.DRIVE),
        ("/cancel", CommandKind.CANCEL),
        ("/status 12345678-1234-1234-1234-123456789012", CommandKind.STATUS),
        ("/ledger 12345678-1234-1234-1234-123456789012", CommandKind.LEDGER),
        ("/gate 12345678-1234-1234-1234-123456789012 --approve", CommandKind.GATE),
        ("/doctor", CommandKind.DOCTOR),
        ("/refresh", CommandKind.REFRESH),
        ("/r", CommandKind.REFRESH),
        ("/help", CommandKind.HELP),
        ("/?", CommandKind.HELP),
        ("/h", CommandKind.HELP),
        ("/quit", CommandKind.QUIT),
        ("/q", CommandKind.QUIT),
        ("/:q", CommandKind.QUIT),
        ("/:quit", CommandKind.QUIT),
        ("/exit", CommandKind.QUIT),
        ("/quit!", CommandKind.QUIT),
    ],
)
def test_dashboard_accepts_slash_prefixed_shared_grammar(
    raw: str, expected_kind: CommandKind
) -> None:
    assert dispatch(raw, Snapshot(rows=[])).kind is expected_kind


@pytest.mark.parametrize("spelling", QUIT_SPELLINGS)
def test_quit_aliases_resolve_on_all_surfaces(spelling: str) -> None:
    for surface in Surface:
        assert resolve_command(spelling, surface) == "quit"
        assert resolve_command(f"/{spelling}", surface) == "quit"


@pytest.mark.parametrize("spelling", ["help", "?", "h"])
def test_help_aliases_resolve_on_all_surfaces(spelling: str) -> None:
    for surface in Surface:
        assert resolve_command(spelling, surface) == "help"
        assert resolve_command(f"/{spelling}", surface) == "help"


def test_the_agent_handoff_is_a_chat_only_command() -> None:
    """``/agent`` (#424) is dispatched by ChatApp alone, so it is catalogued for CHAT.

    The palette recurrence lock in ``test_chat_app.py`` requires the chat
    palette's slash set to equal ``SLASH_COMMANDS``; a palette spec without a
    catalogue row breaks it.
    """
    assert resolve_command("agent", Surface.CHAT) == "agent"
    assert resolve_command("/agent", Surface.CHAT) == "agent"
    assert resolve_command("agent", Surface.PLAIN) is None
    assert resolve_command("agent", Surface.DASHBOARD) is None


def test_double_slash_is_never_a_command() -> None:
    for surface in Surface:
        assert resolve_command("//help", surface) is None
        assert resolve_command("//quit", surface) is None
    with pytest.raises(ValueError, match="unknown command"):
        dispatch("//help", Snapshot(rows=[]))


def test_dashboard_help_renders_from_shared_table() -> None:
    buf = io.StringIO()
    Console(file=buf, width=100, force_terminal=False).print(render_help())
    rendered = buf.getvalue()
    for line in dashboard_help_lines():
        if line:
            assert line in rendered


def test_surface_usage_matches_runtime_contract() -> None:
    by_name = {entry.canonical: entry for entry in COMMANDS}
    assert by_name["new"].usage_for(Surface.DASHBOARD) == "<goal>"
    assert by_name["new"].usage_for(Surface.CHAT) == "[<name>]"
    assert by_name["new"].usage_for(Surface.PLAIN) == "[<name>]"
    assert by_name["ledger"].usage_for(Surface.DASHBOARD) == "<id>"
    assert by_name["ledger"].usage_for(Surface.CHAT) == ""


def test_naming_usage_is_the_well_formed_choice_grammar() -> None:
    """The ``naming`` entry's usage is a balanced choice token (#320 review).

    The value is inert today — ``usage_for`` only renders through
    ``dashboard_syntax`` and ``naming`` is not a dashboard verb — so a
    mangled token would survive until the first plain/chat help renderer
    consumes it. Pin the exact well-formed grammar: one optional argument,
    the literal keywords ``manual`` or ``auto``.
    """
    by_name = {entry.canonical: entry for entry in COMMANDS}
    assert by_name["naming"].usage == "[manual|auto]"
    for surface in (Surface.CHAT, Surface.PLAIN):
        assert by_name["naming"].usage_for(surface) == "[manual|auto]"


async def test_chat_app_dispatch_slash_resolves_aliases() -> None:
    from types import SimpleNamespace

    from paa.tui.chat.app import ChatApp

    events: list[str] = []

    async def fake_quit() -> None:
        events.append("quit")

    chat = SimpleNamespace(
        journal=SimpleNamespace(log=lambda *args, **kwargs: None),
        system_line=lambda msg: events.append(f"system:{msg}"),
        show_help=lambda: events.append("help"),
        action_quit=fake_quit,
    )
    await ChatApp._dispatch_slash(chat, "/?")
    await ChatApp._dispatch_slash(chat, "/exit")
    assert events == ["help", "quit"]


def test_plain_chat_dispatch_slash_resolves_aliases() -> None:
    from types import SimpleNamespace

    from paa.tui.chat.plain import PlainChat

    notes: list[str] = []
    plain = SimpleNamespace(
        _journal=SimpleNamespace(log=lambda *args, **kwargs: None),
        _print_help=lambda: notes.append("help"),
        _note=notes.append,
        _stop=False,
    )
    PlainChat._dispatch_slash(plain, "/?")
    assert notes == ["help"]
    assert plain._stop is False
    PlainChat._dispatch_slash(plain, "/exit")
    assert plain._stop is True
