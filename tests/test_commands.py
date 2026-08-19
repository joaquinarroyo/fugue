"""Tests for the ``fugue`` sub-command dispatcher.

The dispatch table is a dict of strings, so a typo in a module path or a
renamed ``main`` would only surface the first time somebody runs that
sub-command on a GPU box. These tests resolve every target at import time
instead.
"""

from __future__ import annotations

import importlib

import pytest

from core import commands


def test_every_command_resolves_to_a_callable() -> None:
    for name, (target, help_text) in commands._COMMANDS.items():
        module_name, _, attribute = target.partition(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, attribute)), f"{name} -> {target}"
        assert help_text, f"{name} has no help line"


def test_every_command_appears_in_the_help_sections() -> None:
    listed = {name for _, names in commands._SECTIONS for name in names}
    assert listed == set(commands._COMMANDS)


def test_no_arguments_prints_usage_and_fails(capsys: pytest.CaptureFixture) -> None:
    assert commands.main([]) == 2
    assert "usage: fugue <command>" in capsys.readouterr().err


def test_help_succeeds(capsys: pytest.CaptureFixture) -> None:
    assert commands.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "usage: fugue <command>" in out
    assert "campaign" in out


def test_unknown_command_suggests_the_closest_one(
    capsys: pytest.CaptureFixture,
) -> None:
    assert commands.main(["campain"]) == 2
    assert "Did you mean `fugue campaign`?" in capsys.readouterr().err


def test_bare_flag_says_a_command_comes_first(capsys: pytest.CaptureFixture) -> None:
    assert commands.main(["--exp", "E01"]) == 2
    assert "fugue takes a command first" in capsys.readouterr().err


def test_remaining_argv_is_forwarded_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(commands, "_list", lambda argv: seen.append(list(argv)))
    commands.main(["list", "--whatever", "x"])
    assert seen == [["--whatever", "x"]]


def test_exit_code_comes_from_the_sub_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands, "_validate", lambda argv: 3)
    assert commands.main(["validate"]) == 3


def test_commands_without_options_reject_arguments() -> None:
    with pytest.raises(SystemExit):
        commands._list(["--all"])


def test_campaign_runs_the_matching_script(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[list[str]] = []

    def fake_call(cmd: list[str]) -> int:
        called.append(cmd)
        return 0

    monkeypatch.setattr(commands.subprocess, "call", fake_call)

    assert commands._campaign(["ablation", "A,B"]) == 0

    (cmd,) = called
    assert cmd[0] == "bash"
    assert cmd[1].endswith("scripts/run_ablation.sh")
    assert cmd[2:] == ["A,B"]


def test_campaign_rejects_an_unknown_name() -> None:
    with pytest.raises(SystemExit, match="unknown campaign"):
        commands._campaign(["everything"])


def test_every_campaign_script_exists() -> None:
    for name, script in commands._CAMPAIGNS.items():
        path = commands.paths.REPO_ROOT / "scripts" / script
        assert path.exists(), f"campaign {name} points at a missing {path}"
