"""Does the documentation describe the tool that exists?

Only mechanically checkable claims: a path named as a file, a ``fugue``
sub-command, a flag shown in an example, the CSV headers. Prose is not checked
and could not be.

This exists because a refactor moves things and the prose does not follow.
Every failure it reports here was real: a skill still told you to run
``--ablation`` after the flag became ``--sweep ablation``, and pointed at
``registry/profile_resources.py`` after the profiler moved to ``profiling/``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DOCS = [
    REPO / "README.md",
    REPO / "AGENTS.md",
    *sorted((REPO / ".claude" / "skills").rglob("SKILL.md")),
]

#: Paths under here are what a *user* creates — an experiments.json of their
#: own, profiles they measure. The directory is what must exist, not the file.
USER_DATA = "registry/"

_PATH = re.compile(
    r"`((?:core|helpers|figs|profiling|registry|tests|thesis)/[\w./-]+)`"
)
#: Backticked, so Spanish prose that happens to follow the word "fugue" is not
#: mistaken for a command.
_COMMAND = re.compile(r"`fugue ([a-z][a-z-]*)")
_RUN_FLAGS = re.compile(r"`fugue run ([^`]*)`")


def _docs() -> list[tuple[Path, str]]:
    return [(d, d.read_text()) for d in DOCS if d.exists()]


def test_every_path_the_docs_name_exists() -> None:
    missing = []
    for doc, text in _docs():
        for raw in {m.group(1) for m in _PATH.finditer(text)}:
            if raw.startswith(USER_DATA):
                assert (REPO / USER_DATA).is_dir()
                continue
            if not (REPO / raw).exists():
                missing.append(f"{doc.relative_to(REPO)} → {raw}")
    assert not missing, "paths named in the docs that do not exist:\n" + "\n".join(
        missing
    )


def test_every_command_the_docs_show_is_real() -> None:
    from core.commands import _COMMANDS

    known = set(_COMMANDS)
    unknown = []
    for doc, text in _docs():
        for cmd in {m.group(1) for m in _COMMAND.finditer(text)}:
            if cmd not in known:
                unknown.append(f"{doc.relative_to(REPO)} → fugue {cmd}")
    assert not unknown, "commands shown that do not exist:\n" + "\n".join(unknown)


def test_every_flag_the_examples_use_is_accepted() -> None:
    help_text = subprocess.run(
        [sys.executable, "-m", "core.commands", "run", "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout
    unknown = []
    for doc, text in _docs():
        for m in _RUN_FLAGS.finditer(text):
            for flag in re.findall(r"(--[a-z][\w-]*)", m.group(1)):
                if flag not in help_text:
                    unknown.append(f"{doc.relative_to(REPO)} → fugue run {flag}")
    assert not unknown, "flags shown that the parser rejects:\n" + "\n".join(unknown)


@pytest.mark.parametrize("name", ["master_groups.csv", "master_individual.csv"])
def test_the_documented_csv_header_is_the_one_written(name: str) -> None:
    from helpers.artifacts import GROUP_COLUMNS, INDIVIDUAL_COLUMNS

    columns = GROUP_COLUMNS if "groups" in name else INDIVIDUAL_COLUMNS
    agents = (REPO / "AGENTS.md").read_text()
    m = re.search(rf"\*\*{re.escape(name)}\*\* \((\d+)\): `([^`]+)`", agents)
    assert m, f"AGENTS.md does not document {name}'s header"
    assert [c.strip() for c in m.group(2).split(",")] == list(columns)
    assert int(m.group(1)) == len(columns)
