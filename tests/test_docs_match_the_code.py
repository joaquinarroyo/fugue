"""Does the documentation describe the tool that exists?

Only mechanically checkable claims: a path named as a file, a ``fugue``
sub-command, a flag shown in an example, the CSV headers. Prose is not checked
and could not be.

This exists because a refactor moves things and the prose does not follow.
Every failure it reports here was real: a skill still told you to run
``--ablation`` after the flag became ``--sweep ablation``, and pointed at
``registry/profile_resources.py`` after the profiler moved to ``profiling/``.

Two kinds of drift it still cannot see, both found by hand:

* A flag listed in a table with no command next to it. ``--executors`` was
  once documented under one plotting command that rejected it while another
  accepted it — so nothing short of attributing the table to a command tells
  them apart.
* A wrong *value* for a right flag: a flag that exists given choices that do
  not; only running it says so.
"""

from __future__ import annotations

import functools
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
#: The installable skills, read from ``skills/`` only: ``.claude/skills`` holds
#: symlinks to the same files, and reading both would report each drift twice.
SKILLS = REPO / "skills"
#: Where the CSV headers are written down, once. AGENTS.md links to it.
COLUMNS = SKILLS / "fugue-results" / "references" / "columns.md"
DOCS = [
    REPO / "README.md",
    REPO / "AGENTS.md",
    REPO / "examples" / "README.md",
    *sorted(SKILLS.rglob("*.md")),
]

#: Paths under here are what a *user* creates — an experiments.json of their
#: own, profiles they measure. Neither ships, and the directory is created by
#: whichever writes first, so a fresh checkout has nothing there to check.
USER_DATA = "registry/"

#: Any backticked token that looks like a repo-relative path. Listing the
#: top-level directories instead was the hole that let this test pass while
#: five documents routed people to an ``experiments/`` package that the
#: refactor had deleted: a path is invisible to a prefix list precisely when
#: the prefix is the thing that stopped existing.
_PATH = re.compile(r"`([\w.][\w.-]*(?:/[\w.-]+)+/?)`")

#: What a documented path ends in when it names something in the tree.
_SOURCE_SUFFIXES = (
    ".py",
    ".md",
    ".json",
    ".sh",
    ".tex",
    ".csv",
    ".yml",
    ".yaml",
    ".pdf",
    ".png",
    ".toml",
    ".txt",
    ".bib",
)

#: Written at runtime, not in the tree: nothing to assert before a first run.
_RUNTIME = ("runs/", "/tmp/")

#: Stand-ins in an example, naming no particular file.
_PLACEHOLDERS = ("path/to/", "your/", "my_lab/")

#: Environment assignments in front of a call: ``FUGUE_PLUGINS=x fugue run``
#: is a call to ``fugue run``, and most plugin examples are written that way.
_ENV = r"(?:[A-Z_][A-Z0-9_]*=\S*\s+)*"
#: Backticked, so Spanish prose that happens to follow the word "fugue" is not
#: mistaken for a command.
_COMMAND = re.compile(rf"`{_ENV}fugue ([a-z][a-z-]*)")
#: Every sub-command, not just ``run`` — a flag on another one sat wrong in a
#: skill for as long as this only looked at ``run``.
_ANY_FLAGS = re.compile(rf"`{_ENV}fugue ([a-z][a-z-]*) ([^`]*)`")
#: And most examples are not inline at all: they live in fenced blocks.
_FENCE = re.compile(r"```([\w+-]*)\n(.*?)```", re.S)
_SHELL = ("", "bash", "sh", "console", "shell")
_FENCED_CALL = re.compile(rf"^\s*(?:\$ )?{_ENV}fugue ([a-z][a-z-]*)([^\n#]*)", re.M)
#: A line ending in a backslash goes on on the next one: the flags of a long
#: example sit past the break, where a line-based match never read them.
_CONTINUATION = re.compile(r"\s*\\\n\s*")


def _docs() -> list[tuple[Path, str]]:
    return [(d, d.read_text()) for d in DOCS if d.exists()]


def _fugue_calls(text: str) -> list[tuple[str, str]]:
    """Every ``fugue <cmd> <rest>`` a document shows, inline or in a block."""
    calls = [(m.group(1), m.group(2)) for m in _ANY_FLAGS.finditer(text)]
    for lang, body in _FENCE.findall(text):
        if lang.lower() in _SHELL:
            body = _CONTINUATION.sub(" ", body)
            calls += [(m.group(1), m.group(2)) for m in _FENCED_CALL.finditer(body)]
    return calls


def test_the_call_finder_reads_prefixed_and_continued_calls() -> None:
    """The two shapes the finder used to skip, so their flags went unchecked."""
    doc = (
        "```bash\n"
        "FUGUE_PLUGINS=x.py FUGUE_EXPERIMENTS_DIR=e fugue validate --exp A\n"
        "fugue run --exp A \\\n    --exec seq --epochs 1\n"
        "```\n"
        "and inline `FUGUE_OFFLINE=1 fugue prefetch --all`."
    )
    calls = _fugue_calls(doc)
    assert ("prefetch", "--all") in calls
    assert ("validate", " --exp A") in calls
    assert ("run", " --exp A --exec seq --epochs 1") in calls


def _is_a_path_claim(raw: str) -> bool:
    """Whether a slashed token is claiming that a file or directory exists.

    Deliberately not "does its first segment exist": a deleted directory is
    exactly the drift worth catching, and testing the head would filter it out
    for the same reason it went stale. What separates a path claim from
    ``astral-sh/ruff`` is the file extension, or an explicit trailing slash.
    """
    if raw.startswith(("http", "/")) or any(c in raw for c in "*{}"):
        return False
    if raw.startswith(_RUNTIME) or raw.startswith(_PLACEHOLDERS):
        return False
    return raw.endswith("/") or raw.rsplit("/", 1)[-1].endswith(_SOURCE_SUFFIXES)


def test_every_path_the_docs_name_exists() -> None:
    missing = []
    for doc, text in _docs():
        for raw in {m.group(1) for m in _PATH.finditer(text)}:
            if not _is_a_path_claim(raw):
                continue
            if raw.startswith(USER_DATA):
                continue
            if not (REPO / raw.rstrip("/")).exists():
                missing.append(f"{doc.relative_to(REPO)} → {raw}")
    assert not missing, "paths named in the docs that do not exist:\n" + "\n".join(
        missing
    )


def test_every_command_the_docs_show_is_real() -> None:
    from fugue.core.commands import _COMMANDS

    known = set(_COMMANDS)
    unknown = []
    for doc, text in _docs():
        # Fenced calls too: `plotter`, `prefetch`, `tables`, `list` and
        # `validate` appear only inside code blocks, where a backtick-anchored
        # regex never looked — rename one and nothing would notice.
        shown = {m.group(1) for m in _COMMAND.finditer(text)}
        shown |= {cmd for cmd, _ in _fugue_calls(text)}
        for cmd in shown:
            if cmd not in known:
                unknown.append(f"{doc.relative_to(REPO)} → fugue {cmd}")
    assert not unknown, "commands shown that do not exist:\n" + "\n".join(unknown)


@functools.cache
def _help(command: str) -> str:
    return subprocess.run(
        [sys.executable, "-m", "fugue.core.commands", command, "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
    ).stdout


def test_every_flag_the_examples_use_is_accepted() -> None:
    from fugue.core.commands import _COMMANDS

    unknown = []
    for doc, text in _docs():
        for command, rest in _fugue_calls(text):
            if command not in _COMMANDS:
                continue  # the sub-command test owns that failure
            help_text = _help(command)
            for flag in re.findall(r"(--[a-z][\w-]*)", rest):
                # Whole flag, not a substring: a prefix such as `--max` is in
                # the help text of `--max-parallel` but argparse may reject it
                # as ambiguous.
                if not re.search(rf"{re.escape(flag)}\b", help_text):
                    unknown.append(f"{doc.relative_to(REPO)} → fugue {command} {flag}")
    assert not unknown, "flags shown that the parser rejects:\n" + "\n".join(unknown)


@pytest.mark.parametrize("name", ["master_groups.csv", "master_individual.csv"])
def test_the_documented_csv_header_is_the_one_written(name: str) -> None:
    from fugue.helpers.artifacts import GROUP_COLUMNS, INDIVIDUAL_COLUMNS

    columns = GROUP_COLUMNS if "groups" in name else INDIVIDUAL_COLUMNS
    doc = COLUMNS.read_text()
    m = re.search(rf"\*\*{re.escape(name)}\*\* \((\d+)\): `([^`]+)`", doc)
    assert m, f"{COLUMNS.relative_to(REPO)} does not document {name}'s header"
    assert [c.strip() for c in m.group(2).split(",")] == list(columns)
    assert int(m.group(1)) == len(columns)


_FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n", re.S)


@pytest.mark.parametrize(
    "skill", sorted(p.parent.name for p in SKILLS.glob("*/SKILL.md"))
)
def test_every_skill_follows_the_agent_skills_spec(skill: str) -> None:
    """What `npx skills add` and the agents that load a skill rely on: a
    name equal to its directory, a description short enough to be indexed,
    and a body short enough to be read whole."""
    text = (SKILLS / skill / "SKILL.md").read_text()
    m = _FRONTMATTER.match(text)
    assert m, f"{skill}: no YAML frontmatter"
    fields = dict(
        line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line
    )
    assert fields.get("name") == skill
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", skill) and len(skill) <= 64
    assert 0 < len(fields.get("description", "")) <= 1024
    assert len(text.splitlines()) < 500


def test_the_dev_skills_are_the_installable_ones() -> None:
    """``.claude/skills`` links to ``skills/`` and holds nothing of its own,
    so the agent working on the repo reads what a user installs."""
    linked = REPO / ".claude" / "skills"
    for entry in linked.iterdir():
        assert entry.is_symlink(), f"{entry.name} is a copy, not a link"
        assert entry.resolve() == (SKILLS / entry.name).resolve()
    assert {e.name for e in linked.iterdir()} == {
        p.parent.name for p in SKILLS.glob("*/SKILL.md")
    }
