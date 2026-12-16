"""``fugue`` — the one entry point.

Everything runnable hangs off this dispatcher: running experiments, profiling a
GPU, prefetching datasets, rendering figures. Before this there were three
console scripts plus a dozen ``python -m`` module paths that existed only in the
README, so knowing what could be run meant reading the README instead of asking
the tool.

Sub-commands are dispatched by hand rather than with ``argparse`` sub-parsers.
Each underlying tool already owns a complete parser, and sub-parsers would mean
rebuilding those here (and keeping the copies in sync). Dispatch forwards the
remaining argv untouched, so ``fugue profile --help`` prints the profiler's
own help, flag for flag.

Imports are lazy on purpose: ``fugue list`` and ``fugue run --help`` must not
pay for torch.
"""

from __future__ import annotations

import argparse
import difflib
import importlib
import sys
from collections.abc import Sequence

# Sub-command → ("module:attribute", one-line help). The attribute is called
# with the remaining argv and may return an exit code (None means 0).
_COMMANDS: dict[str, tuple[str, str]] = {
    # The parser, not the runner: `fugue run --help` and a rejected flag are
    # answered without importing torch. `core/parser.py` reaches for
    # `core/cli.py` once there is a run to start.
    "run": (
        "fugue.core.parser:run",
        "Run experiments: one, a range, or a whole matrix",
    ),
    "list": ("fugue.core.commands:_list", "List available experiments"),
    "validate": (
        "fugue.core.commands:_validate",
        "Check a command line and every experiment, before a run",
    ),
    "profile": (
        "fugue.profiling.profile_resources:main",
        "Measure VRAM/RAM profiles on the active GPU",
    ),
    "simulate": (
        "fugue.profiling.sim_layouts:main",
        "Show how new profiles would move the computed layout",
    ),
    "prefetch": ("fugue.helpers.prefetch:main", "Download datasets before a run"),
}

# Only for `fugue --help`; dispatch itself does not care about the grouping.
_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Experiments", ("run", "list", "validate")),
    ("Resources", ("profile", "simulate", "prefetch")),
)


def _usage() -> str:
    width = max(len(name) for name in _COMMANDS)
    lines = [
        "fugue — GPU concurrency benchmarks for neural network training",
        "",
        "usage: fugue <command> [options]",
    ]
    for title, names in _SECTIONS:
        lines += ["", f"{title}:"]
        lines += [f"  {name:<{width}}  {_COMMANDS[name][1]}" for name in names]
    lines += [
        "",
        "`fugue <command> --help` prints the options of that command.",
    ]
    return "\n".join(lines)


def _no_arguments(command: str, argv: Sequence[str]) -> None:
    """Parse the arguments of a sub-command that takes none: ``--help`` prints
    its usage, like every other command's, and anything else is refused."""
    parser = argparse.ArgumentParser(
        prog=f"fugue {command}", description=_COMMANDS[command][1]
    )
    parser.parse_args(list(argv))


def _list(argv: Sequence[str]) -> None:
    _no_arguments("list", argv)
    from fugue.core.cli import ExperimentRunner

    ExperimentRunner.list_experiments()


def _validate(argv: Sequence[str]) -> int:
    """Check a command line and every experiment, running nothing.

    Takes the flags of ``fugue run``: parsing them runs the same
    :func:`~core.options.validate_inputs` a run does, so a command line can be
    checked before it is sent to a GPU host.
    """
    from fugue.core.parser import build_parser

    parser = build_parser()
    parser.prog = "fugue validate"
    parser.description = "Check a command line and every experiment, running nothing"
    parser.parse_args(argv)
    from fugue.core.cli import ExperimentRunner

    return ExperimentRunner.validate_experiments()


def main(argv: Sequence[str] | None = None) -> int:
    # Before anything can import torch -- plugins included, which load next.
    from fugue.helpers.runtime_env import setup_process_env

    setup_process_env()
    args = list(sys.argv[1:] if argv is None else argv)

    if not args:
        print(_usage(), file=sys.stderr)
        return 2
    if args[0] in ("-h", "--help", "help"):
        print(_usage())
        return 0

    name, rest = args[0], args[1:]
    if name not in _COMMANDS:
        hint = difflib.get_close_matches(name, _COMMANDS, n=1)
        suggestion = f" Did you mean `fugue {hint[0]}`?" if hint else ""
        if name.startswith("-"):
            suggestion = (
                " fugue takes a command first, e.g. `fugue run --exp demo-ensemble`."
            )
        print(f"fugue: unknown command {name!r}.{suggestion}", file=sys.stderr)
        print(f"\n{_usage()}", file=sys.stderr)
        return 2

    # Before anything reads a registry. Plugins register models, datasets,
    # experiments, executors, workloads, tasks, optimizers and
    # comparisons — and a parser built before they load offers none of
    # them: `--exec mine` was rejected as an invalid choice while the
    # module that registers it sat unimported.
    from fugue.helpers.registry import load_plugins

    load_plugins()

    target, _ = _COMMANDS[name]
    module_name, _, attribute = target.partition(":")
    module = importlib.import_module(module_name)
    result = getattr(module, attribute)(rest)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
