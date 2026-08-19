"""``fugue`` — the one entry point.

Everything runnable hangs off this dispatcher: running an experiment, profiling
a GPU, prefetching datasets, rendering figures, launching a whole campaign.
Before this there were three console scripts plus a dozen ``python -m`` module
paths that existed only in the README, so knowing what could be run meant
reading the README instead of asking the tool.

Sub-commands are dispatched by hand rather than with ``argparse`` sub-parsers.
Each underlying tool already owns a complete parser, and sub-parsers would mean
rebuilding those here (and keeping the copies in sync). Dispatch forwards the
remaining argv untouched, so ``fugue plots --help`` prints the plot generator's
own help, flag for flag.

Imports are lazy on purpose: ``fugue list`` must not pay for matplotlib, and
``fugue plots`` must not pay for torch.
"""

from __future__ import annotations

import difflib
import importlib
import subprocess
import sys
from collections.abc import Sequence

from helpers import paths

# Sub-command → ("module:attribute", one-line help). The attribute is called
# with the remaining argv and may return an exit code (None means 0).
_COMMANDS: dict[str, tuple[str, str]] = {
    "run": ("core.cli:run", "Run one experiment"),
    "list": ("core.commands:_list", "List available experiments"),
    "validate": (
        "core.commands:_validate",
        "Check every experiment resolves: models, datasets, profiles",
    ),
    "campaign": ("core.commands:_campaign", "Run a whole campaign of experiments"),
    "profile": (
        "registry.profile_resources:main",
        "Measure VRAM/RAM profiles on the active GPU",
    ),
    "simulate": (
        "registry.sim_layouts:main",
        "Show how new profiles would move the computed layout",
    ),
    "prefetch": ("helpers.prefetch:main", "Download datasets before a run"),
    "plots": ("figs.gen_all_plots:main", "Generate every figure and LaTeX table"),
    "plotter": (
        "figs.plotter:main",
        "Plot manually: pick executors, experiments, grouping",
    ),
    "tables": ("figs.gen_tables:main", "Generate the LaTeX tables only"),
}

# Only for `fugue --help`; dispatch itself does not care about the grouping.
_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Experiments", ("run", "list", "validate", "campaign")),
    ("Resources", ("profile", "simulate", "prefetch")),
    ("Results", ("plots", "plotter", "tables")),
)

# Campaign name → script under scripts/. The scripts stay in bash: they own
# retry logic, per-pass logging and the experiment-range parsing, none of which
# gains anything from being rewritten in Python.
_CAMPAIGNS: dict[str, str] = {
    "baseline": "run_baseline.sh",
    "parallel": "run_parallel.sh",
    "ray": "run_ray.sh",
    "hpo-ray": "run_hpo_ray.sh",
    "unified-model": "run_unified_model.sh",
    "ablation": "run_ablation.sh",
}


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
    """Reject flags on the sub-commands that take none, including ``--help``."""
    if argv:
        raise SystemExit(f"fugue {command}: takes no arguments, got {' '.join(argv)}")


def _list(argv: Sequence[str]) -> None:
    _no_arguments("list", argv)
    from core.cli import ExperimentRunner

    ExperimentRunner.list_experiments()


def _validate(argv: Sequence[str]) -> int:
    _no_arguments("validate", argv)
    from core.cli import ExperimentRunner

    return ExperimentRunner.validate_experiments()


def _campaign(argv: Sequence[str]) -> int:
    names = ", ".join(_CAMPAIGNS)
    if not argv or argv[0] in ("-h", "--help"):
        print(f"usage: fugue campaign <{names.replace(', ', '|')}> [args]")
        print("\nArguments after the campaign name go to the script itself:")
        print("  fugue campaign baseline 8:10 --compile   # only E08–E10, compiled")
        return 0 if argv else 2

    name, rest = argv[0], list(argv[1:])
    if name not in _CAMPAIGNS:
        raise SystemExit(
            f"fugue campaign: unknown campaign {name!r}. Pick one of: {names}"
        )

    script = paths.REPO_ROOT / "scripts" / _CAMPAIGNS[name]
    if not script.exists():
        # Campaign scripts are not packaged (see `exclude` in pyproject.toml),
        # so they only exist next to an editable install or a git checkout.
        raise SystemExit(
            f"fugue campaign: {script} not found. Campaigns need the repository "
            "checkout (`pip install -e .`), not just the installed package."
        )
    return subprocess.call(["bash", str(script), *rest])


def main(argv: Sequence[str] | None = None) -> int:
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
            suggestion = " fugue takes a command first, e.g. `fugue run --exp E01`."
        print(f"fugue: unknown command {name!r}.{suggestion}", file=sys.stderr)
        print(f"\n{_usage()}", file=sys.stderr)
        return 2

    target, _ = _COMMANDS[name]
    module_name, _, attribute = target.partition(":")
    module = importlib.import_module(module_name)
    result = getattr(module, attribute)(rest)
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
