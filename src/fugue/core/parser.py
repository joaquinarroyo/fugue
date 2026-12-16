"""``fugue run``'s command line: the half of it that costs nothing to read.

Split from ``core/cli.py``, which is the other half — the runner, and with it
torch, ray and the whole registry of models and datasets. A parser is a
description of what may be asked for, built out of registries that are already
torch-free by design (executors, workloads, tasks), and printing it should not
import a training framework. It did: `fugue run --help` took 1.5 s and half a
gigabyte to list its flags, and every test that asks the parser what it accepts
paid the same.

So the entry point lives here, and reaches for the runner only once there is
something to run:

    fugue run --help    ->  parse, print, exit          (no torch)
    fugue run --exp E01 ->  parse, then import cli      (torch, as it must)

``core/commands.py`` dispatches ``run`` to this module for that reason.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from fugue.core.workloads import workload_slugs
from fugue.helpers.compiling import COMPILE_MODES, DEFAULT_COMPILE_MODE
from fugue.helpers.safety import DEFAULT_SAFETY, safety_fraction
from fugue.helpers.tasks import task_slugs
from fugue.strategies import (
    baseline_slug,
    feature_strategies,
    scheduler_choices,
    strategy_slugs,
    sweep_names,
)

#: Also what resume takes a row without the columns to have run with.
DEFAULT_SEED = 42
DEFAULT_SPLIT_SEED = 0


def _positive_int(raw: str) -> int:
    """A count that has to be at least one — 0 and -1 are silent disasters."""
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {raw!r}")
    return value


def _non_negative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected 0 or more, got {raw!r}")
    return value


def add_safety_arguments(p: argparse.ArgumentParser) -> None:
    """``--vram-safety`` / ``--ram-safety``: how much of the free memory to plan for.

    Shared with ``fugue simulate``, which runs the same estimator.
    """
    p.add_argument(
        "--vram-safety",
        type=safety_fraction,
        default=DEFAULT_SAFETY,
        metavar="F",
        help="Fraction of the free VRAM the concurrency estimate may fill, "
        f"in (0, 1] (default: {DEFAULT_SAFETY})",
    )
    p.add_argument(
        "--ram-safety",
        type=safety_fraction,
        default=DEFAULT_SAFETY,
        metavar="F",
        help="Fraction of the available RAM the concurrency estimate may fill, "
        f"in (0, 1] (default: {DEFAULT_SAFETY})",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser.

    Extracted so tests can introspect the parser contract without spawning a
    subprocess or running an actual experiment.
    """
    p = argparse.ArgumentParser(prog="fugue run", description="Run one experiment")
    p.add_argument(
        "--exp",
        nargs="+",
        metavar="SELECTION",
        help="Experiments: ids (E01 E03), a comma list (1,4,5), an inclusive range (E08:E10, E08:), or all",
    )
    p.add_argument(
        "--exec",
        dest="executor",
        nargs="+",
        default=[baseline_slug()],
        choices=strategy_slugs(),
        help=f"Execution strategies to run (default: {baseline_slug()})",
    )
    # Describing a run instead of naming one. Everything downstream reads the
    # experiment out of the registry, so these flags build a definition and put
    # it there for this process — no edit to experiments.json, no file to keep.
    adhoc = p.add_argument_group(
        "ad-hoc experiment",
        "Describe a run instead of picking one with --exp",
    )
    adhoc.add_argument("--model", nargs="+", metavar="NAME", help="Model(s) to train")
    adhoc.add_argument("--dataset", nargs="+", metavar="NAME", help="Dataset(s)")
    adhoc.add_argument(
        "--type",
        dest="workload",
        choices=workload_slugs(),
        default="ensemble",
        help="Workload type for the ad-hoc experiment (default: ensemble)",
    )
    adhoc.add_argument(
        "--k",
        type=_positive_int,
        default=3,
        metavar="N",
        help="Committee members / CV folds (HPO takes its count from the search space)",
    )
    adhoc.add_argument(
        "--task",
        choices=task_slugs(),
        default="classification",
        help="What the model learns: decides the loss and what 'accuracy' means",
    )
    adhoc.add_argument("--epochs", type=_positive_int, default=5, metavar="N")
    adhoc.add_argument("--batch-size", type=_positive_int, default=128, metavar="N")
    adhoc.add_argument("--lr", type=float, default=0.01, metavar="F")
    adhoc.add_argument("--optimizer", default="adamw", metavar="NAME")
    adhoc.add_argument(
        "--search-space",
        nargs="+",
        default=None,
        metavar="KEY=V1,V2",
        help="HPO grid, e.g. --search-space lr=0.1,0.01 batch_size=64,128",
    )
    adhoc.add_argument(
        "--name",
        default="adhoc",
        metavar="ID",
        help="Experiment id recorded for the ad-hoc run (default: adhoc)",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility",
    )
    p.add_argument("--gpu", type=int, default=0, help="GPU ID to use (default: 0)")
    p.add_argument(
        "--deterministic",
        action="store_true",
        help=(
            "Reproducible kernels instead of cudnn benchmark mode. Costs "
            "throughput, so it is off for wall-clock measurements; turn it on "
            "when what is being compared across strategies is the model's "
            "output rather than its speed. Either way the mode is recorded in "
            "the results"
        ),
    )
    p.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Seed for data splitting",
    )
    # Manual layout. Without a RAM/VRAM profile the estimator has nothing to
    # divide by and runs everything at once; these two are how you walk the
    # group size down until it fits, instead of profiling first.
    p.add_argument(
        "--max-parallel",
        type=_positive_int,
        default=None,
        metavar="N",
        help="Cap concurrent jobs (sub-models for unified_model). Default: estimated from the profile, or all at once when there is none",
    )
    p.add_argument(
        "--num-workers",
        type=_non_negative_int,
        default=None,
        metavar="N",
        help="DataLoader workers per job. Default: estimated",
    )
    add_safety_arguments(p)
    p.add_argument(
        "--no-save-results", action="store_true", help="Whether to save results to disk"
    )
    p.add_argument(
        "--compile",
        nargs="?",
        const="on",
        default="off",
        choices=["off", "on", "both"],
        help="torch.compile: off (default), on, or both — 'both' runs each cell twice",
    )
    p.add_argument(
        "--compile-mode",
        default=DEFAULT_COMPILE_MODE,
        choices=COMPILE_MODES,
        help=f"torch.compile mode, the same for every executor (default: {DEFAULT_COMPILE_MODE})",
    )
    p.add_argument(
        "--keep-last-batch",
        action="store_true",
        help="Keep the short last training batch, for every executor "
        "(default: dropped, so every step has the same shape)",
    )
    p.add_argument(
        "--scheduler",
        nargs="+",
        default=None,
        choices=list(scheduler_choices()),
        help="Trial schedulers, for executors that take one (default: fifo)",
    )
    # Matrix controls. Everything above selects cells; these say how to run them.
    p.add_argument(
        "--passes",
        type=_positive_int,
        default=1,
        metavar="N",
        help="Repeat the whole matrix N times (default: 1)",
    )
    p.add_argument(
        "--retries",
        type=_positive_int,
        default=1,
        metavar="N",
        help="Attempts per cell before giving up on it (default: 1)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells already recorded in master_groups.csv (per pass)",
    )
    p.add_argument(
        "--since",
        type=str,
        default="",
        metavar="TIMESTAMP",
        help="With --resume, only rows at or after this timestamp count as done (e.g. 20260812_120000)",
    )
    sweeps = sweep_names()
    p.add_argument(
        "--sweep",
        choices=sweeps,
        default="",
        help=(
            "Walk an executor's named ladder of feature settings, one run per "
            f"rung, instead of a single run. Declared by the executors: {', '.join(sweeps)}"
            if sweeps
            else argparse.SUPPRESS
        ),
    )

    # An executor's own flags, declared by the executor. Anything about the
    # unified model's extensions used to be written out here, in a parser that
    # every executor shares.
    for spec in feature_strategies():
        fs = spec.features()
        if fs is None:
            continue
        group = p.add_argument_group(f"{spec.label} ({spec.slug}) options")
        fs.add_arguments(group)
    return p


def run(argv: Sequence[str] | None = None) -> int:
    """``fugue run``: parse here, execute in ``core/cli.py``.

    The split is the point. Everything above this line reads registries that
    cost nothing, so ``--help`` and a rejected flag answer in milliseconds; the
    import below is what a real run pays for, and it happens after the command
    line has been accepted.
    """
    args = build_parser().parse_args(argv)

    from fugue.core.cli import execute

    return execute(args)
