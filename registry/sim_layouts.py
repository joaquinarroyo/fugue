"""What a set of profiles would do to the layout, before you commit it.

Re-profiling changes how many jobs the estimator grants, and the way to find
that out should not be launching a campaign and reading the ``max_parallel``
column afterwards. This runs the estimator over two sets of profiles — the ones
in ``ram_profiles.json`` and a candidate file — and prints the difference per
(experiment, executor, compile).

WHAT THIS IS NOT ANY MORE: a second estimator. It used to carry its own copies
of ``estimate_max_parallel`` and ``optimize_cluster_layout``, the hardware as
three literals (26500 MB, 15000 MB, 8 cores), both profile sets pasted in from
one profiling session, and the experiment list written out by hand. A predictor
that reimplements what it predicts is right only until the two drift, and the
drift is silent: the simulation keeps answering, just not about this code.

Everything now comes from where it lives — the estimator from
``helpers.hardware``, the profiles from the registry, the experiments and their
K from ``Registries.RUNS`` and the workloads, the RAM field per executor from
the executors themselves. The hardware is measured, and overridable when the
question is about a machine you are not sitting in front of.

Usage:
    fugue simulate                                     # this GPU, current profiles
    fugue simulate --against /tmp/new.json             # what a re-profile would change
    fugue simulate --cpus 8 --ram 26500 --vram 15000   # a hypothetical box
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from core.executors import ExecutionStrategy, RayExecutor
from core.workloads import workload_class
from helpers.hardware import HardwareBudget, optimize_cluster_layout
from helpers.registries import Registries

#: Ray's fixed head cost (``ray.init()`` plus dashboard). The executor measures
#: it at runtime; here it is an assumption, so it is a flag.
DEFAULT_RAY_HEAD_MB = 400.0

#: What one CUDA context costs when the GPU cannot be asked. Planning for a
#: machine you are not sitting in front of is the point of the overrides, and
#: on a host without NVML the measurement raises — so this is the stated
#: assumption it falls back to, announced when used.
FALLBACK_CUDA_CONTEXT_MB = 250.0


def cuda_context_mb(gpu_index: int) -> float:
    """Measured VRAM cost of one CUDA context, or a stated assumption."""
    from helpers.hardware import get_cuda_context_mb

    try:
        return get_cuda_context_mb(gpu_index)
    except Exception as exc:  # no NVML, no GPU, no driver
        print(
            f"note: cannot measure the CUDA context on GPU {gpu_index} ({exc}).\n"
            f"      Assuming {FALLBACK_CUDA_CONTEXT_MB:.0f} MB; "
            f"pass --cuda-context-mb to state your own."
        )
        return FALLBACK_CUDA_CONTEXT_MB


def experiment_plan(
    registry: dict[str, Any] | None = None,
) -> list[tuple[str, str, int]]:
    """``(exp_id, profile_key, K)`` for every experiment with a single profile.

    Multi-model experiments train several pairs at once and have no one profile
    to simulate against, so they are left out rather than guessed at.
    """
    runs = registry if registry is not None else Registries.RUNS
    plan: list[tuple[str, str, int]] = []
    for exp_id, cfg in runs.items():
        try:
            workload = workload_class(cfg.get("type"))
            pairs = workload.model_dataset_pairs(cfg)
            jobs = workload.job_count(cfg)
        except (ValueError, NotImplementedError):
            # An unknown type, or a workload that never taught anyone to count
            # its jobs: it drops out of the simulation instead of ending it.
            continue
        if len(pairs) != 1:
            continue
        model, dataset = pairs[0]
        if not model or not dataset:
            continue
        key = f"{model.lower()}__{dataset.lower()}"
        plan.append((exp_id, key, jobs))
    return plan


def layout_for(
    profile: dict[str, float],
    executor: str,
    K: int,
    *,
    compiled: bool,
    hardware: HardwareBudget,
    gpu_index: int = 0,
    ray_head_mb: float = DEFAULT_RAY_HEAD_MB,
) -> dict[str, int]:
    """The layout the estimator would grant for one profile under one executor.

    The RAM field is picked by the executor's own helpers, so a profile written
    for compiled Ray is read the way Ray reads it rather than the way this file
    guesses.
    """
    vram_mb = profile["vram_mb"]
    if executor == "ray":
        return RayExecutor.plan_layout(
            vram_mb=vram_mb,
            ram_mb=ExecutionStrategy._ray_ram(profile, compiled),
            ram_marginal_mb=ExecutionStrategy._ray_ram_marginal(profile, compiled),
            K=K,
            gpu_index=gpu_index,
            head_overhead_mb=ray_head_mb,
            hardware=hardware,
            verbose=False,
        )
    return optimize_cluster_layout(
        vram_mb=vram_mb,
        ram_mb=ExecutionStrategy._mps_ram(profile, compiled),
        ram_marginal_mb=ExecutionStrategy._mps_ram_marginal(profile, compiled),
        gpu_index=gpu_index,
        max_jobs=K,
        hardware=hardware,
        verbose=False,
    )


def compare(
    current: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]] | None = None,
    *,
    hardware: HardwareBudget,
    executors: Sequence[str] = ("mp", "ray"),
    gpu_index: int = 0,
    ray_head_mb: float = DEFAULT_RAY_HEAD_MB,
    registry: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """One row per (experiment, executor, compile), with both layouts."""
    rows: list[dict[str, Any]] = []
    for exp_id, key, K in experiment_plan(registry):
        now = current.get(key)
        if now is None:
            continue
        later = (candidate or {}).get(key)
        for executor in executors:
            for compiled in (False, True):
                now_layout = layout_for(
                    now,
                    executor,
                    K,
                    compiled=compiled,
                    hardware=hardware,
                    gpu_index=gpu_index,
                    ray_head_mb=ray_head_mb,
                )
                later_layout = (
                    layout_for(
                        later,
                        executor,
                        K,
                        compiled=compiled,
                        hardware=hardware,
                        gpu_index=gpu_index,
                        ray_head_mb=ray_head_mb,
                    )
                    if later is not None
                    else None
                )
                rows.append(
                    {
                        "exp_id": exp_id,
                        "profile": key,
                        "executor": executor,
                        "compile": compiled,
                        "K": K,
                        "now": now_layout,
                        "later": later_layout,
                    }
                )
    return rows


def _print_table(rows: list[dict[str, Any]], comparing: bool) -> None:
    header = "{:<5} {:<5} {:<6} {:>3}  {:>5} {:>5}".format(
        "Exp", "Exec", "Comp", "K", "Jobs", "Work"
    )
    if comparing:
        header += "  {:>5} {:>5}  {:>4}".format("Jobs'", "Work'", "dJ")
    print(header)
    print("-" * len(header))

    changed = 0
    for row in rows:
        now = row["now"]
        line = "{:<5} {:<5} {:<6} {:>3}  {:>5} {:>5}".format(
            row["exp_id"],
            row["executor"],
            "yes" if row["compile"] else "no",
            row["K"],
            now["jobs"],
            now["workers"],
        )
        if comparing:
            later = row["later"]
            if later is None:
                # Not in the candidate file: a gap in the re-profile, not a
                # layout that stayed the same. Saying "0" would hide it.
                line += "  {:>5} {:>5}  {:>4}".format("---", "---", "-")
            else:
                delta = later["jobs"] - now["jobs"]
                # A layout is the pair: moving workers with the job count fixed
                # is still a different run, and counting only dJ hides it.
                changed += later != now
                line += "  {:>5} {:>5}  {:>+4d}".format(
                    later["jobs"], later["workers"], delta
                )
        print(line)

    if comparing:
        print(f"\n{changed} of {len(rows)} layouts would change.")


def main(argv: Sequence[str] | None = None) -> None:
    """Print the layout today's profiles give, and what a candidate set would."""
    parser = argparse.ArgumentParser(
        prog="fugue simulate",
        description="What a set of RAM/VRAM profiles would do to the layout.",
    )
    parser.add_argument(
        "--against",
        metavar="PROFILES.json",
        help="Candidate profiles to compare against — e.g. `fugue profile --output` wrote them",
    )
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="Plan for this many cores instead of this machine's",
    )
    parser.add_argument("--ram", type=float, default=None, metavar="MB")
    parser.add_argument("--vram", type=float, default=None, metavar="MB")
    parser.add_argument(
        "--cuda-context-mb",
        type=float,
        default=None,
        metavar="MB",
        help="VRAM per CUDA context, which Ray actors each pay. Default: measured on this GPU",
    )
    parser.add_argument(
        "--ray-head-mb",
        type=float,
        default=DEFAULT_RAY_HEAD_MB,
        metavar="MB",
        help=f"Ray's fixed head overhead (default: {DEFAULT_RAY_HEAD_MB:.0f})",
    )
    args = parser.parse_args(argv)

    measured = HardwareBudget.measured(args.gpu)
    hardware = HardwareBudget(
        cpus=args.cpus or measured.cpus,
        ram_mb=args.ram if args.ram is not None else measured.ram_mb,
        vram_mb=args.vram if args.vram is not None else measured.vram_mb,
        cuda_context_mb=(
            args.cuda_context_mb
            if args.cuda_context_mb is not None
            else cuda_context_mb(args.gpu)
        ),
    )

    current = Registries.PROFILES
    if not current:
        raise SystemExit(
            f"fugue simulate: no profiles for GPU {Registries.GPU_KEY!r}. "
            f"Measure them with `fugue profile`."
        )

    candidate = None
    if args.against:
        raw = json.loads(Path(args.against).read_text())
        # A profile file is keyed by GPU slug, a single bucket by
        # model__dataset. Accept both, so what `fugue profile --output` writes
        # needs no editing to be compared.
        candidate = raw.get(Registries.GPU_KEY, raw)
        if not isinstance(next(iter(candidate.values()), {}), dict):
            raise SystemExit(f"fugue simulate: {args.against} is not a profile file")

    print(f"Planning for : {hardware.describe()}")
    print(f"Profiles     : {Registries.GPU_KEY} ({len(current)} measured)")
    if candidate is not None:
        print(f"Against      : {args.against} ({len(candidate)} measured)")
    print()

    rows = compare(
        current,
        candidate,
        hardware=hardware,
        gpu_index=args.gpu,
        ray_head_mb=args.ray_head_mb,
    )
    if not rows:
        raise SystemExit(
            "fugue simulate: no experiment has a profile to simulate against."
        )
    _print_table(rows, comparing=candidate is not None)
