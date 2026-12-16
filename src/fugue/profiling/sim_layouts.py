"""What a set of profiles would do to the layout, before you commit it.

Re-profiling changes how many jobs the estimator grants, and the way to find
that out should not be launching a campaign and reading the ``max_parallel``
column afterwards. This runs the estimator over two sets of profiles — the ones
in ``ram_profiles.json`` and a candidate file — and prints the difference per
(experiment, strategy, compile).

WHAT THIS IS NOT ANY MORE: a second estimator. It used to carry its own copies
of ``estimate_max_parallel`` and ``optimize_cluster_layout``, the hardware as
three literals (26500 MB, 15000 MB, 8 cores), both profile sets pasted in from
one profiling session, and the experiment list written out by hand. A predictor
that reimplements what it predicts is right only until the two drift, and the
drift is silent: the simulation keeps answering, just not about this code.

Everything now comes from where it lives — the estimator from
``helpers.layout``, the profiles from the registry, the experiments and their
jobs from ``Registries.RUNS`` and the workloads, and each layout from the
strategy's own ``plan()``, the call a run makes. Which strategies appear is the
catalog's answer (every one declared ``parallel``): this file names none. The
hardware is measured, and overridable when the question is about a machine you
are not sitting in front of.

Each candidate file carries its own ``_host`` section (RAM per DataLoader
worker, per Ray actor, Ray's head), read like the executors read it. A profile
that is incomplete for an executor gets what that executor would do with it —
every job at once, unchecked — and is marked in the table.

Usage:
    fugue simulate                                     # this GPU, current profiles
    fugue simulate --against /tmp/new.json             # what a re-profile would change
    fugue simulate --cpus 8 --ram 26500 --vram 15000   # a hypothetical box
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fugue.core.options import add_safety_arguments
from fugue.core.workloads import workload_class
from fugue.helpers.layout import Budget, HardwareBudget, Layout
from fugue.strategies import STRATEGIES, build_dispatcher

# The strategies' own modules and `JobSpec` are imported where they are used,
# not here: they pull torch, and `fugue simulate --help` is a page of flags.
if TYPE_CHECKING:
    from fugue.training.trainer import JobSpec

#: Same value as ``helpers.registries.HOST_KEY``, which imports torch.
HOST_KEY = "_host"


def experiment_plan(
    registry: dict[str, Any] | None = None,
) -> list[tuple[str, str, int]]:
    """``(exp_id, profile_key, K)`` for every experiment with a single profile.

    Multi-model experiments train several pairs at once and have no one profile
    to simulate against, so they are left out rather than guessed at.
    """
    from fugue.helpers.registries import Registries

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
        key = Registries.pair_key(model, dataset)
        plan.append((exp_id, key, jobs))
    return plan


def _experiment_jobs(exp_id: str) -> list[JobSpec]:
    """The experiment's own jobs, or none where they cannot be built."""
    from fugue.core.workloads import build_workload
    from fugue.helpers.registries import Registries

    try:
        cfg = Registries.RUNS[exp_id]
        return build_workload(cfg.get("type")).generate_jobs(exp_id)
    except Exception:
        return []


def pair_jobs(key: str, K: int) -> list[JobSpec]:
    """K identical jobs of one ``model__dataset`` pair on a fixed split: what
    an ad hoc pair, or an experiment whose jobs cannot be built, plans as."""
    from fugue.helpers.splitting import SplitSpec
    from fugue.training.trainer import JobSpec

    model, _, dataset = key.partition("__")
    return [
        JobSpec(
            job_id=f"sim_{i}",
            exp_id="sim",
            dataset=dataset,
            model=model,
            batch_size=1,
            epochs=1,
            lr=0.0,
            split=SplitSpec(),
        )
        for i in range(K)
    ]


def plan_for(executor: str, jobs: list[JobSpec], budget: Budget) -> Layout:
    """The layout the strategy would run ``jobs`` with on ``budget``.

    Asked of the strategy rather than decided here: which fields it needs,
    how it reads them and how it charges its processes are its business. The
    layout is ``estimated=False`` when the profile is incomplete for it, and
    is then the strategy's fallback, every job at once.
    """
    return build_dispatcher(executor).plan(jobs, budget, verbose=False)


def layout_for(
    profile: Mapping[str, Any],
    executor: str,
    K: int,
    *,
    compiled: bool,
    hardware: HardwareBudget,
    host: Mapping[str, Any],
    gpu_index: int = 0,
    key: str = "sim__pair",
) -> Layout:
    """:func:`plan_for` K jobs of one pair whose profile is ``profile``."""
    jobs = [replace(j, compile=compiled) for j in pair_jobs(key, K)]
    budget = Budget(hardware, profiles={key: profile}, host=host, gpu_index=gpu_index)
    return plan_for(executor, jobs, budget)


def compare(
    current: Mapping[str, Any],
    candidate: Mapping[str, Any] | None = None,
    *,
    hardware: HardwareBudget,
    executors: Sequence[str] | None = None,
    gpu_index: int = 0,
    registry: dict[str, Any] | None = None,
    plan: list[tuple[str, str, int]] | None = None,
) -> list[dict[str, Any]]:
    """One row per (experiment, strategy, compile), with both layouts.

    ``current`` and ``candidate`` are GPU buckets as stored: pairs by
    ``model__dataset``, plus their own ``_host`` section.

    ``plan`` overrides what to plan for, which is how a pair that belongs to no
    experiment gets simulated: you can run it ad hoc and profile it ad hoc, so
    refusing to plan for it was the odd one out.
    """
    # Every strategy that runs more than one job at a time, from the catalog:
    # naming two of them here left the unified model out of its own simulator.
    executors = (
        executors
        if executors is not None
        else [s.slug for s in STRATEGIES.where(parallel=True)]
    )
    now_host = current.get(HOST_KEY, {})
    later_host = (candidate or {}).get(HOST_KEY, {})
    rows: list[dict[str, Any]] = []
    for exp_id, key, K in plan if plan is not None else experiment_plan(registry):
        now = current.get(key)
        if now is None:
            continue
        later = (candidate or {}).get(key)
        # The experiment's own jobs, so each strategy reads its buckets and
        # loaders off them as it does when it runs; K copies of the pair when
        # they cannot be built.
        jobs = (_experiment_jobs(exp_id) if plan is None else []) or pair_jobs(key, K)
        for executor in executors:
            for compiled in (False, True):
                run = [replace(j, compile=compiled) for j in jobs]
                now_layout = plan_for(
                    executor,
                    run,
                    Budget(
                        hardware, profiles=current, host=now_host, gpu_index=gpu_index
                    ),
                )
                later_layout = (
                    plan_for(
                        executor,
                        run,
                        Budget(
                            hardware,
                            profiles=candidate,
                            host=later_host,
                            gpu_index=gpu_index,
                        ),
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


def _jobs_cell(layout: Layout) -> str:
    """The job count, starred when the profile could not estimate it."""
    return f"{layout.units}{'' if layout.estimated else '*'}"


def _print_table(rows: list[dict[str, Any]], comparing: bool) -> None:
    # The executor column is as wide as the widest slug: a fixed 5 truncated
    # every longer one.
    w = max((len(r["executor"]) for r in rows), default=5)
    header = ("{:<5} {:<" + str(w) + "} {:<6} {:>3}  {:>5} {:>5}").format(
        "Exp", "Exec", "Comp", "K", "Jobs", "Work"
    )
    if comparing:
        header += "  {:>5} {:>5}  {:>4}".format("Jobs'", "Work'", "dJ")
    print(header)
    print("-" * len(header))

    changed = 0
    for row in rows:
        now = row["now"]
        line = ("{:<5} {:<" + str(w) + "} {:<6} {:>3}  {:>5} {:>5}").format(
            row["exp_id"],
            row["executor"],
            "yes" if row["compile"] else "no",
            row["K"],
            _jobs_cell(now),
            now.workers,
        )
        if comparing:
            later = row["later"]
            if later is None:
                # Not in the candidate file: a gap in the re-profile, not a
                # layout that stayed the same. Saying "0" would hide it.
                line += "  {:>5} {:>5}  {:>4}".format("---", "---", "-")
            else:
                delta = later.units - now.units
                # A layout is the pair: moving workers with the job count fixed
                # is still a different run, and counting only dJ hides it.
                changed += (later.units, later.workers) != (now.units, now.workers)
                line += f"  {_jobs_cell(later):>5} {later.workers:>5}  {delta:>+4d}"
        print(line)

    unestimated = any(
        not layout.estimated
        for row in rows
        for layout in (row["now"], row["later"])
        if layout is not None
    )
    if unestimated:
        print(
            "\n* incomplete profile for that executor: it would launch every "
            "job at once, without a memory check."
        )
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
        "--card",
        default=None,
        metavar="SLUG",
        help="Whose profiles to read, e.g. nvidia-t4 (default: the card in --gpu)",
    )
    parser.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="Plan for this many cores instead of this machine's",
    )
    parser.add_argument("--ram", type=float, default=None, metavar="MB")
    parser.add_argument("--vram", type=float, default=None, metavar="MB")
    add_safety_arguments(parser)
    adhoc = parser.add_argument_group("a pair that is in no experiment")
    adhoc.add_argument("--model", type=str, default=None, help="Model name.")
    adhoc.add_argument("--dataset", type=str, default=None, help="Dataset name.")
    adhoc.add_argument(
        "--k",
        type=int,
        default=4,
        help="How many jobs to plan for (default: 4).",
    )
    args = parser.parse_args(argv)

    from fugue.helpers.registries import Registries

    measured = HardwareBudget.measured(args.gpu)
    hardware = HardwareBudget(
        cpus=args.cpus or measured.cpus,
        ram_mb=args.ram if args.ram is not None else measured.ram_mb,
        vram_mb=args.vram if args.vram is not None else measured.vram_mb,
        ram_safety=args.ram_safety,
        vram_safety=args.vram_safety,
    )

    # The stored bucket, `_host` section included: the simulation reads it the
    # way the executors do.
    Registries.use_gpu(args.gpu)
    card = args.card or Registries.GPU_KEY
    current = Registries.ALL_PROFILES.get(card, {})
    profiled = [k for k in current if k != HOST_KEY]
    if not profiled:
        known = ", ".join(Registries.ALL_PROFILES) or "none"
        raise SystemExit(
            f"fugue simulate: no profiles for GPU {card!r} (profiled: {known}). "
            f"Pick one with --card, or measure this one with `fugue profile`."
        )

    candidate = None
    if args.against:
        raw = json.loads(Path(args.against).read_text())
        # A profile file is keyed by GPU slug, a single bucket by
        # model__dataset. Accept both, so what `fugue profile --output` writes
        # needs no editing to be compared.
        candidate = raw.get(card, raw)
        if not isinstance(next(iter(candidate.values()), {}), dict):
            raise SystemExit(f"fugue simulate: {args.against} is not a profile file")

    print(f"Planning for : {hardware.describe()}")
    print(f"Profiles     : {card} ({len(profiled)} measured)")
    if candidate is not None:
        n_candidate = len([k for k in candidate if k != HOST_KEY])
        print(f"Against      : {args.against} ({n_candidate} measured)")
    print()

    if bool(args.model) != bool(args.dataset):
        raise SystemExit("fugue simulate: --model and --dataset go together")

    plan = None
    if args.model:
        key = Registries.pair_key(args.model, args.dataset)
        if key not in profiled:
            raise SystemExit(
                f"fugue simulate: no profile for {key!r}. Measure it with "
                f"`fugue profile --model {args.model} --dataset {args.dataset}`."
            )
        plan = [("adhoc", key, args.k)]

    rows = compare(
        current,
        candidate,
        hardware=hardware,
        gpu_index=args.gpu,
        plan=plan,
    )
    if not rows:
        raise SystemExit(
            "fugue simulate: no experiment has a profile to simulate against. "
            "To plan for a pair that is in no experiment, name it: "
            "`fugue simulate --model M --dataset D`."
        )
    _print_table(rows, comparing=candidate is not None)
