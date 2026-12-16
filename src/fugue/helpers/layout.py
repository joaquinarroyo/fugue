"""How many units run at once, and with how many DataLoader workers.

The concurrency estimator every strategy plans with, and the values it plans
over. Torch-free on purpose: ``fugue simulate`` asks it about hardware you are
not sitting in front of, and ``--help`` must not pay for torch to print flags.

Three values, each owned by one side of the question:

* :class:`HardwareBudget` — the machine: cores, host RAM, free VRAM, which
  fractions of them a layout may fill, and the CPU model below.
* :class:`ProfileBudget` — what one unit of a group costs a strategy, read from
  its measured profile.
* :class:`Layout` — the answer: units at once and workers per loader.

:class:`Budget` bundles the machine with the profiles to read, which is what a
strategy's ``plan()`` takes: the live run passes what this machine reports and
the registry holds, ``fugue simulate --against`` passes a candidate file.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fugue.helpers.safety import DEFAULT_SAFETY

if TYPE_CHECKING:
    from fugue.training.trainer import JobSpec

# ── The CPU model ─────────────────────────────────────────────────────────────
# GPU-bound training: the main thread is mostly blocked on CUDA. DataLoader
# workers on cached datasets are I/O-bound. 2x oversubscription is safe since
# workers spend most of their time idle. No hard ceiling of cpus-1: that was
# too conservative on machines with few cores (a 4-core box capped at 3), and
# RAM and VRAM are the real bottlenecks. Calibrated on the campaign's VMs;
# :class:`HardwareBudget` carries them so a different machine can say otherwise.

#: Cores one unit's main process uses.
MAIN_PROCESS_CORES = 0.5
#: Cores one DataLoader worker uses.
WORKER_CORES = 0.25
#: How far the cores may be oversubscribed.
OVERSUBSCRIPTION = 2


def get_available_ram_mb() -> float | None:
    """Available host RAM from /proc/meminfo, in MB; None where it cannot be read
    (anything but Linux)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0  # kB → MB
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class HardwareBudget:
    """What a layout gets to spend: cores, host RAM, free VRAM.

    Measured from the running machine by default. It exists as a value so the
    same estimator can answer for hardware you are not sitting in front of —
    which is the whole of what ``fugue simulate`` needs from it. It holds the
    machine only: what a job or a process costs comes from the profile.

    ``ram_safety`` and ``vram_safety`` are the fractions of the free RAM and
    VRAM a layout may fill (``--ram-safety`` / ``--vram-safety``). The CPU
    weights default to the module constants.
    """

    cpus: int
    ram_mb: float | None
    vram_mb: float | None
    ram_safety: float = DEFAULT_SAFETY
    vram_safety: float = DEFAULT_SAFETY
    main_process_cores: float = MAIN_PROCESS_CORES
    worker_cores: float = WORKER_CORES
    oversubscription: float = OVERSUBSCRIPTION

    @classmethod
    def measured(
        cls,
        gpu_index: int = 0,
        *,
        ram_safety: float = DEFAULT_SAFETY,
        vram_safety: float = DEFAULT_SAFETY,
    ) -> HardwareBudget:
        """What this machine reports now. Free VRAM comes from NVML, read
        through ``helpers.hardware`` (imported here, not at the top: it pulls
        torch)."""
        from fugue.helpers import hardware

        return cls(
            cpus=os.cpu_count() or 1,
            ram_mb=get_available_ram_mb(),
            vram_mb=hardware.get_free_vram_mb(gpu_index),
            ram_safety=ram_safety,
            vram_safety=vram_safety,
        )

    def describe(self) -> str:
        ram = f"{self.ram_mb:.0f} MB" if self.ram_mb is not None else "unknown"
        vram = f"{self.vram_mb:.0f} MB" if self.vram_mb is not None else "unknown"
        return f"{self.cpus} cores, {ram} RAM, {vram} free VRAM"


@dataclass(frozen=True)
class ProfileBudget:
    """What one unit of a group costs a strategy, all read from the profile.

    Built only from a complete profile (see
    :meth:`Dispatcher.missing_profile_fields`): nothing here is a
    default or a run-time measurement.

    Attributes:
        vram_mb: Tensor VRAM of the heaviest job (``vram_mb``).
        process_vram_mb: VRAM each of the strategy's processes holds outside
            PyTorch's allocator, from the field the strategy declares.
        ram_mb: Host RAM of the first unit (cold page cache).
        ram_marginal_mb: Host RAM of each further unit, or None (uniform model).
        worker_ram_mb: Host RAM per DataLoader worker (``_host``).
        fixed_ram_mb: Host RAM the group needs once, beyond its units (Ray's
            head node), as the strategy declares it from ``_host``.
        fixed_vram_mb: VRAM the group needs once, beyond its units (MPS's
            server), as the strategy declares it from ``_host``.
        host: The whole ``_host`` section.
    """

    vram_mb: float
    process_vram_mb: float
    ram_mb: float
    ram_marginal_mb: float | None
    worker_ram_mb: float
    fixed_ram_mb: float = 0.0
    fixed_vram_mb: float = 0.0
    host: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Layout:
    """What a strategy runs for a group: ``units`` at once, ``workers`` per loader.

    ``estimated`` is False when the profile was incomplete for the strategy
    and the layout is its fallback (every unit at once, unchecked);
    ``missing`` then names what the profile lacks, as ``key.field``.
    """

    units: int
    workers: int
    estimated: bool = True
    missing: tuple[str, ...] = ()


@dataclass(frozen=True)
class Budget:
    """What a strategy plans against: the machine, and the profiles to read.

    ``profiles`` maps ``model__dataset`` to its profile; ``host`` is the
    bucket's ``_host`` section. Left as None they are the registry's, for the
    card the run is on — which is what a live run wants. ``fugue simulate``
    passes the stored bucket or a candidate file instead.
    """

    hardware: HardwareBudget
    profiles: Mapping[str, Mapping[str, Any]] | None = None
    host: Mapping[str, Any] | None = None
    #: The device a run plans for. Read again only where the hardware could
    #: not say how much VRAM is free.
    gpu_index: int = 0

    @classmethod
    def measured(
        cls,
        gpu_index: int = 0,
        *,
        ram_safety: float = DEFAULT_SAFETY,
        vram_safety: float = DEFAULT_SAFETY,
    ) -> Budget:
        """This machine, and the registry's profiles."""
        return cls(
            HardwareBudget.measured(
                gpu_index, ram_safety=ram_safety, vram_safety=vram_safety
            ),
            gpu_index=gpu_index,
        )

    def profiles_for(self, jobs: list[JobSpec]) -> dict[str, Mapping[str, Any] | None]:
        """``model__dataset`` → profile (or None) for each distinct pair in ``jobs``."""
        from fugue.helpers.registries import Registries

        stored = Registries.PROFILES if self.profiles is None else self.profiles
        return {
            Registries.pair_key(j.model, j.dataset): stored.get(
                Registries.pair_key(j.model, j.dataset)
            )
            for j in jobs
        }

    def host_section(self) -> Mapping[str, Any]:
        """The ``_host`` section the profiles come with."""
        from fugue.helpers.registries import Registries

        return Registries.HOST if self.host is None else self.host


def estimate_max_parallel(
    vram_mb: float,
    ram_mb: float,
    num_workers: int,
    gpu_index: int,
    *,
    process_vram_mb: float,
    worker_ram_mb: float,
    fixed_ram_mb: float = 0.0,
    fixed_vram_mb: float = 0.0,
    ram_safety: float = DEFAULT_SAFETY,
    vram_safety: float = DEFAULT_SAFETY,
    verbose: bool = True,
    _cached_ram: float | None = None,
    _cached_vram: float | None = None,
    _cached_cpus: int | None = None,
    ram_marginal_mb: float | None = None,
    floor_at_one: bool = True,
    loaders_per_unit: int = 1,
    main_process_cores: float = MAIN_PROCESS_CORES,
    worker_cores: float = WORKER_CORES,
    oversubscription: float = OVERSUBSCRIPTION,
) -> int:
    """
    Estimate the maximum number of concurrent units the machine can hold without OOM.
    Considers CPU cores, RAM, and VRAM bottlenecks.

    A unit costs, in VRAM, its tensors (``vram_mb``) plus what its process
    holds outside PyTorch's allocator (``process_vram_mb``): the CUDA context,
    loaded modules, library handles. The same rule for every strategy; which
    figure applies is the strategy's to say, from the profile.

    When ram_marginal_mb is provided and less than ram_mb, uses a two-value
    model: first unit pays ram_mb (cold page-cache), subsequent units pay
    ram_marginal_mb (warm).  N = 1 + floor((usable - first) / marginal).
    Otherwise falls back to the uniform model: N = usable / ram_mb.

    Args:
        vram_mb: Tensor VRAM per unit (profile ``vram_mb``)
        ram_mb: RAM per unit — first-process cost (cold page-cache)
        num_workers: DataLoader workers per loader
        gpu_index: CUDA device ordinal
        process_vram_mb: Non-allocator VRAM per unit, from the profile. The
            strategy picks the field (eager or compiled, or its own if it
            overrides the hook); there is no default, so a caller cannot
            forget it.
        worker_ram_mb: Host RAM per DataLoader worker process, from the profile
        fixed_ram_mb: RAM the group needs once, beyond its units (Ray's head
            node). From the profile, via the strategy.
        fixed_vram_mb: VRAM the group needs once, beyond its units (MPS's
            server). From the profile, via the strategy.
        ram_safety: Fraction of available RAM to consider usable
            (``--ram-safety``; default :data:`helpers.safety.DEFAULT_SAFETY`)
        vram_safety: Fraction of free VRAM to consider usable
            (``--vram-safety``; same default)
        verbose: Print per-limit breakdown (set False when called in a sweep loop)
        _cached_ram: Pre-read available RAM in MB (skips /proc/meminfo read)
        _cached_vram: Pre-read free VRAM in MB (skips NVML call)
        _cached_cpus: Pre-read CPU count (skips os.cpu_count())
        ram_marginal_mb: Marginal RAM per additional unit (warm page-cache).
            When None or >= ram_mb, falls back to uniform model.
        loaders_per_unit: DataLoaders each unit feeds, each with ``num_workers``
            workers. One for a process per job (MPS, Ray); the unified model's
            single process feeds one per data partition it trains on. Workers
            are charged per loader, the unit's own process and RAM once.
        floor_at_one: Report at least 1, which is what a caller sizing a run
            wants. Pass False to let the answer reach 0, which is the only
            way to learn that not even one job fits — `optimize_cluster_layout`
            needs that to tell a worker count that fits from one that does not.
        main_process_cores, worker_cores, oversubscription: The CPU model
            (see the module constants).
    Returns:
        Maximum number of concurrent units (0 only when floor_at_one is False)
    """
    limits: list[int] = []
    reasons: list[str] = []

    # 1. CPU limit (see the module constants).
    cpus = _cached_cpus if _cached_cpus is not None else os.cpu_count()
    assert cpus is not None
    loaders = max(1, loaders_per_unit)
    eff_cores_per_job = (
        main_process_cores + 2 * max(num_workers, 0) * worker_cores * loaders
    )
    # A floor of one says "at least one job fits" whatever the budget, which
    # is what a caller sizing a run wants to hear. A caller *choosing* the
    # budget needs the opposite — see `floor_at_one`.
    floor = 1 if floor_at_one else 0
    cpu_limit = max(
        floor,
        math.floor((cpus * oversubscription) / eff_cores_per_job),
    )
    limits.append(cpu_limit)
    reasons.append(
        f"CPU: {cpus} cores x {oversubscription}x / {eff_cores_per_job:.1f} "
        f"eff-cores/job -> {cpu_limit}"
    )

    # 2. RAM limit
    avail_ram = _cached_ram if _cached_ram is not None else get_available_ram_mb()
    if avail_ram is not None:
        usable_ram = (avail_ram - fixed_ram_mb) * ram_safety
        # train+val loaders, per loader the unit feeds
        worker_overhead = num_workers * 2 * worker_ram_mb * loaders
        overhead_note = f" (- {fixed_ram_mb:.0f}MB fixed)" if fixed_ram_mb > 0 else ""
        # A marginal of 0 is not a cheap second job, it is a broken profile:
        # `_compute_marginal_costs` clamps each delta at 0 and feeds on a
        # running minimum, so one deep transient during the first process can
        # zero every later cost. Admitted, it made `marginal_cost` zero at
        # num_workers=0 — the first count `optimize_cluster_layout` tries — and
        # the division below raised ZeroDivisionError; with workers it gave an
        # absurd concurrency and an OOM instead.
        if ram_marginal_mb is not None and 0 < ram_marginal_mb < ram_mb:
            # Two-value model: first job pays ram_mb (cold), rest pay ram_marginal_mb (warm)
            first_cost = ram_mb + worker_overhead
            marginal_cost = ram_marginal_mb + worker_overhead
            if usable_ram < first_cost:
                ram_limit = floor
            else:
                ram_limit = max(
                    floor, 1 + math.floor((usable_ram - first_cost) / marginal_cost)
                )
            reasons.append(
                f"RAM: {avail_ram:.0f} MB free{overhead_note} × {ram_safety:.0%} | "
                f"first={first_cost:.0f}MB + (N-1)×{marginal_cost:.0f}MB = {ram_limit}"
            )
        else:
            # Uniform model: all jobs pay ram_mb
            ram_per_job = ram_mb + worker_overhead
            ram_limit = max(floor, math.floor(usable_ram / ram_per_job))
            reasons.append(
                f"RAM: {avail_ram:.0f} MB free{overhead_note} × {ram_safety:.0%} / "
                f"{ram_per_job:.0f} MB/job = {ram_limit}"
            )
        limits.append(ram_limit)

    # 3. VRAM limit
    if _cached_vram is not None:
        free_vram: float | None = _cached_vram
    else:
        from fugue.helpers import hardware

        free_vram = hardware.get_free_vram_mb(gpu_index)
    if free_vram is not None:
        usable_vram = (free_vram - fixed_vram_mb) * vram_safety
        vram_per_job = vram_mb + process_vram_mb
        vram_limit = max(floor, math.floor(usable_vram / vram_per_job))
        limits.append(vram_limit)
        vram_note = f" (- {fixed_vram_mb:.0f}MB fixed)" if fixed_vram_mb > 0 else ""
        reasons.append(
            f"VRAM: {free_vram:.0f} MB free{vram_note} × {vram_safety:.0%} / "
            f"({vram_mb:.0f} + {process_vram_mb:.0f} process) MB/job = {vram_limit}"
        )

    result = min(limits) if limits else 1
    result = max(floor, result)
    if verbose:
        print(
            f"  [AUTO] estimate_max_parallel(vram={vram_mb}MB, ram={ram_mb}MB, "
            f"workers={num_workers}) -> {result}"
        )
        for r in reasons:
            print(f"         {r}")
    return result


def optimize_cluster_layout(
    vram_mb: float,
    ram_mb: float,
    gpu_index: int,
    *,
    process_vram_mb: float,
    worker_ram_mb: float,
    fixed_ram_mb: float = 0.0,
    fixed_vram_mb: float = 0.0,
    ram_safety: float = DEFAULT_SAFETY,
    vram_safety: float = DEFAULT_SAFETY,
    max_jobs: int | None = None,
    ram_marginal_mb: float | None = None,
    hardware: HardwareBudget | None = None,
    verbose: bool = True,
    loaders_per_unit: int = 1,
) -> Layout:
    """
    Find the optimal (concurrent_units, num_workers) layout for the hardware.

    A "concurrent unit" is whatever the caller treats as one parallel
    consumer of VRAM/RAM/CPU: a process for ``MPSDispatcher`` / ``RayDispatcher``,
    or the single process holding a bucket of sub-models for
    ``UnifiedModelDispatcher``. The estimator does not distinguish — it just
    counts how many such units fit under the hardware constraints.

    Iterates over all feasible DataLoader worker counts and selects the
    configuration that maximises concurrent units (GPU saturation), breaking
    ties by maximising num_workers (I/O throughput).

    Args:
        vram_mb: Tensor VRAM per concurrent unit (from the profile)
        ram_mb: RAM per concurrent unit (strategy-specific — subprocess for MPS, actor for Ray)
        gpu_index: CUDA device ordinal
        process_vram_mb, worker_ram_mb, fixed_ram_mb, fixed_vram_mb,
        ram_safety, vram_safety: See
            :func:`estimate_max_parallel`. All from the profile.
        max_jobs: Hard cap on concurrent units (e.g. K, the number of actual jobs in the
            group). When set, the search re-optimises worker count for this cap so that
            spare RAM/CPU headroom is allocated to DataLoader workers instead of being
            wasted on phantom extra units.
        loaders_per_unit: DataLoaders each unit feeds; ``workers`` is then per
            loader. See :func:`estimate_max_parallel`.
        hardware: Budget to plan against. Defaults to what this machine reports.
            Passing one is how ``fugue simulate`` asks "what layout would these
            profiles give on that box" without having to be on it — and why the
            simulator does not need its own copy of this function. Its CPU
            model is the one charged.

    Returns:
        The :class:`Layout`: ``units`` at once, ``workers`` per loader.
    """
    # Read the hardware once — it does not change within the sweep loop.
    budget = hardware or HardwareBudget.measured(gpu_index)

    best = (1, 0)
    fits = False

    # Workers per loader top out at the CPU count: the most PyTorch itself
    # suggests for one DataLoader (it warns past len(os.sched_getaffinity(0))).
    # It binds per loader and alike for every strategy; what all the loaders
    # and processes add up to is the CPU and RAM terms' business.
    for w in range(budget.cpus + 1):
        hw_jobs = estimate_max_parallel(
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            num_workers=w,
            gpu_index=gpu_index,
            process_vram_mb=process_vram_mb,
            worker_ram_mb=worker_ram_mb,
            fixed_ram_mb=fixed_ram_mb,
            fixed_vram_mb=fixed_vram_mb,
            ram_safety=ram_safety,
            vram_safety=vram_safety,
            verbose=False,
            _cached_ram=budget.ram_mb,
            _cached_vram=budget.vram_mb,
            _cached_cpus=budget.cpus,
            ram_marginal_mb=ram_marginal_mb,
            floor_at_one=False,
            loaders_per_unit=loaders_per_unit,
            main_process_cores=budget.main_process_cores,
            worker_cores=budget.worker_cores,
            oversubscription=budget.oversubscription,
        )
        # A worker count that does not leave room for a single job is not a
        # layout, and the floored estimate could not say so: it reported 1
        # for a budget it had already blown, which then tied with every
        # feasible count and lost only on having fewer workers.
        if hw_jobs < 1:
            continue
        fits = True
        effective = min(max_jobs, hw_jobs) if max_jobs is not None else hw_jobs
        # More workers on a tie, which is right once the ties are only between
        # counts that fit: when the cap is what binds rather than the hardware,
        # the spare capacity is free and belongs in the input pipeline. What
        # made this degenerate was the feasibility test above being absent —
        # `effective` is constant whenever the cap binds at every worker count,
        # so every `w` tied and the largest won regardless of budget, and a
        # caller passing max_jobs=1 (which the unified model does on every run)
        # came back with `workers = os.cpu_count()`, unchecked against RAM.
        if (effective, w) > best:
            best = (effective, w)

    if verbose and not fits:
        print(
            f"  [WARN] Not even one unit fits in what is free "
            f"({budget.describe()}): launching one with no DataLoader workers "
            f"anyway, which may run out of memory."
        )
    if verbose:
        print(
            f"  [AUTO] optimize_cluster_layout -> parallel={best[0]}, workers={best[1]}"
        )
    return Layout(units=best[0], workers=best[1])


def workers_for_concurrency(
    concurrent_units: int,
    loaders_per_unit: int = 1,
    cpus: int | None = None,
    *,
    main_process_cores: float = MAIN_PROCESS_CORES,
    worker_cores: float = WORKER_CORES,
    oversubscription: float = OVERSUBSCRIPTION,
) -> int:
    """DataLoader workers per unit when there is no complete profile.

    Inverts the CPU term of :func:`estimate_max_parallel`. That function asks
    "how many units fit given W workers"; here the unit count is already fixed
    (nothing was measured, so nothing caps it) and the question is the other
    way round: how many workers still fit under the same CPU model.

        jobs <= cpus·over / (main + 2·worker·W)
          =>   W <= (cpus·over/jobs - main) / (2·worker)

    which with the default model is ``4·cpus/jobs - 1``. Capped at the CPU
    count, the per-DataLoader ceiling every layout uses (the most PyTorch
    suggests for one loader; see ``optimize_cluster_layout``).

    Per loader when a unit feeds several (the unified model's one process
    with a loader per data partition): the same CPU term, divided among them.

    ``cpus`` defaults to this machine's; the simulator passes the box it plans for.
    """
    cpus = cpus or os.cpu_count() or 1
    per_unit = (
        cpus * oversubscription / max(1, concurrent_units) - main_process_cores
    ) / (2 * worker_cores)
    return max(0, min(cpus, math.floor(per_unit / max(1, loaders_per_unit))))


def plan_units(
    budget: ProfileBudget,
    hardware: HardwareBudget,
    *,
    gpu_index: int = 0,
    max_jobs: int | None,
    num_workers: int | None,
    verbose: bool,
    vram_mb: float | None = None,
    loaders: int = 1,
) -> Layout:
    """The :class:`Layout` for units that each cost ``budget``.

    The one path every strategy's layout goes through. ``num_workers`` pins
    the DataLoader workers, which changes the question: the joint optimiser
    answers "N units *at W workers*", so a pinned W re-estimates N at W rather
    than swapping W into an answer computed for another one — the way a capped
    run OOMs anyway. ``vram_mb`` overrides the tensor figure for a unit that
    holds several jobs (the unified model's bucket). What the group needs
    once (``budget.fixed_ram_mb``, ``budget.fixed_vram_mb``) is subtracted
    from the budget before dividing it among the units; the hardware's
    ``ram_safety`` and ``vram_safety`` are the fractions a layout may fill.
    """
    vram = budget.vram_mb if vram_mb is None else vram_mb
    if num_workers is not None:
        jobs = estimate_max_parallel(
            vram_mb=vram,
            ram_mb=budget.ram_mb,
            num_workers=num_workers,
            gpu_index=gpu_index,
            process_vram_mb=budget.process_vram_mb,
            worker_ram_mb=budget.worker_ram_mb,
            fixed_ram_mb=budget.fixed_ram_mb,
            fixed_vram_mb=budget.fixed_vram_mb,
            ram_safety=hardware.ram_safety,
            vram_safety=hardware.vram_safety,
            ram_marginal_mb=budget.ram_marginal_mb,
            verbose=verbose,
            _cached_ram=hardware.ram_mb,
            _cached_vram=hardware.vram_mb,
            _cached_cpus=hardware.cpus,
            loaders_per_unit=loaders,
            main_process_cores=hardware.main_process_cores,
            worker_cores=hardware.worker_cores,
            oversubscription=hardware.oversubscription,
        )
        if max_jobs is not None:
            jobs = min(jobs, max_jobs)
        return Layout(units=jobs, workers=num_workers)
    return optimize_cluster_layout(
        vram_mb=vram,
        ram_mb=budget.ram_mb,
        gpu_index=gpu_index,
        process_vram_mb=budget.process_vram_mb,
        worker_ram_mb=budget.worker_ram_mb,
        fixed_ram_mb=budget.fixed_ram_mb,
        fixed_vram_mb=budget.fixed_vram_mb,
        ram_safety=hardware.ram_safety,
        vram_safety=hardware.vram_safety,
        max_jobs=max_jobs,
        ram_marginal_mb=budget.ram_marginal_mb,
        hardware=hardware,
        verbose=verbose,
        loaders_per_unit=loaders,
    )
