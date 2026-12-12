"""Abstract base class and shared helpers for execution strategies."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from fugue.helpers.compiling import recorded_compile_mode
from fugue.helpers.hardware import (
    HardwareBudget,
    estimate_max_parallel,
    get_free_vram_mb,
    optimize_cluster_layout,
    workers_for_concurrency,
)
from fugue.helpers.registries import HOST_KEY, Registries
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.helpers.training import JobSpec


@dataclass(frozen=True)
class ProfileBudget:
    """What one unit of a group costs an executor, all read from the profile.

    Built only from a complete profile (see
    :meth:`ExecutionStrategy.missing_profile_fields`): nothing here is a
    default or a run-time measurement.

    Attributes:
        vram_mb: Tensor VRAM of the heaviest job (``vram_mb``).
        process_vram_mb: VRAM each of the executor's processes holds outside
            PyTorch's allocator, from the field the executor declares.
        ram_mb: Host RAM of the first unit (cold page cache).
        ram_marginal_mb: Host RAM of each further unit, or None (uniform model).
        worker_ram_mb: Host RAM per DataLoader worker (``_host``).
        fixed_ram_mb: Host RAM the group needs once, beyond its units (Ray's
            head node), as the executor declares it from ``_host``.
        fixed_vram_mb: VRAM the group needs once, beyond its units (MPS's
            server), as the executor declares it from ``_host``.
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


def _plan_units(
    budget: ProfileBudget,
    *,
    gpu_index: int,
    max_jobs: int | None,
    num_workers: int | None,
    hardware: HardwareBudget | None,
    verbose: bool,
    vram_mb: float | None = None,
    loaders: int = 1,
    ram_safety: float = DEFAULT_SAFETY,
    vram_safety: float = DEFAULT_SAFETY,
) -> dict:
    """``{"jobs", "workers"}`` for units that each cost ``budget``.

    The one path every executor's layout goes through. ``num_workers`` pins
    the DataLoader workers, which changes the question: the joint optimiser
    answers "N units *at W workers*", so a pinned W re-estimates N at W rather
    than swapping W into an answer computed for another one — the way a capped
    run OOMs anyway. ``vram_mb`` overrides the tensor figure for a unit that
    holds several jobs (the unified model's bucket). What the group needs
    once (``budget.fixed_ram_mb``, ``budget.fixed_vram_mb``) is subtracted
    from the budget before dividing it among the units. ``ram_safety`` and
    ``vram_safety`` are the fractions of that budget a layout may fill.
    """
    vram = budget.vram_mb if vram_mb is None else vram_mb
    if num_workers is not None:
        hw = hardware or HardwareBudget.measured(gpu_index)
        jobs = estimate_max_parallel(
            vram_mb=vram,
            ram_mb=budget.ram_mb,
            num_workers=num_workers,
            gpu_index=gpu_index,
            process_vram_mb=budget.process_vram_mb,
            worker_ram_mb=budget.worker_ram_mb,
            fixed_ram_mb=budget.fixed_ram_mb,
            fixed_vram_mb=budget.fixed_vram_mb,
            ram_safety=ram_safety,
            vram_safety=vram_safety,
            ram_marginal_mb=budget.ram_marginal_mb,
            verbose=verbose,
            _cached_ram=hw.ram_mb,
            _cached_vram=hw.vram_mb,
            _cached_cpus=hw.cpus,
            loaders_per_unit=loaders,
        )
        if max_jobs is not None:
            jobs = min(jobs, max_jobs)
        return {"jobs": jobs, "workers": num_workers}
    return optimize_cluster_layout(
        vram_mb=vram,
        ram_mb=budget.ram_mb,
        gpu_index=gpu_index,
        process_vram_mb=budget.process_vram_mb,
        worker_ram_mb=budget.worker_ram_mb,
        fixed_ram_mb=budget.fixed_ram_mb,
        fixed_vram_mb=budget.fixed_vram_mb,
        ram_safety=ram_safety,
        vram_safety=vram_safety,
        max_jobs=max_jobs,
        ram_marginal_mb=budget.ram_marginal_mb,
        hardware=hardware,
        verbose=verbose,
        loaders_per_unit=loaders,
    )


def _recorded_for(slug: str) -> tuple[str, ...]:
    """What the executor registered under this slug declares it records."""
    from fugue.core.executors.registry import get_executor

    try:
        return get_executor(slug).records
    except ValueError:
        return ()


def _process_per_job(slug: str) -> bool:
    """Whether each of this executor's jobs trains in a concurrent process."""
    from fugue.core.executors.registry import get_executor

    try:
        return get_executor(slug).process_per_job
    except ValueError:
        return False


def _group_steady_vram(
    slug: str,
    results: list[dict[str, Any]],
    parallel: int | None,
    device_processes: dict[int, float] | None = None,
) -> float | None:
    """The group's steady-state memory from its jobs' (see mark_warmup_done).

    Summed over the jobs that train side by side when each has a process --
    the ``parallel`` largest, since a layout capped below K runs them in
    waves (an upper bound when the jobs differ in size) -- and the largest
    when one process trains them all. Blank unless every job has one: a
    partial sum (a failed job, a trial a pruning scheduler stopped after its
    first epoch) would read as a smaller group, not a missing value.

    The exception is a trial a pruning scheduler stopped at its first epoch:
    it never reaches the window, and once it is stopped it no longer holds
    memory, so the group's steady memory is that of the trials that went on.
    A process the group needs and no job owns -- one the group's monitor saw
    come onto the device and stay, under a pid no job reported, such as MPS's
    server -- adds its memory once. Nothing is named per executor: whatever a
    strategy brings onto the device besides its jobs is counted.
    """
    kept = [
        r
        for r in results
        if not (
            r.get("vram_steady_mb") is None
            and r.get("early_stopped")
            and (r.get("epochs_run") or 0) <= 1
        )
    ]
    raw = [r.get("vram_steady_mb") for r in kept]
    if not raw or any(v is None for v in raw):
        return None
    job_pids = {r.get("pid") for r in results}
    shared = sum(
        mb for pid, mb in (device_processes or {}).items() if pid not in job_pids
    )
    vals = sorted((float(v) for v in raw if v is not None), reverse=True)
    if _process_per_job(slug):
        own = sum(vals[: parallel or len(vals)])
    else:
        own = vals[0]
    return own + shared


def _samples_per_group(slug: str) -> bool:
    """Whether this executor's GPU metrics come from a group-level monitor."""
    from fugue.core.executors.registry import get_executor

    try:
        return get_executor(slug).group_gpu_metrics
    except ValueError:
        return True


def _group_energy(
    gpu_group: dict[str, Any], results: list[dict[str, Any]], executor: str
) -> float | None:
    """The group's energy: measured for the whole group, or summed from its jobs.

    Which one is not a guess from an empty dict — it is what the executor
    declares. Jobs that ran *concurrently* each sample the whole device, so
    adding their energies counts the same joules K times; only an executor
    whose jobs run one at a time (``group_gpu_metrics=False``) can be summed.
    SequentialExecutor built that sum by hand while everyone else read the
    monitor, and here both answers come out of the same place.
    """
    measured = gpu_group.get("energy_j")
    if measured is not None:
        return float(measured)
    if _samples_per_group(executor):
        # Its metrics come from a monitor that reported none: not measured.
        return None
    per_job = [r.get("energy_j") for r in results]
    if results and not any(e is not None for e in per_job):
        # Jobs ran and none reported energy — a card without the NVML counter,
        # or no card at all. Blank says "not measured"; a 0 here would be a
        # measurement that never happened. An empty group still sums to 0,
        # which is the arithmetic and not a claim about hardware.
        return None
    return float(sum(e for e in per_job if e is not None))


class ExecutionStrategy(ABC):
    """Abstract base class for execution strategies."""

    def __init__(
        self,
        *,
        max_parallel: int | None = None,
        num_workers: int | None = None,
        vram_safety: float = DEFAULT_SAFETY,
        ram_safety: float = DEFAULT_SAFETY,
    ) -> None:
        """Args:
        max_parallel: Hard cap on concurrent units, overriding the estimate.
        num_workers: DataLoader workers per unit, overriding the estimate.
        vram_safety: Fraction of the free VRAM the estimate may fill.
        ram_safety: Fraction of the available RAM the estimate may fill.
        """
        self._max_parallel = max_parallel
        self._num_workers = num_workers
        self._vram_safety = vram_safety
        self._ram_safety = ram_safety

    def resolve_layout(self, jobs: list[JobSpec], gpu_index: int) -> tuple[int, int]:
        """Return ``(concurrent_units, num_workers)`` for this group.

        Three ways to get there, in order of precedence:

        1. What the user passed (``--max-parallel`` / ``--num-workers``). An
           explicit number always wins — it is the knob for tuning a layout by
           hand on hardware nobody profiled.
        2. The estimate from the measured profile, when it is complete for
           this executor (:meth:`missing_profile_fields`).
        3. Everything at once. Without a complete profile there is no figure
           to divide by, and inventing one — a constant, or a cost measured
           now — would be worse than admitting it: the run launches all K
           units and either fits or OOMs, which is the signal to lower
           ``--max-parallel`` (or profile the pair).
        """
        K = len(jobs)
        compiled = bool(jobs and jobs[0].compile)
        profiles = self.group_profiles(jobs)
        missing = self.missing_profile_fields(profiles, Registries.HOST, compiled)
        if missing:
            return self.unprofiled_layout(K, missing)
        budget = self.budget_from_profiles(
            [p for p in profiles.values() if p is not None],
            Registries.HOST,
            compiled=compiled,
        )
        layout = self.plan_layout(
            budget,
            K=K,
            gpu_index=gpu_index,
            num_workers=self._num_workers,
            ram_safety=self._ram_safety,
            vram_safety=self._vram_safety,
        )
        return self._apply_overrides(layout["jobs"], layout["workers"], K)

    def unprofiled_layout(
        self, K: int, missing: Sequence[str], loaders: int = 1
    ) -> tuple[int, int]:
        """Path 3: all K units at once (or ``--max-parallel``), with a warning.

        The warning names what is missing, so an incomplete profile reads
        differently from an absent one and says what to re-measure.
        """
        plan = self.unprofiled_plan(K, loaders=loaders)
        units = self._capped(K) or plan["jobs"]
        workers = (
            self._num_workers if self._num_workers is not None else plan["workers"]
        )
        print(
            f"  [WARN] No complete profile for this workload under {self.slug} "
            f"(missing: {', '.join(missing)}): running {units}/{K} "
            f"units at once with {workers} workers, without a memory check."
        )
        return units, workers

    @classmethod
    def unprofiled_plan(cls, K: int, loaders: int = 1, cpus: int | None = None) -> dict:
        """``{"jobs", "workers"}`` path 3 gives: every unit, workers from the CPU term.

        One process per job: K units, each feeding one loader. The unified
        model overrides it — its K sub-models are one process.
        """
        return {"jobs": K, "workers": workers_for_concurrency(K, cpus=cpus)}

    def _workers(self, estimated: int) -> int:
        """``--num-workers`` if the user set it, the estimate otherwise."""
        return self._num_workers if self._num_workers is not None else estimated

    def _capped(self, K: int) -> int | None:
        """``--max-parallel`` for a group of K units, or None when not passed.

        Never above K: the figure is what gets launched and recorded, and what
        Ray and MPS divide the card by. Eight slots for four jobs started four
        idle actors and gave each MPS client an eighth of the GPU.
        """
        return None if self._max_parallel is None else min(self._max_parallel, K)

    def _apply_overrides(self, units: int, workers: int, K: int) -> tuple[int, int]:
        """Let explicit CLI numbers win over an estimate, saying so when they do."""
        cap = self._capped(K)
        if cap is not None and cap != units:
            print(f"  [INFO] --max-parallel={self._max_parallel} overrides {units}")
            units = cap
        if self._num_workers is not None and self._num_workers != workers:
            print(f"  [INFO] --num-workers={self._num_workers} overrides {workers}")
            workers = self._num_workers
        return units, workers

    @abstractmethod
    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute a list of jobs using a specific execution strategy.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        ...

    def finish(
        self,
        jobs: list[JobSpec],
        results: list[dict[str, Any]],
        *,
        T_group: float,
        workers: int,
        units: int | None = None,
        gpu_group: dict[str, Any] | None = None,
        K: int | None = None,
        group_id: str | None = None,
        **recorded: Any,
    ) -> dict[str, Any]:
        """The group row for this run. Pass what only this executor knows.

        Everything else is already here: the id, the slug the run is recorded
        under, how many jobs there were and whether they compiled come from
        ``self`` and ``jobs``, and the totals from ``results``. Every executor
        used to spell those four out at the call site, identically, which is
        four chances each to pass the wrong one — and the reason writing an
        executor started by reading somebody else's.

        Args:
            jobs: what was asked for. Supplies K and the compile flag.
            results: what came back, one dict per job.
            T_group: wall-clock for the group. *Where* the clock starts stays
                the executor's decision — it is a measurement boundary, not
                bookkeeping — so it is passed rather than taken here.
            workers: DataLoader workers per unit, as actually used.
            units: concurrent units, as actually used. Left out by an executor
                that runs one job at a time, where the column has no meaning.
            gpu_group: group-level GPU metrics, for executors that sample the
                device once for the whole group instead of per job.
            K: how many units the group represents, when that is not
                ``len(jobs)`` — the unified model counts sub-models.
            group_id: the id, when the executor minted it earlier for its own
                logs. One is minted here otherwise.
            **recorded: this executor's own columns, as declared in its spec.
        """
        return self._build_group_metrics(
            group_id or self.new_group_id(),
            self.slug,
            results,
            T_group,
            len(jobs) if K is None else K,
            gpu_group or {},
            units,
            workers,
            compile=jobs[0].compile if jobs else False,
            compile_mode=(
                recorded_compile_mode(jobs[0].compile, jobs[0].compile_mode)
                if jobs
                else ""
            ),
            drop_last=jobs[0].drop_last if jobs else "",
            **recorded,
        )

    @staticmethod
    def _build_group_metrics(
        group_id: str,
        executor: str,
        results: list[dict[str, Any]],
        T_group: float,
        K: int,
        gpu_group: dict[str, Any],
        eff_parallel: int | None,
        effective_nw: int,
        compile: bool = False,
        compile_mode: str = "",
        drop_last: bool | str = "",
        **recorded: Any,
    ) -> dict[str, Any]:
        """Build the group-level metrics dict from a completed parallel run.

        ``recorded`` carries whatever the executor declares in its spec's
        ``records`` — Ray's scheduler, the unified model's feature signature.
        This used to take ``scheduler`` by name, so the shared builder knew a
        concept only one executor has, and a second executor with a column of
        its own had to assign it onto the returned dict afterwards.
        """
        declared = set(_recorded_for(executor))
        unknown = set(recorded) - declared
        if unknown:
            # A named parameter caught this before: `schedular="asha"` now
            # type-checks, lands a key nobody reads, gets dropped on the way
            # out, and the column comes out blank for a whole campaign with no
            # error anywhere — the direction nobody notices.
            raise TypeError(
                f"executor {executor!r} recorded {sorted(unknown)}, which it "
                f"does not declare. Its spec declares {sorted(declared)}."
            )
        total_samples = sum(r.get("total_samples", 0) for r in results)
        throughput_group = total_samples / T_group if T_group > 0 else 0.0
        return {
            "group_id": group_id,
            "T_group": T_group,
            "total_samples": total_samples,
            "throughput_group": throughput_group,
            "energy_group": _group_energy(gpu_group, results, executor),
            "gpu_util_mean": gpu_group.get("gpu_util_mean"),
            "gpu_util_max": gpu_group.get("gpu_util_max"),
            "vram_peak_mb": gpu_group.get("vram_peak_mb"),
            "vram_steady_mb": _group_steady_vram(
                executor,
                results,
                eff_parallel,
                gpu_group.get("device_processes"),
            ),
            "K": K,
            "executor": executor,
            "compile": compile,
            "compile_mode": compile_mode,
            "drop_last": drop_last,
            "max_parallel": eff_parallel,
            "num_workers": effective_nw,
            **recorded,
        }

    @staticmethod
    def _vram_fits(
        required_mb: float, gpu_index: int, safety: float = DEFAULT_SAFETY
    ) -> bool:
        """Whether ``required_mb`` is at most ``safety``× the free VRAM on ``gpu_index``.

        Returns True when NVML cannot be queried (no way to validate, optimistic
        behaviour matching the rest of the codebase).
        """
        free = get_free_vram_mb(gpu_index)
        if free is None:
            return True
        return required_mb <= free * safety

    # ── What a profiled pair costs this executor ─────────────────────────────
    # The same measured pair costs different host RAM depending on who runs it:
    # a Ray actor carries more than an MPS client. Each executor answers for
    # itself, so the layout simulator can ask any of them — it used to branch on
    # the slug and reach into these as private statics, which meant a plugin
    # executor could not be simulated at all.

    #: The slug this instance was built for, stamped by ``build_executor``.
    #: Two specs may share one class, so the class alone cannot answer.
    _slug: str = ""

    @property
    def slug(self) -> str:
        """The slug this executor is registered under.

        It is the value of the ``executor`` column, the prefix of every group
        id, and what ``--exec`` accepts — one string, asked for rather than
        repeated in each executor. What it was *built for* when that is known,
        falling back to what the class is registered as, so an executor
        constructed directly still answers.
        """
        if self._slug:
            return self._slug
        from fugue.core.executors.registry import slug_for

        return slug_for(type(self))

    def new_group_id(self) -> str:
        """A fresh id for one group of jobs, prefixed with this executor.

        The prefix is the registered slug, so a group id says which executor
        wrote it without a lookup. Each executor used to spell its own out, and
        the one that got renamed kept the old spelling in its ids long after
        the column and the CLI had moved on.
        """
        return f"{self.slug}_{uuid.uuid4().hex[:8]}"

    @classmethod
    def ram_first(cls, profile: dict, compiled: bool) -> float:
        """Host RAM the first unit costs — the cold page-cache figure."""
        if compiled and "ram_mb_compiled" in profile:
            return profile["ram_mb_compiled"]
        return profile["ram_mb"]

    @classmethod
    def ram_marginal(cls, profile: dict, compiled: bool) -> float | None:
        """Host RAM each *additional* unit costs, or None when unprofiled."""
        if compiled:
            return profile.get(
                "ram_mb_marginal_compiled", profile.get("ram_mb_marginal")
            )
        return profile.get("ram_mb_marginal")

    #: Per-pair profile field holding the VRAM each of this executor's
    #: processes holds outside PyTorch's allocator: CUDA context, loaded
    #: modules, library handles. The generic assumption is a process with a
    #: context of its own, which every built-in executor uses. A compiled run
    #: also loads Triton/Inductor modules there, so it reads its own field.
    #: A strategy whose processes do not fit the assumption — MPS clients,
    #: which share the server's context and are overcharged by it — can point
    #: these at a field with its own measured cost.
    process_vram_field: ClassVar[str] = "vram_process_mb"
    process_vram_field_compiled: ClassVar[str] = "vram_process_compiled_mb"

    @classmethod
    def process_field(cls, compiled: bool) -> str:
        """The process-VRAM field a run reads, eager or compiled."""
        return cls.process_vram_field_compiled if compiled else cls.process_vram_field

    @classmethod
    def required_pair_fields(cls, compiled: bool = False) -> tuple[str, ...]:
        """Fields every (model, dataset) profile needs for this executor's estimate."""
        return ("vram_mb", "ram_mb", cls.process_field(compiled))

    @classmethod
    def required_host_fields(cls) -> tuple[str, ...]:
        """Fields the ``_host`` section needs for this executor's estimate."""
        return ("ram_worker_mb",)

    @classmethod
    def group_ram_mb(cls, host: Mapping[str, Any]) -> float:
        """Host RAM the group needs once, beyond its units. Nothing by default.

        Ray overrides it with its head node. A strategy that brings a
        process of its own besides its jobs declares its measured RAM here.
        """
        return 0.0

    @classmethod
    def group_vram_mb(cls, host: Mapping[str, Any]) -> float:
        """VRAM the group needs once, beyond its units. Nothing by default.

        The hook for a process on the device that no job owns, such as MPS's
        server: overriding it with a measured cost charges it once, instead of
        leaving it to the safety margin as the built-in executors do.
        """
        return 0.0

    @classmethod
    def missing_profile_fields(
        cls,
        profiles: Mapping[str, Mapping[str, Any] | None],
        host: Mapping[str, Any],
        compiled: bool = False,
    ) -> list[str]:
        """What the profile lacks for this executor to estimate, as ``key.field``.

        The single completeness check: empty means complete. A pair with no
        profile at all is reported as ``key (not profiled)``. Partial
        knowledge is no knowledge — one gap and the group takes path 3.

        Args:
            profiles: ``model__dataset`` → its profile, or None if unmeasured.
            host: The GPU bucket's ``_host`` section.
            compiled: Whether the run compiles, which needs the compiled
                process-VRAM field instead of the eager one.
        """
        missing: list[str] = []
        for key, profile in profiles.items():
            if profile is None:
                missing.append(f"{key} (not profiled)")
                continue
            missing += [
                f"{key}.{f}"
                for f in cls.required_pair_fields(compiled)
                if profile.get(f) is None
            ]
        missing += [
            f"{HOST_KEY}.{f}" for f in cls.required_host_fields() if host.get(f) is None
        ]
        return missing

    @classmethod
    def budget_from_profiles(
        cls,
        profiles: Sequence[Mapping[str, Any]],
        host: Mapping[str, Any],
        compiled: bool,
    ) -> ProfileBudget:
        """The per-unit cost of a group whose profiles are complete.

        The heaviest job sets the slot cost: the estimator picks a concurrency
        under that assumption and lighter jobs simply leave headroom unused.
        Call :meth:`missing_profile_fields` first; a gap here is a KeyError,
        not a guess.
        """
        marginals = [cls.ram_marginal(dict(p), compiled) for p in profiles]
        process = cls.process_field(compiled)
        return ProfileBudget(
            vram_mb=max(float(p["vram_mb"]) for p in profiles),
            process_vram_mb=max(float(p[process]) for p in profiles),
            ram_mb=max(cls.ram_first(dict(p), compiled) for p in profiles),
            ram_marginal_mb=(
                max(m for m in marginals if m is not None)
                if all(m is not None for m in marginals)
                else None
            ),
            worker_ram_mb=float(host["ram_worker_mb"]),
            fixed_ram_mb=cls.group_ram_mb(host),
            fixed_vram_mb=cls.group_vram_mb(host),
            host=dict(host),
        )

    @staticmethod
    def group_profiles(jobs: list[JobSpec]) -> dict[str, dict[str, Any] | None]:
        """``model__dataset`` → profile (or None) for each distinct pair in ``jobs``."""
        return {
            f"{j.model.lower()}__{j.dataset.lower()}": Registries.profile_for(
                j.model, j.dataset
            )
            for j in jobs
        }

    @classmethod
    def profile_budget(cls, jobs: list[JobSpec]) -> ProfileBudget | None:
        """The group's per-unit cost, or None when the profile is incomplete."""
        compiled = bool(jobs and jobs[0].compile)
        profiles = cls.group_profiles(jobs)
        if cls.missing_profile_fields(profiles, Registries.HOST, compiled):
            return None
        return cls.budget_from_profiles(
            [p for p in profiles.values() if p is not None],
            Registries.HOST,
            compiled=compiled,
        )

    @classmethod
    def plan_layout(
        cls,
        budget: ProfileBudget,
        *,
        K: int,
        gpu_index: int,
        num_workers: int | None = None,
        hardware: HardwareBudget | None = None,
        verbose: bool = True,
        ram_safety: float = DEFAULT_SAFETY,
        vram_safety: float = DEFAULT_SAFETY,
    ) -> dict:
        """``{"jobs", "workers"}`` this executor would run for a complete profile.

        The default is one process per job, each charged its tensors plus its
        process's own VRAM, capped at K, after what the group needs once
        (Ray's head, MPS's server; see :meth:`group_ram_mb`,
        :meth:`group_vram_mb`). The unified model overrides it to charge one
        process for K sub-models.
        A classmethod so ``fugue simulate`` asks the executor itself.
        """
        return _plan_units(
            budget,
            gpu_index=gpu_index,
            max_jobs=K,
            num_workers=num_workers,
            hardware=hardware,
            verbose=verbose,
            ram_safety=ram_safety,
            vram_safety=vram_safety,
        )

    @staticmethod
    def _mps_ram(profile: dict, compile_mode: bool) -> float:
        """Return first-process RAM for MPS executor (cold page-cache cost)."""
        if compile_mode and "ram_mb_compiled" in profile:
            return profile["ram_mb_compiled"]
        return profile["ram_mb"]

    @staticmethod
    def _mps_ram_marginal(profile: dict, compile_mode: bool) -> float | None:
        """Return marginal RAM for MPS executor (warm page-cache cost). None if not profiled."""
        if compile_mode:
            return profile.get(
                "ram_mb_marginal_compiled", profile.get("ram_mb_marginal")
            )
        return profile.get("ram_mb_marginal")

    @staticmethod
    def _ray_ram(profile: dict, compile_mode: bool) -> float:
        """Return first-actor RAM for Ray executor (cold cost). Falls back to subprocess profile."""
        if compile_mode:
            return profile.get(
                "ram_mb_ray_compiled", profile.get("ram_mb_compiled", profile["ram_mb"])
            )
        return profile.get("ram_mb_ray", profile["ram_mb"])

    @staticmethod
    def _is_heterogeneous(jobs: list[JobSpec]) -> bool:
        """True when jobs span more than one (model, dataset) — i.e. multi_model."""
        if not jobs:
            return False
        head = (jobs[0].model.lower(), jobs[0].dataset)
        return any((j.model.lower(), j.dataset) != head for j in jobs)

    @staticmethod
    def _ray_ram_marginal(profile: dict, compile_mode: bool) -> float | None:
        """Return marginal RAM per additional Ray actor (warm cost). None if not profiled.

        For compiled jobs, always returns None so the estimator uses the uniform
        model with ram_first as the per-actor cost.  Rationale: torch.compile
        spawns triton daemon subprocesses per actor; when N actors compile
        simultaneously each pays the full compilation spike independently — there
        is no page-cache sharing benefit for the compilation overhead.
        """
        if compile_mode:
            return None
        return profile.get("ram_mb_ray_marginal")
