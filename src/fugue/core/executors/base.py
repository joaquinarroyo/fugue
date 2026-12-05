"""Abstract base class and shared helpers for execution strategies."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Any

from fugue.helpers.compiling import recorded_compile_mode
from fugue.helpers.hardware import (
    HardwareBudget,
    estimate_max_parallel,
    get_free_vram_mb,
    optimize_cluster_layout,
    workers_for_concurrency,
)
from fugue.helpers.registries import Registries
from fugue.helpers.training import JobSpec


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
    ) -> None:
        """Args:
        max_parallel: Hard cap on concurrent units, overriding the estimate.
        num_workers: DataLoader workers per unit, overriding the estimate.
        """
        self._max_parallel = max_parallel
        self._num_workers = num_workers

    def resolve_layout(
        self,
        *,
        K: int,
        gpu_index: int,
        vram_mb: float | None,
        ram_mb: float | None,
        ram_marginal_mb: float | None = None,
        ray_overhead_mb: float = 0.0,
    ) -> tuple[int, int]:
        """Return ``(concurrent_units, num_workers)`` for this group.

        Three ways to get there, in order of precedence:

        1. What the user passed (``--max-parallel`` / ``--num-workers``). An
           explicit number always wins — it is the knob for tuning a layout by
           hand on hardware nobody profiled.
        2. The estimate from the measured profile, when there is one.
        3. Everything at once. Without a profile there is no VRAM or RAM figure
           to divide by, and inventing one would be worse than admitting it:
           the run launches all K units and either fits or OOMs, which is the
           signal to lower ``--max-parallel`` (or profile the pair).
        """
        if vram_mb is None or ram_mb is None:
            units = K if self._max_parallel is None else self._max_parallel
            workers = (
                self._num_workers
                if self._num_workers is not None
                else workers_for_concurrency(units)
            )
            print(
                f"  [WARN] No profile for this workload: running {units}/{K} units "
                f"at once with {workers} workers, without a memory check."
            )
            return units, workers

        if self._num_workers is not None:
            # Pinned workers change the answer: the estimator picks the unit
            # count *for a given* worker count — each worker costs CPU share and
            # its own RAM. Swapping W into a layout computed for another W is
            # how a capped run OOMs anyway, so re-estimate at the pinned value.
            units = estimate_max_parallel(
                vram_mb=vram_mb,
                ram_mb=ram_mb,
                num_workers=self._num_workers,
                gpu_index=gpu_index,
                ray_overhead_mb=ray_overhead_mb,
                ram_marginal_mb=ram_marginal_mb,
                verbose=False,
            )
            return self._apply_overrides(min(units, K), self._num_workers)

        layout = optimize_cluster_layout(
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            gpu_index=gpu_index,
            max_jobs=K,
            ram_marginal_mb=ram_marginal_mb,
            ray_overhead_mb=ray_overhead_mb,
        )
        return self._apply_overrides(layout["jobs"], layout["workers"])

    def _workers(self, estimated: int) -> int:
        """``--num-workers`` if the user set it, the estimate otherwise."""
        return self._num_workers if self._num_workers is not None else estimated

    def _apply_overrides(self, units: int, workers: int) -> tuple[int, int]:
        """Let explicit CLI numbers win over an estimate, saying so when they do."""
        if self._max_parallel is not None and self._max_parallel != units:
            print(f"  [INFO] --max-parallel={self._max_parallel} overrides {units}")
            units = self._max_parallel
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
    def _vram_fits(required_mb: float, gpu_index: int, safety: float = 0.95) -> bool:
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

    @classmethod
    def profile_budget(
        cls, jobs: list[JobSpec]
    ) -> tuple[float, float, float | None] | None:
        """``(vram, ram, ram_marginal)`` for a group, or None if any job is unprofiled.

        The heaviest job sets the slot cost: the estimator picks a concurrency
        under that assumption and lighter jobs simply leave headroom unused.
        Partial knowledge is no knowledge — one unprofiled pair and there is
        nothing to divide the memory by.

        Shared by every executor that runs one process per job. It was written
        out once in MPSExecutor and once in RayExecutor, differing only in which
        RAM accessor they called and spelling the same guard two opposite ways.
        """
        found = [Registries.profile_for(j.model, j.dataset) for j in jobs]
        profiles = [p for p in found if p is not None]
        if len(profiles) != len(jobs):
            return None
        compiled = jobs[0].compile
        vram = max(p["vram_mb"] for p in profiles)
        ram = max(cls.ram_first(p, compiled) for p in profiles)
        marginals = [cls.ram_marginal(p, compiled) for p in profiles]
        marginal = (
            max(m for m in marginals if m is not None)
            if all(m is not None for m in marginals)
            else None
        )
        return vram, ram, marginal

    @classmethod
    def plan_layout(
        cls,
        *,
        vram_mb: float,
        ram_mb: float,
        ram_marginal_mb: float | None,
        K: int,
        gpu_index: int,
        num_workers: int | None = None,
        hardware: HardwareBudget | None = None,
        verbose: bool = True,
    ) -> dict:
        """``{"jobs", "workers"}`` this executor would run for one profiled pair.

        The default jointly optimises both, which is what every executor
        without a fixed overhead of its own does. Ray overrides it: its actors
        pay a head cost that has to be discovered before it can be charged.
        """
        if num_workers is not None:
            budget = hardware or HardwareBudget.measured(gpu_index)
            jobs = estimate_max_parallel(
                vram_mb=vram_mb,
                ram_mb=ram_mb,
                num_workers=num_workers,
                gpu_index=gpu_index,
                ram_marginal_mb=ram_marginal_mb,
                verbose=verbose,
                _cached_ram=budget.ram_mb,
                _cached_vram=budget.vram_mb,
                _cached_cpus=budget.cpus,
                _cuda_context_mb=budget.cuda_context_mb,
            )
            return {"jobs": min(jobs, K), "workers": num_workers}
        return optimize_cluster_layout(
            vram_mb=vram_mb,
            ram_mb=ram_mb,
            gpu_index=gpu_index,
            max_jobs=K,
            ram_marginal_mb=ram_marginal_mb,
            hardware=hardware,
            verbose=verbose,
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
