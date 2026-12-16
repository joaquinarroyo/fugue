"""The dispatcher — a strategy's role in the launching process — and what
every dispatcher shares: the group's clock, its aggregation, its profiles.

A strategy says how a group's units run (:meth:`Dispatcher.execute`), and the
framework does the rest in one fixed sequence (:func:`run_group`): bring up
what the strategy owns, plan, start the group's clock, execute, stop the clock,
take down what the strategy owns, and sum the group up.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import queue as _queue
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from multiprocessing.process import BaseProcess
from typing import TYPE_CHECKING, Any, ClassVar

from fugue.helpers.compiling import recorded_compile_mode
from fugue.helpers.hardware import GPUMonitor
from fugue.helpers.layout import (
    Budget,
    Layout,
    ProfileBudget,
    plan_units,
    workers_for_concurrency,
)
from fugue.helpers.registries import HOST_KEY, Registries
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.training.trainer import JobSpec, Unit, UnitOptions
from fugue.training.worker import run_unit

if TYPE_CHECKING:
    from fugue.core.workloads import WorkloadStrategy
    from fugue.strategies.catalog import Strategy


def _spec_of(slug: str) -> type[Strategy]:
    """What the strategy under this slug declares about itself.

    A strategy nobody registered is described by the declaration's own
    defaults, so every question about it gets the same answer everywhere.
    """
    from fugue.strategies.catalog import Strategy, get_strategy

    try:
        return get_strategy(slug)
    except ValueError:
        return Strategy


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
    if _spec_of(slug).process_per_job:
        own = sum(vals[: parallel or len(vals)])
    else:
        own = vals[0]
    return own + shared


def _group_energy(
    gpu_group: dict[str, Any], results: list[dict[str, Any]], executor: str
) -> float | None:
    """The group's energy: measured for the whole group, or summed from its jobs.

    Which one is not a guess from an empty dict — it is what the executor
    declares. Jobs that ran *concurrently* each sample the whole device, so
    adding their energies counts the same joules K times; only an executor
    whose jobs run one at a time (``group_gpu_metrics=False``) can be summed.
    SequentialDispatcher built that sum by hand while everyone else read the
    monitor, and here both answers come out of the same place.
    """
    measured = gpu_group.get("energy_j")
    if measured is not None:
        return float(measured)
    if _spec_of(executor).group_gpu_metrics:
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


class GroupClock:
    """The group's wall clock and its device monitor, the window every
    dispatcher measures a group over.

    Built where the dispatcher wants the monitor's view of the device to
    begin (MPS builds it before its server starts, so the server is the
    group's), started just before the first job, stopped once the last one is
    back. :meth:`stop` may be called again (from a ``finally``) and changes
    nothing the second time.
    """

    def __init__(self, gpu_index: int) -> None:
        self.monitor = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        self.T_group = 0.0
        self._t0: float | None = None

    def start(self) -> None:
        """Start sampling the device, then the clock."""
        self.monitor.start()
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        """Stop the clock, then the sampling; returns ``T_group``."""
        if self._t0 is not None:
            self.T_group = time.perf_counter() - self._t0
            self._t0 = None
        self.monitor.stop()
        return self.T_group

    def summary(self) -> dict[str, Any]:
        """The device over the group (see ``GPUMonitor.summary``)."""
        return self.monitor.summary()


class RunContext:
    """What one group's run offers the strategy that executes it.

    Built by :func:`run_group` and handed to :meth:`Dispatcher.start`,
    :meth:`Dispatcher.execute` and :meth:`Dispatcher.stop`. The plan is lazy
    and asked for once: a strategy that has to plan at a particular moment of
    its own setup — after its daemon is up, before its head node starts —
    calls :meth:`plan` in :meth:`Dispatcher.start`; otherwise the framework
    plans right before the clock starts.
    """

    def __init__(
        self,
        dispatcher: Dispatcher,
        jobs: list[JobSpec],
        *,
        gpu_index: int,
        seed: int,
        workload: WorkloadStrategy | None = None,
    ) -> None:
        self.dispatcher = dispatcher
        self.jobs = jobs
        self.gpu_index = gpu_index
        self.seed = seed
        self.workload = workload
        self.group_id = dispatcher.new_group_id()
        self._budget: Budget | None = None
        self._layout: Layout | None = None
        self._recorded: dict[str, Any] = {}

    @property
    def budget(self) -> Budget:
        """What the plan is computed against, read once: the device's free
        memory and the profiles (see :meth:`Dispatcher.budget`)."""
        if self._budget is None:
            self._budget = self.dispatcher.budget(self.gpu_index)
        return self._budget

    def plan(self) -> Layout:
        """The group's :class:`Layout`, planned the first time it is asked for."""
        if self._layout is None:
            self._layout = self.dispatcher.plan(self.jobs, self.budget)
        return self._layout

    @property
    def layout(self) -> Layout:
        """The plan (see :meth:`plan`)."""
        return self.plan()

    @property
    def workers(self) -> int:
        """DataLoader workers per unit, as planned."""
        return self.plan().workers

    def unit_options(self, **overrides: Any) -> UnitOptions:
        """How a unit of this group trains: this group's device, the planned
        workers and, for a strategy whose jobs run one at a time, each job's
        own GPU monitor. ``overrides`` replace any of them."""
        values: dict[str, Any] = {
            "gpu_index": self.gpu_index,
            "num_workers": self.workers,
            "monitor_gpu": not _spec_of(self.dispatcher.slug).group_gpu_metrics,
        }
        values.update(overrides)
        return UnitOptions(**values)

    def here(self, unit: Unit, opts: UnitOptions | None = None) -> list[dict[str, Any]]:
        """Train ``unit`` in this process with the strategy's trainer: its rows."""
        return run_unit(self.dispatcher.slug, unit, opts or self.unit_options())

    def spawn(
        self, units: list[Unit], *, init: Callable[[], None] | None = None
    ) -> list[dict[str, Any]]:
        """Train each unit in a fresh spawned process, ``layout.units`` at a
        time: its rows, one per job.

        A process is launched as soon as one ends, so a straggler holds one
        slot rather than a whole batch. ``init`` runs in each child before it
        trains (it must pickle: a module-level function or a ``partial`` of
        one). Every child is ended before this returns, however it returns.

        Raises:
            RuntimeError: when a job did not come back — its child raised, or
                died without reporting (OOM killer, segfault).
        """
        K = len(units)
        slots = self.layout.units
        opts = self.unit_options()
        # Spawned, so no child inherits this process's CUDA state.
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        results: list[dict[str, Any]] = []
        # The tag is the whole point of the protocol: a child that raised
        # puts ("err", {...}) and one that trained puts ("ok", rows). Both
        # used to be appended to the results unread, and nothing downstream
        # could tell them apart — `Dispatcher.aggregate` sums `total_samples`
        # with a default of 0, so a crashed job contributed nothing to the
        # numerator while the group's wall clock kept the full denominator.
        # The row that came out looked like a slow group rather than a failed
        # one, `run()` still returned 0, and `--resume` counted the cell done.
        failures: list[dict[str, Any]] = []
        all_procs: list[BaseProcess] = []
        running: list[BaseProcess] = []

        def launch() -> None:
            p = ctx.Process(
                target=_spawned_unit,
                args=(self.dispatcher.slug, units[len(all_procs)], opts, init, q),
            )
            p.start()
            all_procs.append(p)
            running.append(p)

        def report(tag: str, payload: Any) -> None:
            if tag == "ok":
                results.extend(payload)
            else:
                failures.append(payload)

        try:
            while len(all_procs) < min(slots, K):
                launch()
            while len(results) + len(failures) < K:
                try:
                    report(*q.get(timeout=1.0))
                    running[:] = [p for p in running if p.is_alive()]
                    if len(all_procs) < K:
                        launch()
                except _queue.Empty:
                    running[:] = [p for p in running if p.is_alive()]
                    if not running:
                        # Every child is gone; drain what they left.
                        while True:
                            try:
                                report(*q.get_nowait())
                            except _queue.Empty:
                                break
                        break
            for p in all_procs:
                p.join(timeout=3)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1)
            gc.collect()
        finally:
            # Before anything the strategy's stop() takes down that they are
            # clients of, and before this process exits, which waits for them
            # without a limit.
            _stop_workers(all_procs)

        # A group that did not finish does not get a group row. Everything
        # derived from one — throughput, energy per sample, the resume
        # bookkeeping — is only meaningful over K completed jobs, and children
        # killed without reporting leave the loop with fewer rows than jobs.
        missing = K - len(results)
        if missing:
            reasons = (
                "; ".join(
                    f"{f.get('job_id', '?')}: {f.get('error', 'died without reporting')}"
                    for f in failures
                )
                or "no worker reported"
            )
            raise RuntimeError(
                f"Group {self.group_id}: {missing} of {K} jobs did not complete "
                f"({reasons})"
            )
        return results

    def record(self, **columns: Any) -> None:
        """Columns of the group row only this strategy knows, as declared in
        its ``records``."""
        self._recorded.update(columns)


def _spawned_unit(
    slug: str,
    unit: Unit,
    opts: UnitOptions,
    init: Callable[[], None] | None,
    out_q: mp.Queue,
) -> None:
    """A child of :meth:`RunContext.spawn`: set up, train, report."""
    try:
        if init is not None:
            init()
        out_q.put(("ok", run_unit(slug, unit, opts)))
    except Exception as e:
        out_q.put(("err", {"job_id": unit.job.job_id, "error": repr(e)}))


def _stop_workers(procs: Sequence[BaseProcess], grace: float = 5.0) -> None:
    """End every worker still alive. None is, when the group finished."""
    alive = [p for p in procs if p.is_alive()]
    for p in alive:
        p.terminate()
    deadline = time.monotonic() + grace
    for p in alive:
        p.join(timeout=max(0.0, deadline - time.monotonic()))
        if p.is_alive():
            p.kill()
            p.join(timeout=grace)


def run_group(
    dispatcher: Dispatcher,
    jobs: list[JobSpec],
    gpu_index: int,
    seed: int,
    *,
    workload: WorkloadStrategy | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The framework's sequence for one group, the same for every strategy.

    The group's clock is built first, so its device monitor sees whatever the
    strategy brings onto the device in :meth:`~Dispatcher.start` as the
    group's (MPS's server). Then: start, the plan if start did not ask for it,
    the clock, :meth:`~Dispatcher.execute`, the clock stops, and
    :meth:`~Dispatcher.stop` runs whatever happened before it. Each job is
    its own unit, seeded ``seed + i``, the same for every strategy.
    """
    run = RunContext(
        dispatcher, jobs, gpu_index=gpu_index, seed=seed, workload=workload
    )
    units = [Unit.of(job, seed + i) for i, job in enumerate(jobs)]
    group = GroupClock(gpu_index)
    try:
        dispatcher.start(run)
        layout = run.plan()
        group.start()
        results = dispatcher.execute(units, run)
    finally:
        try:
            group.stop()
        finally:
            # Even if the clock fails to stop: what start() brought up (a
            # daemon, a compute mode) must not outlive the group.
            dispatcher.stop(run)
    parallel = _spec_of(dispatcher.slug).parallel
    return results, dispatcher.finish(
        jobs,
        results,
        T_group=group.T_group,
        workers=layout.workers,
        units=layout.units if parallel else None,
        gpu_group=group.summary(),
        group_id=run.group_id,
        **run._recorded,
    )


class Dispatcher:
    """A strategy's role in the launching process: how a group's jobs are
    spread (:meth:`plan`), launched (:meth:`dispatch`) and summed up
    (:meth:`finish`). The other role, training, is the strategy's
    :class:`~fugue.training.trainer.Trainer`."""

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

    def budget(self, gpu_index: int) -> Budget:
        """What this machine offers now, at this run's safety fractions, with
        the registry's profiles: the :class:`Budget` a live run plans against."""
        return Budget.measured(
            gpu_index, ram_safety=self._ram_safety, vram_safety=self._vram_safety
        )

    def plan(
        self, jobs: list[JobSpec], budget: Budget, *, verbose: bool = True
    ) -> Layout:
        """The :class:`Layout` this strategy runs ``jobs`` with, on ``budget``.

        Three ways to get there, in order of precedence:

        1. What the user passed (``--max-parallel`` / ``--num-workers``). An
           explicit number always wins — it is the knob for tuning a layout by
           hand on hardware nobody profiled.
        2. The estimate from the measured profile, when it is complete for
           this strategy (:meth:`missing_profile_fields`).
        3. Everything at once. Without a complete profile there is no figure
           to divide by, and inventing one — a constant, or a cost measured
           now — would be worse than admitting it: the run launches all K
           units and either fits or OOMs, which is the signal to lower
           ``--max-parallel`` (or profile the pair).

        The budget is passed, not read here, so ``fugue simulate`` asks the
        strategy itself about a machine or a profile file other than this
        one's. The default is one process per job, each charged its tensors
        plus its process's own VRAM, capped at K, after what the group needs
        once (Ray's head, MPS's server; see :meth:`group_ram_mb`,
        :meth:`group_vram_mb`).
        """
        K = len(jobs)
        if missing := self.profile_gaps(jobs, budget):
            return self.unprofiled_layout(
                K, missing, cpus=budget.hardware.cpus, verbose=verbose
            )
        unit = self.unit_cost(jobs, budget)
        layout = plan_units(
            unit,
            budget.hardware,
            gpu_index=budget.gpu_index,
            max_jobs=K,
            num_workers=self._num_workers,
            verbose=verbose,
        )
        units, workers = self._apply_overrides(
            layout.units, layout.workers, K, verbose=verbose
        )
        return Layout(units, workers)

    def unprofiled_layout(
        self,
        K: int,
        missing: Sequence[str],
        loaders: int = 1,
        *,
        cpus: int | None = None,
        verbose: bool = True,
    ) -> Layout:
        """Path 3: all K units at once (or ``--max-parallel``), with a warning.

        The warning names what is missing, so an incomplete profile reads
        differently from an absent one and says what to re-measure.
        """
        plan = self.unprofiled_plan(K, loaders=loaders, cpus=cpus)
        units = self._capped(K) or plan.units
        workers = self._workers(plan.workers)
        if verbose:
            print(
                f"  [WARN] No complete profile for this workload under {self.slug} "
                f"(missing: {', '.join(missing)}): running {units}/{K} "
                f"units at once with {workers} workers, without a memory check."
            )
        return Layout(units, workers, estimated=False, missing=tuple(missing))

    @classmethod
    def unprofiled_plan(
        cls, K: int, loaders: int = 1, cpus: int | None = None
    ) -> Layout:
        """What path 3 gives: every unit, workers from the CPU term.

        One process per job: K units, each feeding one loader. The unified
        model overrides it — its K sub-models are one process.
        """
        return Layout(K, workers_for_concurrency(K, cpus=cpus), estimated=False)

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

    def _apply_overrides(
        self, units: int, workers: int, K: int, *, verbose: bool = True
    ) -> tuple[int, int]:
        """Let explicit CLI numbers win over an estimate, saying so when they do."""
        cap = self._capped(K)
        if cap is not None and cap != units:
            if verbose:
                print(f"  [INFO] --max-parallel={self._max_parallel} overrides {units}")
            units = cap
        if self._num_workers is not None and self._num_workers != workers:
            if verbose:
                print(f"  [INFO] --num-workers={self._num_workers} overrides {workers}")
            workers = self._num_workers
        return units, workers

    def start(self, run: RunContext) -> None:
        """Bring up what this strategy owns before the group's clock starts: a
        daemon, a head node. Nothing by default. Call ``run.plan()`` here to
        plan at a particular moment of the setup."""

    def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
        """How this strategy runs the group's units: one row per job.

        The only step a strategy has to write. The framework wraps it in the
        group's clock and device monitor, and sums its rows up (see
        :func:`run_group`).
        """
        raise NotImplementedError(
            f"{type(self).__name__} defines neither execute() nor dispatch()"
        )

    def stop(self, run: RunContext) -> None:
        """Take down what :meth:`start` brought up. Nothing by default; called
        whatever happened before it, once the clock has stopped."""

    def dispatch(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        *,
        workload: WorkloadStrategy | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Train a group's jobs the way this strategy spreads them.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility
            workload: The workload the jobs come from, for a strategy whose
                dispatch depends on it (Ray schedules the trials of a search
                apart). Passed, not stamped on the dispatcher beforehand.

        Returns:
            Tuple of (results list, group_metrics dict)

        The framework's sequence (:func:`run_group`) around :meth:`execute`.
        A strategy not yet written as ``execute`` overrides this whole.
        """
        return run_group(self, jobs, gpu_index, seed, workload=workload)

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
        return self.aggregate(
            results,
            T_group=T_group,
            K=len(jobs) if K is None else K,
            gpu_group=gpu_group or {},
            units=units,
            workers=workers,
            group_id=group_id or self.new_group_id(),
            compile=jobs[0].compile if jobs else False,
            compile_mode=(
                recorded_compile_mode(jobs[0].compile, jobs[0].compile_mode)
                if jobs
                else ""
            ),
            drop_last=jobs[0].drop_last if jobs else "",
            **recorded,
        )

    def aggregate(
        self,
        results: list[dict[str, Any]],
        *,
        T_group: float,
        K: int,
        gpu_group: dict[str, Any],
        units: int | None,
        workers: int,
        group_id: str,
        compile: bool = False,
        compile_mode: str = "",
        drop_last: bool | str = "",
        **recorded: Any,
    ) -> dict[str, Any]:
        """The group row, from the rows its jobs returned.

        The shared default every built-in uses: throughput over the group's
        wall clock, energy and steady memory as the strategy's declaration says
        they combine (``group_gpu_metrics``, ``process_per_job``). A strategy
        whose jobs combine differently overrides this, and nothing else.

        ``recorded`` carries whatever the strategy declares in ``records`` —
        Ray's scheduler, the unified model's feature signature. It used to take
        ``scheduler`` by name, so the shared builder knew a concept only one
        strategy has, and a second one with a column of its own had to assign
        it onto the returned dict afterwards.
        """
        executor = self.slug
        declared = set(_spec_of(executor).records)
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
                units,
                gpu_group.get("device_processes"),
            ),
            "K": K,
            "executor": executor,
            "compile": compile,
            "compile_mode": compile_mode,
            "drop_last": drop_last,
            "max_parallel": units,
            "num_workers": workers,
            **recorded,
        }

    # ── What a profiled pair costs this executor ─────────────────────────────
    # The same measured pair costs different host RAM depending on who runs it:
    # a Ray actor carries more than an MPS client. Each executor answers for
    # itself, so the layout simulator can ask any of them — it used to branch on
    # the slug and reach into these as private statics, which meant a plugin
    # executor could not be simulated at all.

    #: The slug this instance was built for, stamped by ``build_dispatcher``.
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
        from fugue.strategies.catalog import slug_for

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
        )

    @classmethod
    def profile_gaps(cls, jobs: list[JobSpec], budget: Budget) -> list[str]:
        """What the profile lacks for this strategy to plan ``jobs``: empty
        when :meth:`unit_cost` can be asked."""
        return cls.missing_profile_fields(
            budget.profiles_for(jobs),
            budget.host_section(),
            bool(jobs and jobs[0].compile),
        )

    @classmethod
    def unit_cost(cls, jobs: list[JobSpec], budget: Budget) -> ProfileBudget:
        """What one unit of the group costs. Ask :meth:`profile_gaps` first:
        a gap here is a KeyError, not a guess."""
        compiled = bool(jobs and jobs[0].compile)
        profiles = budget.profiles_for(jobs)
        host = budget.host_section()
        return cls.budget_from_profiles(
            [p for p in profiles.values() if p is not None], host, compiled=compiled
        )

    @staticmethod
    def _is_heterogeneous(jobs: list[JobSpec]) -> bool:
        """True when jobs span more than one (model, dataset) — i.e. multi_model."""
        return len({Registries.pair_key(j.model, j.dataset) for j in jobs}) > 1
