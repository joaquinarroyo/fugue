"""The unified model: a group's sub-models trained stacked, in one process
and one CUDA context.

Laid out like every strategy file: 1. the dispatcher, 2. the trainer, 3. the
transport (here only the precompile helpers), 4. the strategy's own pieces, in
the order of the trainer's steps.

Jobs are grouped into buckets by homogeneity key ``(dataset, model,
batch_size, task, amp, optimizer)``; each bucket owns one ``MultiModel``,
assembled by :func:`build_bucket_model`, and one fused optimizer
(``helpers.stacked_optim``). Within a bucket, when all jobs share the same
data split (ensemble, same-split HPO), one DataLoader is shared across all
sub-models so each step feeds one ``(B, …)`` tensor instead of a stacked
``(K, B, …)`` one. Buckets take turns one epoch at a time (see
:class:`UnifiedModelDispatcher`). Datasets are loaded once per unique name and
shared across all buckets that reference the same dataset.

Performance levers (fused/foreach optimizers, vectorised loss, the template
rules in :data:`TEMPLATE_RULES`) are this strategy's own. The
``torch.compile`` mode is not one of them: it comes from
``JobSpec.compile_mode``, the same for every strategy.
"""

from __future__ import annotations

import dataclasses
import gc
import math
import os
import subprocess
import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import (  # type: ignore[attr-defined]
    functional_call,
    stack_module_state,
    vmap,
)
from torch.utils.data import DataLoader

from fugue.core.options import Features, RunOptions
from fugue.helpers.hardware import HardwareInfo
from fugue.helpers.layout import Budget, Layout, plan_units, workers_for_concurrency
from fugue.helpers.registries import DatasetBundle, Registries
from fugue.helpers.registry import Registry
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.helpers.splitting import Splitter
from fugue.helpers.stacked_optim import _SlicedStacked, build_bucket_optimizer
from fugue.helpers.tasks import get_task
from fugue.helpers.utils import Utils
from fugue.strategies.base import Dispatcher, GroupClock
from fugue.training.callbacks import ClockCallback
from fugue.training.trainer import (
    CachingTrainer,
    JobSpec,
    Loaders,
    Unit,
    UnitOptions,
    UnitState,
    eval_context,
    evaluate_model,
    job_result,
    make_dataloaders,
    make_eval_loader,
    make_scaler,
    trained_samples,
)
from fugue.training.worker import bootstrap

if TYPE_CHECKING:
    from fugue.core.workloads import WorkloadStrategy
    from fugue.helpers.tasks import StackedTaskOps


# ── 1. Dispatcher ────────────────────────────────────────────────────────────


class UnifiedModelDispatcher(Dispatcher):
    """Trains a group's sub-models in a single process and CUDA context.

    All workload types (ensemble, CV, HPO, multi-model) go through
    ``UnifiedModelTrainer``.  Jobs are bucketed by homogeneity key; within each
    bucket ``_BucketState`` automatically uses a single shared DataLoader when
    all jobs share the same split (ensemble, same-split HPO), and K separate
    DataLoaders otherwise (CV folds).

    When the combined VRAM of all buckets would exceed the free VRAM, buckets
    are run sequentially — same pooling pattern as ``MPSDispatcher`` when
    ``eff_parallel < K``.
    """

    def __init__(
        self,
        features=None,
        *,
        max_parallel=None,
        num_workers=None,
        vram_safety: float = DEFAULT_SAFETY,
        ram_safety: float = DEFAULT_SAFETY,
    ):
        """Args:
        features: The run's switches (``vf``, ``s``, ``fl``, see the catalog
            entry), as :meth:`Strategy.effective` settled them. Defaults to
            every extension on.
        max_parallel: Sub-models trained together; the rest wait their turn.
        num_workers: DataLoader workers per loader (the unit MPS and Ray
            count per job); overrides the estimate.
        vram_safety, ram_safety: Fractions of free VRAM / RAM the estimate
            and the fit check may fill.
        """
        super().__init__(
            max_parallel=max_parallel,
            num_workers=num_workers,
            vram_safety=vram_safety,
            ram_safety=ram_safety,
        )
        self._features: Features = features or _all_on()

    def plan(
        self, jobs: list[JobSpec], budget: Budget, *, verbose: bool = True
    ) -> Layout:
        """One process holding the K sub-models, or as many as fit.

        How many DataLoaders they need and how they fall into buckets is read
        off ``jobs`` (:func:`_loaders_in`, :func:`group_by_homogeneity`), the
        same as :meth:`dispatch` reads it; ``workers`` comes back per loader.
        When the buckets do not fit together, ``units`` is the largest group
        :func:`split_to_fit` leaves, which is what :meth:`dispatch` records.

        The inherited default charges each unit a full subprocess: it asks how
        many *processes* fit, and answers with a concurrency below K. That is
        the right model for MPS and for Ray, and the wrong one here — there is
        one process, it holds every sub-model in the bucket, and the memory it
        needs is the sum of their tensors plus one process's own VRAM (charged
        once for the group, not per sub-model) against a single copy of the
        host RAM.
        """
        K = len(jobs)
        loaders = max(1, _loaders_in(jobs))
        if missing := self.profile_gaps(jobs, budget):
            return self.unprofiled_layout(
                K, missing, loaders=loaders, cpus=budget.hardware.cpus, verbose=verbose
            )
        unit = self.unit_cost(jobs, budget)
        sizes = split_to_fit(
            [[unit.vram_mb] * len(b) for b in group_by_homogeneity(jobs)],
            process_vram_mb=unit.process_vram_mb,
            free_vram_mb=budget.hardware.vram_mb,
            safety=budget.hardware.vram_safety,
        )
        together = K
        if sizes is not None:
            together = max(sizes)
            # A loader per sub-model (CV folds) or one shared by the bucket.
            loaders = together if loaders >= K else 1
        layout = plan_units(
            unit,
            budget.hardware,
            gpu_index=budget.gpu_index,
            max_jobs=1,
            num_workers=None,
            verbose=verbose,
            vram_mb=unit.vram_mb * together,
            loaders=loaders,
        )
        # `units` is the concurrency the caller reads. One process, but the
        # unit this strategy is measured in is the sub-model it holds.
        return Layout(self._capped(K) or together, self._workers(layout.workers))

    @classmethod
    def unprofiled_plan(
        cls, K: int, loaders: int = 1, cpus: int | None = None
    ) -> Layout:
        """All K sub-models in one process: the CPU term is for one unit."""
        return Layout(
            K, workers_for_concurrency(1, loaders, cpus=cpus), estimated=False
        )

    def _process_workers(self, sub: list[JobSpec], budget: Budget, loaders: int) -> int:
        """Workers per loader for one process training ``sub`` together.

        Its VRAM is the sum of the sub-models' tensors plus one process's own
        VRAM; its RAM, the heaviest pair's. Only called on a complete profile.
        """
        unit = self.unit_cost(sub, budget)  # complete: checked by the caller
        layout = plan_units(
            unit,
            budget.hardware,
            gpu_index=budget.gpu_index,
            max_jobs=1,
            num_workers=None,
            verbose=True,
            vram_mb=_tensor_vram(sub),
            loaders=loaders,
        )
        return self._workers(layout.workers)

    def dispatch(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        *,
        workload: WorkloadStrategy | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs by dispatching to the ensemble or per-model path
        depending on the workload type recorded in the registry.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        if not jobs:
            raise ValueError("No jobs to execute")

        # The batched kernels below have a branch per task and, until this
        # check existed, a final ``else`` that treated anything unrecognised as
        # classification: a task nobody vectorised was not refused, it was
        # scored with argmax against a cross-entropy loss. Ask up front.
        for job in jobs:
            if not get_task(job.task).vectorised:
                raise ValueError(
                    f"task {job.task!r} has no vectorised implementation, so the "
                    f"unified model cannot batch it. Run {job.job_id} under "
                    f"another executor."
                )

        K_total = len(jobs)

        # Build the execution plan: list of (sub_jobs, num_workers, trainer).
        # _BucketState detects shared-split buckets (ensemble, same-split HPO)
        # and uses a single DataLoader automatically.
        plan: list[tuple[list[JobSpec], int, Any]] = []

        buckets = group_by_homogeneity(jobs)
        sizes = [len(b) for b in buckets]
        print(f"  [unified_model] {K_total} jobs → {len(buckets)} bucket(s) {sizes}")

        # Without a complete profile there is no VRAM total to compare against
        # the card, so the fit check below cannot run. Train the lot in one go
        # — or in chunks of --max-parallel, which is the knob for walking the
        # chunk size down until it fits instead of measuring first.
        budget = self.budget(gpu_index)
        if missing := self.profile_gaps(jobs, budget):
            chunk = self._max_parallel or K_total
            workers = self._workers(
                self.unprofiled_plan(K_total, loaders=_loaders_in(jobs)).workers
            )
            print(
                f"  [WARN] No complete profile for this workload under "
                f"{self.slug} (missing: {', '.join(missing)}): training "
                f"{min(chunk, K_total)}/{K_total} sub-models at once, "
                f"without a memory check."
            )
            for i in range(0, K_total, chunk):
                plan.append((jobs[i : i + chunk], workers, UnifiedModelTrainer))
            return self._execute_subgrouped(jobs, gpu_index, seed, plan)

        if self._max_parallel is not None:
            # Profiles exist, so each chunk still gets its worker count from the
            # measured numbers; only how many sub-models share a process is
            # overridden. Chunking by job index cuts across buckets, which is
            # harmless: the trainer re-buckets whatever it is handed.
            chunk = self._max_parallel
            print(f"  [unified_model] --max-parallel={chunk}: chunking {K_total} jobs")
            for i in range(0, K_total, chunk):
                sub = jobs[i : i + chunk]
                workers = self._process_workers(sub, budget, _loaders_in(sub))
                plan.append((sub, workers, UnifiedModelTrainer))
            return self._execute_subgrouped(jobs, gpu_index, seed, plan)

        # One process for every bucket if they fit, the tensors of all K
        # sub-models plus that process's own VRAM once; in parts if not.
        whole = self.unit_cost(jobs, budget)  # complete: checked above
        total_vram = _tensor_vram(jobs) + whole.process_vram_mb
        free_vram = budget.hardware.vram_mb
        group_sizes = split_to_fit(
            [[_tensor_vram([j]) for j in b] for b in buckets],
            process_vram_mb=whole.process_vram_mb,
            free_vram_mb=free_vram,
            safety=budget.hardware.vram_safety,
        )
        if free_vram is None:
            # Together, as any group whose memory nobody can check.
            print(
                f"  [WARN] free VRAM on GPU {gpu_index} cannot be read: training "
                f"all {K_total} sub-models at once without checking that the "
                f"{total_vram:.0f} MB they need fit."
            )
        if group_sizes is None:
            workers = self._process_workers(jobs, budget, _loaders_in(jobs))
            plan.append((jobs, workers, UnifiedModelTrainer))
        else:
            print(
                f"  [unified_model] all buckets need {total_vram:.0f} MB "
                f"and {free_vram:.0f} MB are free — training the buckets one "
                f"after another, in groups of at most {group_sizes}"
            )
            for b, size in zip(buckets, group_sizes, strict=True):
                for i in range(0, len(b), size):
                    part = b[i : i + size]
                    workers = self._process_workers(part, budget, loader_count(part))
                    plan.append((part, workers, UnifiedModelTrainer))

        return self._execute_subgrouped(jobs, gpu_index, seed, plan)

    def _execute_subgrouped(
        self,
        all_jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        plan: list[tuple[list[JobSpec], int, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run each (bucket, num_workers, trainer class) tuple in ``plan``
        sequentially and aggregate group metrics.

        Each tuple represents one structurally-coherent group of sub-models.
        Buckets share the single GPUMonitor and the single CUDA context — only
        the model/loader/optimizer state is reset between buckets.
        """
        group_id = self.new_group_id()
        K_total = len(all_jobs)

        group = GroupClock(gpu_index)
        group.start()

        # Bucketing reorders jobs, so a sequential seed_offset would assign
        # job j_2 a seed of seed+0 inside its bucket instead of seed+2 like
        # mp/ray do. Map each job back to its original index for reproducible
        # cross-executor comparisons.
        original_idx = {id(j): i for i, j in enumerate(all_jobs)}

        # Normalised once against --compile (the bucket cannot run streams
        # under CUDA Graph capture): the trainers run these and the column
        # records them, so what is recorded is what ran.
        features = _as_run(self._features, bool(all_jobs[0].compile))

        results: list[dict[str, Any]] = []
        try:
            for part, nw, trainer_cls in plan:
                seed_of = {id(j): seed + original_idx[id(j)] for j in part}
                # The part's units: one per bucket of homogeneous jobs.
                units = [
                    Unit(tuple(b), tuple(seed_of[id(j)] for j in b))
                    for b in group_by_homogeneity(part)
                ]
                trainer = trainer_cls(
                    UnitOptions(gpu_index=gpu_index, num_workers=nw),
                    features=features,
                )
                results.extend(
                    train_together(trainer, units, first_seed=seed_of[id(part[0])])
                )
                gc.collect()
        finally:
            T_group = group.stop()
        gpu_group = group.summary()

        # Group-level metrics report the largest bucket as max_parallel
        # (peak co-resident sub-models) and the workers used for it.
        biggest = max(plan, key=lambda p: len(p[0]))
        K_eff = len(biggest[0])
        num_workers = biggest[1]

        return results, self.finish(
            all_jobs,
            results,
            group_id=group_id,
            T_group=T_group,
            units=K_eff,
            workers=num_workers,
            gpu_group=gpu_group,
            # Sub-models, not jobs: a bucket trains several at once.
            K=K_total,
            # Which extensions were on, so a later read can compare full
            # against baseline against one-feature runs without the flags that
            # produced them. Declared in this executor's spec as ``records``;
            # it used to be assigned onto the dict afterwards, which is a
            # mechanism no other executor could reach.
            features=features.csv(),
        )


def train_together(
    trainer: UnifiedModelTrainer, units: list[Unit], *, first_seed: int
) -> list[dict[str, Any]]:
    """Train ``units`` in this process, under one clock: set each up, drive
    their epochs, evaluate them. Returns their rows, one per job.

    The epochs are the dispatcher's to schedule, through the trainer's
    :meth:`~UnifiedModelTrainer.setup` and
    :meth:`~UnifiedModelTrainer.train_epoch`. With more than one unit, the
    paper's per-epoch round-robin: bucket 1 runs one epoch, bucket 2 runs one
    epoch, …, then loop until every bucket has consumed its epoch budget.
    Within a unit all K sub-models advance together (the unit of
    homogeneity-fusion is the bucket).

    ``first_seed`` is the seed of the part's first job: the global RNG is left
    on it once every unit is built, as training a single bucket leaves it.
    """
    # Every dataset first, each once (the trainer keeps them), then the units.
    for unit in units:
        trainer.load_data(unit)
    alone = len(units) == 1
    states = [_bucket(trainer.setup(unit, alone=alone)) for unit in units]
    Utils.set_seed(first_seed)
    _drive(trainer, states)
    return trainer.finish(states)


def _drive(trainer: UnifiedModelTrainer, states: list[_BucketState]) -> None:
    """Every epoch of ``states``, the trainer's measurements running.

    The units share one clock and one memory window, fired through the same
    hooks as :meth:`Trainer.train_epochs` fires them for one job (see
    ``training.callbacks``). The hooks get the first unit's state: the
    unified model's trainer carries only the two measurements, which read
    the device, not the state.
    """
    first = states[0]
    trainer.fire("on_train_begin", first)
    for s in states:
        s.clock = trainer.clock
    if first.lockstep_run:
        epochs = first.jobs[0].epochs
        trainer.fire_clock_start(first)
        for epoch in range(epochs):
            trainer.train_epoch(first)
            if epoch == 0:
                trainer.fire("on_warm", first)
        trainer.fire_clock_stop(first, epochs - 1)
        return

    trainer.fire_clock_start(first)
    helpers: dict[int, subprocess.Popen[bytes]] = {}
    try:
        _launch_precompiles(states, helpers)
        warm = False
        while any(not s.fully_done() for s in states):
            for i, s in enumerate(states):
                if s.fully_done():
                    continue
                _await_precompile(helpers, i)
                trainer.train_epoch(s)
            # Every bucket past its first epoch: the steady window opens.
            if not warm:
                warm = True
                trainer.fire("on_warm", first)
    finally:
        _stop_precompiles(helpers)
    # All bucket ambient streams may still hold pending kernels; the clock
    # synchronises them, which eval also needs before it reads weights. The
    # window is blank when any member trained a single epoch.
    trainer.fire_clock_stop(first, min(j.epochs for s in states for j in s.jobs) - 1)


# ── 2. Trainer ───────────────────────────────────────────────────────────────


def _as_run(features: Features | None, compiled: bool) -> Features:
    """``features`` as a run that does or does not compile uses them: the
    catalog's one normalisation, so what is recorded is what ran."""
    from fugue.strategies.catalog import UnifiedModel

    requested = features.as_dict() if features is not None else {}
    return UnifiedModel.effective(RunOptions(compile=compiled, features=requested))


def _all_on() -> Features:
    """Every extension on: the default when nobody chose."""
    return _as_run(None, compiled=False)


class _BucketState(UnitState):
    """A unit set up: one bucket's runtime state.

    Each bucket owns its own ``MultiModel`` (because batch shapes differ
    across buckets — that is precisely why they got split).  Iteration,
    epoch counters and finish times are kept here so the outer loop can
    advance buckets independently and check their progress.

    Only state and the per-epoch questions: :class:`BucketBuilder` assembles
    it, one named step at a time.
    """

    #: Set by ``UnifiedModelTrainer.setup``: whether this is the only bucket
    #: its process trains, and whether it takes the lockstep fast path.
    single_bucket: bool = True
    lockstep_run: bool = False
    #: Epochs the lockstep path has run, for its progress line.
    lockstep_epoch: int = 0
    #: The trainer's clock, which a member that finishes early reads its
    #: finish time from. Set when the epochs start (see ``_drive``).
    clock: ClockCallback

    features: Features
    fused_loss: bool
    lockstep_path: bool
    ops: StackedTaskOps
    shared_loader: bool
    loaders: list[DataLoader]
    val_loaders: list[DataLoader]
    train_evals: list[Any]
    eval_workers: int
    sizes: list[int]
    multi: MultiModel
    opt_fused: torch.optim.Optimizer
    scaler: torch.amp.GradScaler | None
    precompile_spec: dict[str, Any] | None
    ambient_stream: torch.cuda.Stream | None
    iters: list[Any]
    epochs_done: list[int]
    finish_times: list[float | None]
    epoch_mask: torch.Tensor
    active_count: int
    jobs: list[JobSpec]
    seeds: list[int]
    device_type: str
    grad_clip: float | None
    n_classes: int
    in_shape: tuple[int, ...]
    max_epochs: list[int]
    amp_steps: int
    diverged: dict[int, list[tuple[torch.Tensor, torch.Tensor]]]
    out_at: dict[int, int]  # the step a diverged member was taken out on
    watch_left: int
    overflows: list[int]

    def fully_done(self) -> bool:
        return self.active_count == 0

    @property
    def can_run_lockstep(self) -> bool:
        """True when this bucket can use the simple for-epoch/for-batch loop:
        one shared DataLoader and all sub-models with the same epoch budget."""
        return self.shared_loader and len(set(self.max_epochs)) == 1


class BucketBuilder:
    """Assembles one bucket's :class:`_BucketState`, in the trainer's step
    order: loaders, models, optimizer, compile, template, then what the
    dispatcher needs to advance it and the checks on the finished bucket.

    Each step is a method so the order is readable in :meth:`build` and a
    step can be changed alone. The steps themselves are the trainer's
    (``build_loaders``, ``build_models``, ``build_optimizer``, ``compile``);
    the precompile helper (:func:`_precompile_main`) assembles its model
    through the same :func:`build_bucket_model` and :func:`settle_template`,
    so both trace one graph.

    ``lockstep_path=True`` skips bucket-dispatcher state that the fast path
    never reads (epoch_mask, iters, ambient_stream, finish_times, active_count,
    epochs_done).  Set once the trainer knows the bucket will go through the
    lockstep epochs.
    """

    def __init__(
        self,
        trainer: UnifiedModelTrainer,
        unit: Unit,
        data: DatasetBundle,
        *,
        lockstep_path: bool = False,
    ) -> None:
        self.trainer = trainer
        self.unit = unit
        self.jobs = list(unit.jobs)
        self.seeds = list(unit.seeds)
        self.data = data
        self.lockstep_path = lockstep_path
        self.state = _BucketState()

    def build(self) -> _BucketState:
        self.prepare()
        self.loaders()
        self.models()
        self.optimizer()
        self.compile()
        self.template()
        self.dispatch_state()
        self.finish()
        return self.state

    def prepare(self) -> None:
        s, ref, features = self.state, self.jobs[0], self.trainer.features
        s.features = features
        # Read once: the step loop branches on it inside the clock.
        s.fused_loss = features.enabled("fl")
        s.lockstep_path = self.lockstep_path
        # The task's batched kernels, resolved here rather than per step: a
        # bucket trains one task for its whole life, and this loop is the
        # measurement. StackedTaskOps is a frozen dataclass of module-level
        # functions, so holding it keeps nothing else alive.
        s.ops = _stacked_ops(ref.task)

    def loaders(self) -> None:
        s = self.state
        # Shared-loader: when all jobs split the same dataset slice, one
        # DataLoader suffices — saves K× input GPU memory and K prefetch
        # queues.  Applies to ensemble (identical fold) and HPO trials that
        # vary only hyperparameters, not data splits.
        # Asked of the spec rather than compared field by field: a workload
        # mints a distinct split_id per job as an identifier, so K HPO trials
        # over one partition carry K unequal specs and `==` said they differed.
        s.shared_loader = loader_count(self.jobs) == 1
        loaders = self.trainer.build_loaders(self.unit, self.data)
        s.loaders, s.val_loaders = loaders.train, loaders.val
        s.train_evals, s.sizes = loaders.train_eval, loaders.sizes
        # The training samples through the test-time transforms, per job, for
        # the training metrics (see Splitter.resolve); and what their loaders
        # are built with, the same as the training ones.
        s.eval_workers = self.trainer.num_workers

    def models(self) -> None:
        s, ref = self.state, self.jobs[0]
        s.multi = _multi(self.trainer.build_models(self.unit, self.data))
        print(
            f"  [unified_model/bucket] {ref.exp_id} K={len(self.jobs)} "
            f"compile={ref.compile} device={self.trainer.device.type} "
            f"use_streams={s.multi.use_streams} features={s.features.csv()}",
            flush=True,
        )

    def optimizer(self) -> None:
        s = self.state
        s.opt_fused, s.scaler, _ = self.trainer.build_optimizer(
            self.unit,
            s.multi,
            steps=[j.epochs * len(tl) for j, tl in zip(self.jobs, s.loaders)],
        )

    def compile(self) -> None:
        # After the optimizer is wired: parameters stay valid because
        # ``torch.compile`` only rewrites the dispatch path, not the params.
        s, ref, data = self.state, self.jobs[0], self.data
        s.multi = _multi(self.trainer.compile(self.unit, s.multi, data))
        # What a helper process needs to compile the same forward ahead of
        # this bucket's turn (see _launch_precompiles).
        s.precompile_spec = (
            _precompile_spec(
                s.multi,
                ref,
                s.multi._compiled_target,
                s.multi._force_layout,
                data.n_classes,
                data.in_shape,
                len(self.jobs),
                self.trainer.device,
                data.train,
            )
            # The helper process warms a GPU's compile cache.
            if s.multi._compiled and self.trainer.device.type == "cuda"
            else None
        )

    def template(self) -> None:
        # After compile, which traced the layout probe on the template.
        rules = settle_template(self.state.multi)
        if rules:
            print(f"  [unified_model/template] {', '.join(rules)}", flush=True)

    def dispatch_state(self) -> None:
        """What the bucket dispatcher reads to advance this bucket.

        Skipped when the fast lockstep path will run: no inter-bucket overlap
        (1 bucket → ambient stream unused), no iterator reset bookkeeping, no
        per-sub-model finish tracking, no epoch_mask alloc on CUDA.
        """
        s, K, device = self.state, len(self.jobs), self.trainer.device
        s.finish_times = [None] * K
        s.active_count = K
        if self.lockstep_path:
            s.ambient_stream = None
            s.iters = []
            s.epochs_done = []
            # epoch_mask is never read on the lockstep path; allocate a tiny
            # placeholder so the attribute exists with a consistent type.
            s.epoch_mask = torch.empty(0)
            return
        # Per-bucket "ambient" stream: forward+loss+backward+step queue here so
        # different buckets do not implicitly synchronise via the default
        # stream. Without this, two buckets' kernels serialise on launch even
        # when they could run concurrently on idle SMs.  Disabled when
        # compiling (the streams flag is off then): with multiple buckets each
        # holding its own captured CUDA Graph, replays on parallel ambient
        # streams race on the CUDAGraph trees manager's internal state.  Also
        # gated by the streams ablation flag: without per-sub-model streams
        # there is no overlap to preserve across buckets either.
        s.ambient_stream = (
            torch.cuda.Stream(device=device)
            if (device.type == "cuda" and s.features.enabled("s"))
            else None
        )
        # Created on the first step, inside the training clock, as the
        # standard loop does: iter() is what forks the DataLoader workers
        # and starts prefetching, and doing it here charged that to setup.
        s.iters = []
        s.epochs_done = [0] * K
        # Per-sub-model loss-mask: 1.0 while training, 0.0 once the
        # sub-model exhausts its epoch budget.  Combined with lr=0 freeze
        # on the corresponding param_group, finished sub-models keep
        # producing batches without their weights moving.
        s.epoch_mask = torch.ones(K, device=device)

    def finish(self) -> None:
        """The jobs as they ran, and the checks on the assembled bucket."""
        s, jobs = self.state, self.jobs
        if not s.shared_loader and not all(j.drop_last for j in jobs):
            # The stacked path dropped the tail anyway (see above): the rows
            # say what ran, not what was asked for.
            print(
                "  [unified] members with their own partitions are stacked: "
                "the short last batch is dropped despite --keep-last-batch",
                flush=True,
            )
            jobs = [dataclasses.replace(j, drop_last=True) for j in jobs]
        s.jobs = jobs
        s.seeds = self.seeds
        s.unit = Unit(tuple(jobs), tuple(self.seeds))
        s.device_type = self.trainer.device_type
        # See _amp_step. Steps taken under AMP; the sub-models taken out of it,
        # each parameter with the value it is held at; and, while the scale is
        # lost, the steps left to look and each sub-model's overflows so far.
        s.amp_steps = 0
        s.diverged = {}
        s.out_at = {}
        s.watch_left = 0
        s.overflows = [0] * len(jobs)
        clips = {j.grad_clip for j in jobs}
        if len(clips) > 1:
            raise ValueError(
                f"one bucket mixes grad_clip values {sorted(clips, key=str)}"
            )
        s.grad_clip = clips.pop()
        if s.grad_clip is not None and s.multi._use_vmap:
            # A norm over the stacked parameters would couple the sub-models:
            # clipping has to be per member, which the vmap path does not do.
            raise NotImplementedError(
                "grad_clip with vectorised sub-models (K > 1 under vmap) is not supported"
            )
        # Stored for eval materialisation of vmap sub-models.
        _, _, s.n_classes, s.in_shape = self.data
        s.max_epochs = [j.epochs for j in jobs]
        # Every member finishing on the same step means none ever trains on
        # after its own budget, so the BatchNorm gate never closes and can be
        # left out. Steps, not epochs: K folds with equal epochs but loaders of
        # different lengths still finish apart.
        steps = {e * len(tl) for e, tl in zip(s.max_epochs, s.loaders)}
        if (
            len(steps) > 1
            and s.multi._use_vmap
            and not isinstance(s.opt_fused, _SlicedStacked)
        ):
            raise ValueError(
                "these jobs finish at different steps, so each has to be frozen on "
                f"its own, and {type(s.opt_fused).__name__} cannot: build_stacked "
                "has to return a _SlicedStacked optimizer"
            )
        s.multi.set_stat_gating(len(steps) > 1)
        if s.precompile_spec is not None:
            # The gates are inputs of the traced graph only when on.
            s.precompile_spec["stat_gating"] = s.multi._stat_gating


class UnifiedModelTrainer(CachingTrainer):
    """Trains a group's sub-models stacked, in one process and one CUDA context.

    Jobs are grouped into buckets by homogeneity; each bucket owns its own
    ``MultiModel`` (K=1 for structurally unique jobs). :meth:`setup` builds
    them, through the steps below, and :class:`UnifiedModelDispatcher` drives
    the epochs: with more than one bucket, the paper's per-epoch round-robin
    — bucket 1 runs a whole epoch, then bucket 2, and so on — so buckets run
    one after the other and each compiles, lazily, on its first step. Eager,
    each bucket queues its work on its own ambient CUDA stream, which only
    lets the tail of one epoch overlap the head of the next; compiled, the
    ambient streams are off (CUDA graph replays on parallel streams race) and
    everything runs on the default stream.

    Why fast within each bucket:
    * One Python dispatch per step instead of K (sub-models share one
      ``forward_per_sub`` call).
    * One vectorised loss kernel and one fused optimizer step per training
      iteration, regardless of K (the task's ``fused_loss`` and
      ``build_bucket_optimizer``).
    * When ``ref.compile`` is on: ``torch.compile(mode=ref.compile_mode)``.
      Under ``reduce-overhead`` it captures the per-step kernel sequence into
      a CUDA Graph, replacing per-launch CPU dispatch with graph replay.
      Per-sub-model side streams are dropped (incompatible with cudagraphs
      capture; see ``MultiModel`` docstring) — kernel parallelism comes from
      graph replay throughput, not stream interleaving.
    * When ``ref.compile`` is off: per-sub-model side streams inside
      ``MultiModel`` keep the eager kernel-overlap path active.

    Every step is overridden, with the base signatures: a unit here is a
    bucket of K jobs that only make sense together -- one ``MultiModel`` over
    all of them, one optimizer over its stacked parameters, loaders shared
    when the members cut the data the same way -- and each step answers for
    the whole bucket. A unit of one job is a bucket of one, so the trainer
    takes every unit the base one takes.
    """

    reasons = {
        "load_data": (
            "each dataset is loaded once and shared by every bucket that "
            "reads it: the unified model's memory advantage over MPS and Ray"
        ),
        "build_models": "a bucket's K members are stacked into one MultiModel",
        "compile": (
            "the bucket's forward is compiled once, as the bucket runs it "
            "(forward or forward_per_sub), with the layout one member gets alone"
        ),
        "build_loaders": (
            "members that cut the data the same way share one loader; members "
            "with their own partition get one each and always drop the short "
            "last batch, so their batches stack"
        ),
        "build_optimizer": "one fused optimizer over the bucket's parameters",
        "train_epoch": (
            "one step trains every member: a vectorised loss, one backward, "
            "one optimizer step"
        ),
        "evaluate": "members that share a loader are scored in one pass",
    }

    def __init__(
        self,
        opts: UnitOptions,
        features: Features | None = None,
    ) -> None:
        super().__init__(opts)
        self.features = features or _all_on()

    # ── Steps ────────────────────────────────────────────────────────────────

    def build_loaders(self, unit: Unit, data: DatasetBundle) -> Loaders:
        """One entry per member: shared when the members cut the data the
        same way (:func:`loader_count`), one each otherwise.

        Workers per loader, whichever kind: the layout was planned for
        ``loader_count(jobs)`` loaders (see UnifiedModelDispatcher), so each
        one gets the per-loader count it was planned with — the same unit as
        an MPS or Ray job, which feeds one loader of its own.
        """
        jobs, seeds = unit.jobs, unit.seeds
        ref, n = jobs[0], len(jobs)
        device, workers = self.device, self.num_workers
        if loader_count(list(jobs)) == 1:
            Utils.set_seed(seeds[0])
            tr, va, tr_eval = Splitter.resolve(data.train, data.test, ref.split)
            tl, vl = make_dataloaders(
                tr,
                va,
                ref.batch_size,
                workers,
                device,
                seeds[0],
                drop_last=ref.drop_last,
            )
            return Loaders(
                train=[tl] * n,
                val=[vl] * n,
                train_eval=[tr_eval] * n,
                sizes=[trained_samples(tl, len(tr))] * n,
            )
        # K separate DataLoaders — splits differ (CV folds, varied data splits).
        out = Loaders(train=[], val=[], train_eval=[], sizes=[])
        for job, seed in zip(jobs, seeds, strict=True):
            Utils.set_seed(seed)
            tr, va, tr_eval = Splitter.resolve(data.train, data.test, job.split)
            out.train_eval.append(tr_eval)
            # Always dropped here: members holding their own partitions are
            # stacked into one (K, B, ...) batch per step, and folds whose
            # tails differ in size cannot be stacked. A need of this path,
            # whatever the run asked for.
            tl, vl = make_dataloaders(
                tr,
                va,
                job.batch_size,
                workers,
                device,
                seed,
                drop_last=True,
            )
            out.train.append(tl)
            out.val.append(vl)
            out.sizes.append(trained_samples(tl, len(tr)))
        return out

    def build_models(self, unit: Unit, data: DatasetBundle) -> nn.Module:
        """The bucket's ``MultiModel`` on the device.

        Each member is built right after its own seed, as it would be alone.
        """
        sub_models: list[nn.Module] = []
        for job, seed in zip(unit.jobs, unit.seeds, strict=True):
            Utils.set_seed(seed)
            sub_models.append(
                Registries.get_model(
                    job.model,
                    n_classes=data.n_classes,
                    in_shape=data.in_shape,
                    dataset=job.dataset,
                )
            )
        ref = unit.jobs[0]
        # Off when the run compiles (the dispatcher normalised the features
        # against --compile) or when the streams ablation flag is off.
        return build_bucket_model(
            sub_models,
            ref.task,
            self.device,
            use_streams=self.features.enabled("s"),
            use_vmap=self.features.enabled("vf"),
        )

    def build_optimizer(
        self, unit: Unit, model: nn.Module, *, steps: list[int] | None = None
    ) -> tuple[Any, torch.amp.GradScaler | None, nn.Module | None]:
        """The bucket's fused optimizer, its AMP scaler (or None), and no
        loss module: the task's batched kernels compute the loss.

        Every path, lockstep included, builds its optimizer like every other
        strategy does: the implementation is not a unified-model choice.

        Collapse policy:
          - vmap path (K > 1): stacked params, always 1 param_group
          - eager + lockstep (1 shared loader, all sub-models same epochs):
            collapse=True → 1 param_group → 1 fused kernel per step
            (matches the b0b222d baseline's single param_group behaviour)
          - eager + async finish (CV folds / HPO with varied epochs):
            collapse=False → K param_groups → freeze-on-finish via lr=0
        """
        jobs = list(unit.jobs)
        collapse = loader_count(jobs) == 1 and len({j.epochs for j in jobs}) == 1
        scaler = make_scaler(jobs[0], self.device)
        return (
            build_bucket_optimizer(jobs, _multi(model), collapse=collapse, steps=steps),
            scaler,
            None,
        )

    def compile(self, unit: Unit, model: nn.Module, data: DatasetBundle) -> nn.Module:
        """The bucket's ``MultiModel`` with the forward it runs compiled, or
        as it was.

        The target is asked of the bucket rather than fixed. ``MultiModel``
        has two forwards, with incompatible input shapes ((B, …) vs
        (K, B, …)), and a bucket runs one of them for its whole life: members
        that cut the dataset the same way share a loader and go through
        ``forward`` — both the lockstep fast path and the dispatcher's
        shared-loader branch call it — while members holding their own
        partition stack a batch each and go through ``forward_per_sub``.
        Compiling ``forward_per_sub`` unconditionally left every
        shared-loader bucket running eager with ``compile=True`` written in
        its row, and silently: ``torch.compile`` is lazy, so a method that is
        never called is never compiled and not even the warm-up shows up to
        give it away.

        Records what it compiled on the model (``_compiled_target``,
        ``_force_layout``), which the precompile helper reproduces.
        """
        multi = _multi(model)
        ref = unit.jobs[0]
        if not ref.compile:
            return multi
        target = "forward" if loader_count(list(unit.jobs)) == 1 else "forward_per_sub"
        print(
            f"  [compile] torch.compile({ref.model}.{target}, "
            f"mode={ref.compile_mode}) [bucket]",
            flush=True,
        )
        # vmap turns every convolution into a grouped one, and Inductor's
        # layout heuristic refuses channels_last for any grouped conv in
        # training -- although the bucket's members are dense models it
        # would lay out channels_last on their own. Give the bucket the
        # decision its member gets alone; measured on a T4 (fp16, the
        # campaign's shapes): ResNet-18 -10..-14 %, ResNet-50 -5..-7 %,
        # MobileNetV3 -20..-34 % per step, while SimpleCNN, which the
        # heuristic keeps NCHW on its own, got 35 % slower when forced.
        # On the vmap path the template is the first member, as built (its
        # norms swapped for the vmap-safe ones, whose shapes are the same).
        in_shape = data.in_shape
        force_layout = multi._use_vmap and _member_wants_channels_last(
            multi._base, tuple(in_shape), ref.batch_size
        )
        if force_layout:
            print(
                f"  [compile] {ref.model}: channels_last, as for one member",
                flush=True,
            )
        # A failure is raised, as in trainer.maybe_compile: the row says
        # compile=True and an eager bucket would not be that.
        setattr(
            multi,
            target,
            _compile_forward(multi, target, ref.compile_mode, force_layout),
        )
        multi._compiled = True
        multi._compiled_target = target
        multi._force_layout = bool(force_layout)
        print(f"  [compile] ok ({ref.model}.{target})", flush=True)
        return multi

    def train_epoch(self, state: UnitState) -> None:
        """One epoch of the bucket: every member, one stacked step at a time.

        The lockstep fast path (one shared loader, one epoch budget) runs a
        plain loop; every other bucket goes through the bucket dispatcher,
        which can freeze members that finish early and reads their finish
        time from the trainer's clock.
        """
        s = _bucket(state)
        if s.lockstep_run:
            _lockstep_epoch(s, self.device, s.lockstep_epoch)
            s.lockstep_epoch += 1
            return
        epoch_target = min(s.epochs_done) + 1
        while min(s.epochs_done) < epoch_target and not s.fully_done():
            _step_bucket(s, self.device, s.single_bucket)

    def evaluate(self, state: UnitState, loader: DataLoader) -> list[dict[str, float]]:
        """Every member over ``loader``, in one pass: ``{"loss", "acc"}`` per
        member. Eager, as every strategy evaluates (see ``evaluate_model``):
        a compiled forward is dropped first."""
        s = _bucket(state)
        if getattr(s.multi, "_compiled", False):
            # torch.compile was set on the instance; dropping it restores
            # the class's eager forward.
            for target in ("forward", "forward_per_sub"):
                s.multi.__dict__.pop(target, None)
            s.multi._compiled = False
        ref = s.jobs[0]
        return _evaluate_per_model(
            s.multi, loader, self.device, task=ref.task, amp=ref.amp
        )

    # ── Phases ───────────────────────────────────────────────────────────────

    def setup(self, unit: Unit, *, alone: bool = True) -> UnitState:
        """Build the bucket, in this process.

        ``alone`` says whether it is the only bucket this process trains:
        only then can it take the lockstep fast path (a shared split and one
        epoch budget), which skips the bucket dispatcher's per-step Python
        overhead (closures, epoch_mask, try/except iterator reset) and the
        state it would allocate.
        """
        jobs = unit.jobs
        lockstep_path = (
            alone
            and loader_count(list(jobs)) == 1
            and len({j.epochs for j in jobs}) == 1
        )
        s = BucketBuilder(
            self, unit, self.load_data(unit), lockstep_path=lockstep_path
        ).build()
        s.single_bucket = alone
        # Covers ensemble and same-split HPO whenever they collapse to one
        # bucket.
        if alone and s.can_run_lockstep:
            s.lockstep_run = True
        return s

    def train_epochs(self, state: UnitState) -> None:
        """Every epoch of one bucket, the measurements running."""
        _drive(self, [_bucket(state)])

    def finish(self, states: list[_BucketState]) -> list[dict[str, Any]]:
        """Evaluate every member of ``states`` and build their rows (see
        ``_finalize``), then free the buckets."""
        rows = _finalize(self, states, self.measured())
        for s in states:
            self.release(s)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return rows

    def release(self, state: UnitState) -> None:
        """Free the bucket's model, loaders and optimizer."""
        s = _bucket(state)
        for name in ("multi", "loaders", "val_loaders", "opt_fused"):
            s.__dict__.pop(name, None)

    def run(self, unit: Unit) -> list[dict[str, Any]]:
        """Train one bucket alone and return its rows, one per member."""
        return train_together(self, [unit], first_seed=unit.seeds[0])


def _bucket(state: UnitState) -> _BucketState:
    """``state`` as this trainer's steps read it: a bucket."""
    if not isinstance(state, _BucketState):
        raise TypeError(
            f"the unified model's steps take a bucket; got {type(state).__name__}"
        )
    return state


def _multi(model: nn.Module) -> MultiModel:
    """``model`` as a bucket's steps read it: its ``MultiModel``."""
    if not isinstance(model, MultiModel):
        raise TypeError(f"a bucket's model is a MultiModel; got {type(model).__name__}")
    return model


# ── 3. Transport ─────────────────────────────────────────────────────────────


# The unit trains in the dispatcher's process. The only other processes are
# the precompile helpers, which compile a bucket's forward ahead of its turn
# (see _launch_precompiles); this is their entry point and their protocol.


def _precompile_spec(
    multi: MultiModel,
    ref: JobSpec,
    target: str,
    force_layout: bool,
    n_classes: int,
    in_shape: Any,
    K: int,
    device: torch.device,
    train_ds: Any,
) -> dict[str, Any] | None:
    """Everything a fresh process needs to trace the same graph as ``multi``.

    Only vmap buckets fed a floating-point tensor, which a helper can stand
    in for with random data of the same shape: token ids, tuples and K=1
    buckets compile in the main process as before.
    """
    if not multi._use_vmap:
        return None
    try:
        sample = train_ds[0][0]
    except Exception:
        return None
    if not (isinstance(sample, torch.Tensor) and sample.is_floating_point()):
        return None
    return {
        "model": ref.model,
        "dataset": ref.dataset,
        "task": ref.task,
        "n_classes": n_classes,
        "in_shape": [int(d) for d in in_shape],
        "x_shape": [int(d) for d in sample.shape],
        "in_dtype": str(sample.dtype).removeprefix("torch."),
        "K": K,
        "batch_size": ref.batch_size,
        "amp": bool(ref.amp),
        "compile_mode": ref.compile_mode,
        "target": target,
        "force_layout": bool(force_layout),
        "device_index": device.index or 0,
        "deterministic": bool(torch.backends.cudnn.deterministic),
        "intraop_threads": torch.get_num_threads(),
    }


def _precompile_main() -> None:
    """Helper-process entry point: compile one bucket's forward and exit.

    Builds the bucket's MultiModel the way BucketBuilder does, compiles its
    forward with :func:`_compile_forward`, applies the compiled-bucket
    template rules, and runs one forward and backward on random data of the
    bucket's shape, which fills the run's shared Inductor cache
    (``TORCHINDUCTOR_CACHE_DIR``, inherited). The main process then traces
    the same graph and loads its AOTAutograd, Inductor and Triton artifacts
    instead of producing them: on an L4, a ResNet-50 bucket (K=3) compiled
    in 15.6 s against 110.9 s cold, with the same step time.
    """
    import json
    import sys

    spec = json.loads(sys.argv[1])
    t0 = time.perf_counter()
    # The run's determinism mode is part of the cache key: inherit it, and
    # the cuDNN benchmark setting that follows from it.
    device, _ = bootstrap(
        UnitOptions(
            gpu_index=spec["device_index"],
            deterministic=spec["deterministic"],
            intraop_threads=spec["intraop_threads"],
        )
    )
    # Capped, so that running out of memory hits the helper (which only costs
    # the speed-up) and not the main process training next to it.
    torch.cuda.set_per_process_memory_fraction(spec["memory_fraction"], device)
    in_shape = tuple(spec["in_shape"])
    x_shape = tuple(spec["x_shape"])
    in_dtype = getattr(torch, spec["in_dtype"])
    models: list[nn.Module] = [
        Registries.get_model(
            spec["model"],
            n_classes=spec["n_classes"],
            in_shape=in_shape,
            dataset=spec["dataset"],
        )
        for _ in range(spec["K"])
    ]
    multi = build_bucket_model(
        models, spec["task"], device, use_streams=False, use_vmap=True
    )
    multi.set_stat_gating(spec.get("stat_gating", True))
    target = spec["target"]
    fn = _compile_forward(multi, target, spec["compile_mode"], spec["force_layout"])
    multi._compiled = True
    settle_template(multi)
    lead = (spec["K"],) if target == "forward_per_sub" else ()
    x = torch.randn((*lead, spec["batch_size"], *x_shape), device=device).to(in_dtype)
    with torch.amp.autocast("cuda", enabled=spec["amp"]):
        out = fn(x)
    out.float().sum().backward()
    torch.cuda.synchronize(device)
    print(
        f"  [compile] precompiled {spec['model']} bucket bs{spec['batch_size']} "
        f"K={spec['K']} in {time.perf_counter() - t0:.1f} s",
        flush=True,
    )


def _helper_memory_fraction(
    first: _BucketState, helper: _BucketState, n: int
) -> float | None:
    """Each helper's share of the GPU, or None if they would not fit.

    The cap only binds the helpers, so it is sized to leave the first bucket,
    which trains beside them, what it needs: 1.5x its profiled footprint
    (eager profile, K members), and never less than 35 % of the card; half of
    it when there is no profile. Each helper's CUDA context (~0.5 GB) sits
    outside its cap and is counted apart. Below 1.5 GB a helper could not
    compile a bucket, so none is launched.
    """
    spec = first.precompile_spec or {}
    device = torch.device("cuda", int((helper.precompile_spec or {})["device_index"]))
    free, total = torch.cuda.mem_get_info(device)
    mb = 1024**2
    prof = Registries.profile_for(
        str(spec.get("model", "")), str(spec.get("dataset", ""))
    )
    if prof and prof.get("vram_mb"):
        need = max(
            1.5 * float(prof["vram_mb"]) * int(spec.get("K", 1)) * mb, 0.35 * total
        )
    else:
        need = 0.5 * total
    per_helper = (free - need - n * 512 * mb) / n
    if per_helper < 1536 * mb:
        return None
    return per_helper / total


def _launch_precompiles(
    states: list[_BucketState], helpers: dict[int, subprocess.Popen[bytes]]
) -> None:
    """Compile every bucket after the first in its own helper process.

    The unified model compiles each bucket lazily on its first step, one after
    another, with the GPU idle meanwhile; buckets of different batch sizes
    share nothing a cache could reuse. Here buckets 2..N compile in helper
    processes while the main process compiles bucket 1, and each bucket waits
    for its helper before its first step (see the dispatcher loop). Started
    inside the group clock, so the time stays in ``T_group``; the helpers are
    gone before the steady memory window opens, so ``vram_steady_mb`` does
    not see them (NVML's group peak and the VM's RAM do). A helper that fails
    only costs the speed-up: the bucket compiles in the main process as before
    (memory capped so that an out-of-memory hits the helper, not the bucket
    training beside it).
    Fills ``helpers`` (bucket index to process) as each one starts, so a
    launch that fails halfway leaves the caller every helper to stop.
    """
    import json
    import os
    import sys

    import fugue

    def key(spec: dict[str, Any] | None) -> str:
        return json.dumps(spec, sort_keys=True)

    # One helper per distinct graph: a bucket whose graph is bucket 1's, or
    # another helper's, gets its hit without one (buckets may differ only in
    # the optimizer, which the forward does not see).
    seen = {key(states[0].precompile_spec)} if states else set()
    todo = []
    for i, s in enumerate(states):
        spec = s.precompile_spec
        if i == 0 or spec is None or key(spec) in seen:
            continue
        # max-autotune picks kernels by timing them; a helper would time them
        # next to the main process and hand it those choices through the cache.
        if "max-autotune" in str(spec["compile_mode"]):
            return
        seen.add(key(spec))
        todo.append(i)
    if not todo:
        return
    fraction = _helper_memory_fraction(states[0], states[todo[0]], len(todo))
    if fraction is None:
        print(
            "  [compile] not enough free GPU memory to precompile beside the "
            "first bucket; buckets compile in turn",
            flush=True,
        )
        return
    env = dict(os.environ)
    # The same fugue as this process, whichever way it was found.
    src = os.path.dirname(os.path.dirname(os.path.abspath(fugue.__file__)))
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)
    # Neither enters the cache key. The main process autotunes for itself
    # rather than load configs a helper timed next to it, and the helpers'
    # compile pools leave CPU to the bucket training meanwhile.
    env["TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE"] = "0"
    env["TORCHINDUCTOR_COMPILE_THREADS"] = str(max(1, (os.cpu_count() or 2) // 2))
    for i in todo:
        spec = dict(states[i].precompile_spec or {}, memory_fraction=fraction)
        helpers[i] = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from fugue.strategies.unified_model import _precompile_main; "
                "_precompile_main()",
                json.dumps(spec),
            ],
            env=env,
        )


def _await_precompile(
    helpers: dict[int, subprocess.Popen[bytes]], i: int, timeout_s: float = 900.0
) -> None:
    """Wait for bucket ``i``'s helper, if it has one, before its first step.

    A helper that fails, or hangs past ``timeout_s``, only costs the
    speed-up: the bucket compiles in this process, as it would without one.
    """
    proc = helpers.pop(i, None)
    if proc is None:
        return
    try:
        code = proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        code = None
    if code != 0:
        print(
            f"  [compile] precompile helper for bucket {i} "
            f"{'timed out' if code is None else f'exited with {code}'}; "
            "the bucket compiles here",
            flush=True,
        )


def _stop_precompiles(helpers: dict[int, subprocess.Popen[bytes]]) -> None:
    """Kill helpers still running when the group ends, failed or not.

    Left alive they would keep the GPU and write into the Inductor cache that
    the next run wipes for its cold start.
    """
    for proc in helpers.values():
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    helpers.clear()


# ── 4. The strategy's own pieces, in step order ──────────────────────────────


# load_data → bucketing: which jobs share a MultiModel, and how many loaders
# and how much memory the buckets need (the dispatcher plans with these).


def _homogeneity_key(job: JobSpec) -> tuple:
    """Structural signature: jobs that match here can share a fused forward."""
    return (
        job.dataset,
        job.model,
        job.batch_size,
        job.task,
        job.amp,
        job.optimizer,
        # Clipping is applied to a bucket as a whole, with one norm.
        job.grad_clip,
    )


def group_by_homogeneity(jobs: list[JobSpec]) -> list[list[JobSpec]]:
    """Partition ``jobs`` into buckets that share architecture and batch shape.

    Within a bucket all jobs match on (dataset, model, batch_size, task, amp,
    optimizer, grad_clip) — i.e. they can be wrapped in a single ``MultiModel`` and fed a
    fused forward.  Fields that the bucket allows to differ are exactly the
    ones CV / HPO need to vary: ``split``, ``lr``, ``optimizer_kwargs``, and
    ``epochs``.

    Order is preserved: jobs go into the first bucket whose key matches,
    otherwise a new bucket is created.  This keeps deterministic ordering
    for reproducibility and avoids reshuffling job indices that downstream
    seed bookkeeping relies on.
    """
    buckets: dict[tuple, list[JobSpec]] = {}
    for job in jobs:
        k = _homogeneity_key(job)
        if k not in buckets:
            buckets[k] = []
        buckets[k].append(job)
    return list(buckets.values())


def loader_count(jobs: list[JobSpec]) -> int:
    """How many DataLoaders a bucket of these jobs trains from.

    One when every job cuts the dataset the same way — an ensemble, or HPO
    trials over one partition — since a single loader can feed them all; one
    per job otherwise (CV folds). The one place this is decided: the bucket
    builds its loaders from it and the layout is planned from it, so the
    worker budget covers exactly the loaders that will exist.
    """
    if not jobs:
        return 0
    ref = jobs[0].split
    return 1 if all(j.split.same_partition_as(ref) for j in jobs) else len(jobs)


def _tensor_vram(jobs: list[JobSpec]) -> float:
    """Profiled tensor VRAM of ``jobs`` trained together: one ``vram_mb`` each."""
    total = 0.0
    for j in jobs:
        profile = Registries.profile_for(j.model, j.dataset)
        assert profile is not None  # only called on a complete profile
        total += float(profile["vram_mb"])
    return total


def split_to_fit(
    buckets: Sequence[Sequence[float]],
    *,
    process_vram_mb: float,
    free_vram_mb: float | None,
    safety: float = DEFAULT_SAFETY,
) -> list[int] | None:
    """How many sub-models of each bucket one process holds, or None for all.

    ``buckets`` has each sub-model's tensor VRAM, bucket by bucket. None means
    every bucket trains together in one process: it fits, or the free VRAM is
    unknown and there is nothing to divide by. Otherwise the buckets train one
    after another, each in groups of the size given here -- at least one
    sub-model, even where not even one fits.

    The one place this is decided: ``dispatch`` runs it and ``plan``,
    which is what ``fugue simulate`` reports, predicts with it. Only VRAM
    counts: the host RAM is one process's however many sub-models it holds.
    """
    if free_vram_mb is None:
        return None
    room = free_vram_mb * safety - process_vram_mb
    if sum(map(sum, buckets)) <= room:
        return None
    # Charged at its heaviest sub-model; within a bucket they are all the
    # same model and dataset.
    return [
        min(len(b), max(1, math.floor(room / max(b)))) if max(b) > 0 else len(b)
        for b in buckets
    ]


def _loaders_in(jobs: list[JobSpec]) -> int:
    """Loaders across every bucket ``jobs`` splits into, all in one process."""
    return sum(loader_count(b) for b in group_by_homogeneity(jobs))


# build_models: the stacked model, its vmap-safe norms, the template rules,
# and the one builder every bucket goes through.


# ---------------------------------------------------------------------------
# vmap-safe norm replacements
#
# The functorch dispatcher has a BatchRule for torch.batch_norm that
# redirects to cudnn_batch_norm regardless of the cudnn_enabled flag.  But
# torch.native_batch_norm is the ATen-native kernel (no wrapper / no
# BatchRule); calling it directly bypasses the redirect entirely and runs
# the optimised native CUDA BN kernel.
#
# Outside vmap that kernel happily takes fp16 input with fp32 weight and
# fp32 running stats (the standard AMP "mixed dtype" BN path).  Under vmap
# it does not: with batched running stats functorch's batch rule folds the
# batch dim into the channel dim and re-dispatches, and that path enforces
# a single dtype ("expected scalar type Half but found Float").  Everything
# below exists to work around that constraint without demoting the buffers.
#
# LayerNorm has no cuDNN path, so F.layer_norm inside autocast(enabled=False)
# honours Python-level dtype casts correctly.
# ---------------------------------------------------------------------------
def _native_bn(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    running_mean: torch.Tensor | None,
    running_var: torch.Tensor | None,
    training: bool,
    momentum: float,
    eps: float,
    stat_gate: torch.Tensor | float = 1.0,
) -> torch.Tensor:
    """BatchNorm forward that keeps fp32 running stats correct under vmap.

    ``torch.native_batch_norm`` updates ``running_mean`` / ``running_var``
    **in place**.  Casting those buffers to ``x.dtype`` (the original
    approach) produced temporaries whenever x was fp16: the kernel updated
    the copy, the copy was discarded, and the running stats stayed frozen at
    their init values (0, 1) for the whole run.  Training was unaffected — BN
    uses batch statistics in train mode — but every eval-mode forward then
    normalised with (0, 1) and collapsed to chance accuracy.

    Three branches, none of which lets a *copy* of the buffers reach the
    kernel:

    * **no running stats** (``track_running_stats=False``) — nothing to
      reconcile, run in the activation dtype.
    * **train** — call the kernel with ``running_*=None`` so it stays entirely
      in the activation dtype (no fp32 promotion of the activations), then
      apply PyTorch's own momentum update by hand to the real fp32 buffers,
      reconstructing the batch variance from the returned ``save_invstd``.
      In-place writes on a vmap-batched buffer propagate to the physical
      tensor, which is exactly what the kernel relied on before.  The output
      is unaffected — in train mode BN normalises with the batch statistics
      whether or not the running buffers were passed — so this branch is
      taken for fp32 too, where there is no dtype clash to fix.  It has to
      be: the update is the only place ``stat_gate`` can act, and a gate that
      worked under AMP and silently did nothing without it would be worse
      than no gate at all.  With the gate off (a Python ``1.0``) the same
      update takes a shorter form, with the momentum folded into ``alpha``.
    * **eval** — the kernel *reads* the fp32 buffers, so under AMP the dtype
      clash is back and the input has to be promoted.  Reached by the
      one-pass evaluation of shared-data buckets, outside training steps.

    ``stat_gate`` scales the momentum of that update, and is how a sub-model
    that has exhausted its epoch budget stops tracking the data while its
    forward keeps running.  Zero makes the update the identity:
    ``r*(1-0) + x*0``.  It multiplies inside the explicit update rather than
    being folded into ``momentum`` by the caller, because the ATen kernel
    wants a Python float and under vmap the gate is a tensor — one scalar per
    sub-model.
    """
    if running_mean is None or running_var is None:
        # Without statistics it normalises with the batch, evaluating too. The
        # kernel asked for eval without them reads a null pointer.
        with torch.amp.autocast(x.device.type, enabled=False):
            out, _, _ = torch.native_batch_norm(
                x, weight, bias, None, None, True, momentum, eps
            )
        return out

    if training and isinstance(stat_gate, float):
        # The gate is off (see MultiModel.set_stat_gating): the same update as
        # below with the momentum a Python float, folded into ``alpha``. Every
        # op here runs through vmap's batching rule on every BatchNorm layer at
        # every step -- ~13 dispatches per layer below (16 with the gate a
        # tensor) against 7 here, in a step whose eager cost is dispatch -- and
        # the autocast guard is dropped: native_batch_norm has no autocast
        # policy for it to suppress. ``.float()`` is a no-op on CUDA, where
        # save_* come back fp32, and keeps the inverse square out of fp16
        # elsewhere.
        out, save_mean, save_invstd = torch.native_batch_norm(
            x, weight, bias, None, None, True, momentum, eps
        )
        n = x.numel() // x.shape[1]
        mf = momentum * stat_gate
        with torch.no_grad():
            running_mean.mul_(1.0 - mf).add_(save_mean, alpha=mf)
            running_var.mul_(1.0 - mf).add_(
                save_invstd.float().pow(-2).sub_(eps), alpha=mf * n / (n - 1)
            )
        return out

    if training:
        with torch.amp.autocast(x.device.type, enabled=False):
            out, save_mean, save_invstd = torch.native_batch_norm(
                x, weight, bias, None, None, True, momentum, eps
            )
            # Mirror native_batch_norm's own update (see the reference
            # implementation in torch._decomp.decompositions):
            #   running_mean = (1 - m) * running_mean + m * batch_mean
            #   running_var  = (1 - m) * running_var  + m * unbiased_batch_var
            # save_invstd is 1/sqrt(biased_var + eps), so the biased variance
            # is its inverse square minus eps; Bessel's correction n/(n-1)
            # then gives the unbiased variance the buffer expects.  On CUDA
            # save_* already come back fp32 (the accumulation dtype); .float()
            # is a no-op there and a safety net elsewhere — it also keeps the
            # inverse square out of fp16, where 1/invstd**2 can overflow.
            n = x.numel() // x.shape[1]
            with torch.no_grad():
                unbiased_var = (
                    save_invstd.detach().float().pow(-2).sub_(eps).mul_(n / (n - 1))
                )
                m = momentum * stat_gate
                running_mean.mul_(1.0 - m).add_(save_mean.detach().float() * m)
                running_var.mul_(1.0 - m).add_(unbiased_var * m)
        # No-op when weight/bias were already in the activation dtype (the
        # case under AMP, where MultiModel pre-casts the stacked params).
        return out.to(x.dtype)

    if x.dtype == running_mean.dtype:
        with torch.amp.autocast(x.device.type, enabled=False):
            out, _, _ = torch.native_batch_norm(
                x,
                weight,
                bias,
                running_mean,
                running_var,
                False,
                momentum,
                eps,
            )
        return out

    dt = x.dtype
    with torch.amp.autocast(x.device.type, enabled=False):
        out, _, _ = torch.native_batch_norm(
            x.float(),
            weight.float() if weight is not None else None,
            bias.float() if bias is not None else None,
            running_mean,
            running_var,
            False,
            momentum,
            eps,
        )
    return out.to(dt)


class _Float32BatchNormMixin(nn.modules.batchnorm._BatchNorm):
    """Shared vmap-safe forward for any ``_BatchNorm`` subclass.

    Inherits from ``_BatchNorm`` so mypy sees the attributes; concrete
    subclasses (BatchNorm1d/2d/3d) take precedence in the MRO and provide
    the dim-specific ``_check_input_dim``.

    Carries a ``stat_gate`` buffer, which is what stops a sub-model that has
    exhausted its epoch budget from going on accumulating statistics.  All K
    sub-models keep consuming batches — the dispatched shape has to stay
    constant — and freezing one means masking its loss and zeroing its
    learning rate.  Neither of those reaches BatchNorm: its buffers are
    written by the forward, not by the optimizer.
    """

    #: Declared for mypy: ``register_buffer`` leaves the attribute typed as
    #: ``Tensor | Module``, because that is what ``nn.Module``'s
    #: ``__getattr__`` can return in general.
    stat_gate: torch.Tensor
    #: Whether the gate can ever close. Set by the owning MultiModel from what
    #: its bucket knows (see _BucketState); True is the safe default.
    stat_gating: bool = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Non-persistent: runtime state, not a learned value, and the
        # state_dict of one of these has to stay loadable into the plain
        # nn.BatchNorm it replaced (see MultiModel.get_sub_model_state).
        self.register_buffer(
            "stat_gate", torch.ones((), dtype=torch.float32), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # `momentum=None` is legal on nn.BatchNorm and means cumulative moving
        # average — a different update rule, which this class does not
        # implement. Left alone it reaches torch.native_batch_norm, which wants
        # a double and fails there with an error that names neither this class
        # nor momentum. Refused by name instead.
        if self.momentum is None:
            raise ValueError(
                "Float32BatchNorm does not support momentum=None (cumulative "
                "moving average); give the source BatchNorm an explicit momentum."
            )
        return _native_bn(
            x,
            self.weight,
            self.bias,
            self.running_mean,
            self.running_var,
            self.training,
            self.momentum,
            self.eps,
            # A Python 1.0 when no member of the bucket can stop before the
            # others: the gate would never close, and as a tensor it costs a
            # few extra ops per layer per step under vmap. Same update either way.
            self.stat_gate if self.stat_gating else 1.0,
        )


class Float32BatchNorm1d(_Float32BatchNormMixin, nn.BatchNorm1d):
    pass


class Float32BatchNorm2d(_Float32BatchNormMixin, nn.BatchNorm2d):
    pass


class Float32BatchNorm3d(_Float32BatchNormMixin, nn.BatchNorm3d):
    pass


class Float32LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LayerNorm has no cuDNN path; F.layer_norm goes straight to native
        # ATen kernel which respects Python-level dtype casts.
        with torch.amp.autocast(x.device.type, enabled=False):
            return F.layer_norm(
                x,
                self.normalized_shape,
                self.weight,
                self.bias,
                self.eps,
            )


def _make_vmap_safe_norms(model: nn.Module) -> nn.Module:
    """Recursively replace BN/LN layers with vmap-safe float32 variants.

    BatchNorm{1,2,3}d and SyncBatchNorm all match ``_BatchNorm``; map them
    to the dim-specific subclass (SyncBN falls back to BN2d, the CNN case).
    GroupNorm and InstanceNorm are left alone — their F.* kernels respect
    Python-level dtype casts, no vmap+autocast issue.  Idempotent: already
    wrapped modules are skipped.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, _Float32BatchNormMixin | Float32LayerNorm):
            continue
        new: nn.Module | None = None
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            cls: type = (
                Float32BatchNorm1d
                if isinstance(child, nn.BatchNorm1d)
                else Float32BatchNorm3d
                if isinstance(child, nn.BatchNorm3d)
                else Float32BatchNorm2d
            )
            new = cls(
                child.num_features,
                child.eps,
                child.momentum,
                child.affine,
                child.track_running_stats,
            )
            new.load_state_dict(child.state_dict())
        elif type(child) is nn.LayerNorm:
            new = Float32LayerNorm(
                list(child.normalized_shape),
                child.eps,
                child.elementwise_affine,
            )
            new.load_state_dict(child.state_dict())
        if new is not None:
            setattr(model, name, new)
        else:
            _make_vmap_safe_norms(child)
    return model


def _autocast_dtype(t: torch.Tensor) -> torch.dtype | None:
    """The dtype autocast is casting to on ``t``'s device; None when it is off."""
    kind = t.device.type
    return torch.get_autocast_dtype(kind) if torch.is_autocast_enabled(kind) else None


class MultiModel(nn.Module):
    """Stack ``N`` sub-models so they all run on the same input batch.

    For K > 1 homogeneous sub-models the forward is vectorised via
    ``torch.vmap`` + ``torch.func.functional_call``: a single batched kernel
    replaces K sequential Python dispatches.  The stacked parameters and
    buffers are registered directly on ``MultiModel`` (as
    ``nn.ParameterDict`` / named buffers) so the fused bucket-wide
    optimizer sees them through ``multi.parameters()`` without needing K
    separate param_groups.

    For K == 1 the original eager path is preserved unchanged so single-job
    buckets carry no vmap overhead.

    The per-sub-model CUDA stream path (original ``use_streams=True``
    behaviour) is only active on the K == 1 eager path; vmap replaces
    it for K > 1.

    Two forward modes:

    * :meth:`forward` — same input ``x`` for every sub-model.  Used by the
      ensemble path where the K members share data.
    * :meth:`forward_per_sub` — distinct input per sub-model, batched as
      ``xs[i]``.  Used by the homogeneous CV/HPO path where each sub-model
      owns its DataLoader but they share architecture and batch_size.

    For classification both methods return ``(n_models, batch, n_classes)``;
    for regression the trailing dim is squeezed to ``(n_models, batch)``.
    """

    # Separator used to encode param names in ParameterDict (dots are
    # forbidden as ParameterDict keys, so we replace them with this).
    _SEP = "+"

    def __init__(
        self,
        models: list[nn.Module],
        task: str,
        *,
        use_streams: bool = True,
        use_vmap: bool = True,
    ):
        super().__init__()
        self.task = task
        self._K = len(models)

        if self._K == 1 or not use_vmap:
            # Single-model or ablation-baseline path: eager dispatch with
            # optional per-sub-model CUDA streams.
            self.models = nn.ModuleList(models)
            self.use_streams = use_streams
            self._streams: list[torch.cuda.Stream] | None = None
            self._use_vmap = False
        else:
            # Vectorised path: stack parameters via torch.func so vmap can
            # batch over them.  We do NOT keep nn.ModuleList (those params
            # would be double-counted by the optimizer).
            params, buffers = stack_module_state(models)
            self._vparams = nn.ParameterDict(
                {k.replace(".", self._SEP): nn.Parameter(v) for k, v in params.items()}
            )
            # Buffers (e.g. BatchNorm running stats) are registered by name.
            # Buffer names cannot contain dots, so we use the same separator.
            self._vbuffers_keys: list[str] = []
            for k, v in buffers.items():
                safe = k.replace(".", self._SEP)
                # Unique internal name to avoid collisions with _vparams keys.
                buf_name = f"_vbuf_{safe}"
                self.register_buffer(buf_name, v)
                self._vbuffers_keys.append(k)
            # Replace norm layers in the template with vmap-safe variants:
            # autocast casts explicit weight params to fp16 at the C++ dispatch
            # level; the Float32* classes disable autocast per-op so norms
            # always receive fp32 weight regardless of outer autocast state.
            self._base = _make_vmap_safe_norms(models[0])
            # The statistic gates, stacked like every other buffer but kept
            # in their own list: stack_module_state ran on the caller's
            # modules and the gate only exists on the swapped norms, and
            # get_sub_model_state feeds a plain nn.BatchNorm, which would
            # reject the key.  One scalar per sub-model per norm, named the
            # way functional_call will look it up.
            self._vgate_keys: list[str] = []
            for name, mod in self._base.named_modules():
                if isinstance(mod, _Float32BatchNormMixin):
                    key = f"{name}.stat_gate" if name else "stat_gate"
                    self.register_buffer(
                        f"_vbuf_{key.replace('.', self._SEP)}",
                        torch.ones(self._K, dtype=torch.float32),
                    )
                    self._vgate_keys.append(key)
            self.use_streams = False  # vmap replaces stream concurrency
            self._use_vmap = True

        # Set by the bucket when it wraps one of the forwards. The one-pass
        # evaluation reads it to drop the compiled forward and score eager;
        # the precompile helper reads which forward and with which layout.
        self._compiled = False
        self._compiled_target = "forward"
        self._force_layout = False

    # ------------------------------------------------------------------
    # K == 1 helpers (original stream-based path)
    # ------------------------------------------------------------------

    def _ensure_streams(self, device: torch.device) -> None:
        if not self.use_streams:
            return
        if self._streams is not None or device.type != "cuda":
            return
        self._streams = [torch.cuda.Stream(device=device) for _ in self.models]

    def _post(self, outs: list[torch.Tensor]) -> torch.Tensor:
        if self.task == "regression":
            outs = [o.squeeze(-1) for o in outs]
        return torch.stack(outs, dim=0)

    @staticmethod
    def _enter_stream(
        s: torch.cuda.Stream, device: torch.device, *tensors: torch.Tensor
    ) -> None:
        """Order a sub-model's side stream after the stream that feeds it.

        The input and the weights are written on the current stream: the copy
        handed over by the bucket, and the previous step's optimizer update.
        Without this wait the side stream starts the forward on whatever is
        there, reading a half-copied batch and half-updated weights. It is
        silent and grows with how much work is in flight: on the L4 ablation
        LeNet trained, ResNet-50 stayed at chance and VGG16 and XLM-RoBERTa
        diverged, in exactly the K=1 buckets (E16, E17) where this path runs.
        ``record_stream`` keeps the caching allocator from handing the input's
        block out again while the side stream still reads it.
        """
        s.wait_stream(torch.cuda.current_stream(device))
        for t in tensors:
            t.record_stream(s)

    @staticmethod
    def _wait_streams(streams: list[torch.cuda.Stream], device: torch.device) -> None:
        """Make whatever stream is current wait for ``streams`` before reading
        their outputs. Cheaper than ``torch.cuda.synchronize(device)`` because
        it does not serialise unrelated work happening on other streams (e.g.
        a different bucket's forward in the multi-bucket trainer)."""
        cur = torch.cuda.current_stream(device)
        for s in streams:
            cur.wait_stream(s)

    @staticmethod
    def _hand_back(outs: list[torch.Tensor], device: torch.device) -> None:
        """The outputs were allocated on the side streams and are read, and
        later freed, on the current one: tie their blocks to it as well."""
        cur = torch.cuda.current_stream(device)
        for o in outs:
            o.record_stream(cur)

    # ------------------------------------------------------------------
    # K > 1 vmap helpers
    # ------------------------------------------------------------------

    def _vmap_params_buffers(
        self,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        params = {k.replace(self._SEP, "."): v for k, v in self._vparams.items()}
        buffers: dict[str, torch.Tensor] = {}
        gates = self._vgate_keys if self._stat_gating else []
        for k in [*self._vbuffers_keys, *gates]:
            buffers[k] = getattr(self, f"_vbuf_{k.replace('.', self._SEP)}")
        return params, buffers

    def _vmap_fwd(
        self,
        p: dict[str, torch.Tensor],
        b: dict[str, torch.Tensor],
        xi: torch.Tensor,
    ) -> torch.Tensor:
        # _base uses Float32BatchNorm2d: weight.float() inside its forward
        # ensures cuDNN receives fp32 weight even when autocast injects fp16.
        return functional_call(self._base, (p, b), (xi,))

    def _post_vmap(self, out: torch.Tensor) -> torch.Tensor:
        if self.task == "regression":
            return out.squeeze(-1)
        return out

    # ------------------------------------------------------------------
    # Forward methods
    # ------------------------------------------------------------------

    @staticmethod
    def _cast_for_autocast(
        params: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Pre-cast params to autocast dtype so ops inside vmap see consistent
        dtypes across all layers.

        Autocast cannot re-cast params injected as explicit tensors via
        ``functional_call`` inside ``vmap`` (the dispatcher bug that makes
        the whole vmap+AMP path fragile).  By casting upfront we sidestep
        the per-layer dtype mismatches that bite models with Conv2d(bias=True)
        in SqueezeExcitation blocks (MobileNetV3, EfficientNet, ...).
        """
        dt = _autocast_dtype(next(iter(params.values())))
        if dt is None:
            return params
        return {k: v.to(dt) if v.dtype != dt else v for k, v in params.items()}

    @staticmethod
    def _cast_input_for_autocast(x: torch.Tensor) -> torch.Tensor:
        """Match input dtype to the AMP autocast dtype so vmap'd params and
        input stay consistent across Conv2d/Linear layers with ``bias=True``.

        Autocast does not reliably propagate to ops called from inside ``vmap``,
        leaving the input in fp32 while ``_cast_for_autocast`` has already
        moved params to fp16.  Plain ResNets (Conv2d w/o bias) accidentally
        survive because cuDNN's autocast policy still kicks in for the conv
        kernel itself; models with conv-with-bias (SimpleCNN) trip the
        ``Input type (float) and bias type (Half)`` check before autocast
        gets a chance.  Casting the input upfront sidesteps the broken
        propagation; no-op when autocast is off or input already matches.
        """
        if not x.is_floating_point():
            return x  # token ids: they index an embedding
        dt = _autocast_dtype(x)
        return x if dt is None or x.dtype == dt else x.to(dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_vmap:
            params, buffers = self._vmap_params_buffers()
            params = self._cast_for_autocast(params)
            x = self._cast_input_for_autocast(x)
            out = vmap(self._vmap_fwd, in_dims=(0, 0, None), randomness="different")(
                params, buffers, x
            )
            return self._post_vmap(out)

        device = x.device
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([m(x) for m in self.models])
        outs: list[torch.Tensor] = [None] * len(self.models)  # type: ignore[list-item]
        for i, (m, s) in enumerate(zip(self.models, self._streams)):
            self._enter_stream(s, device, x)
            with torch.cuda.stream(s):
                outs[i] = m(x)
        self._wait_streams(self._streams, device)
        self._hand_back(outs, device)
        return self._post(outs)

    def forward_per_sub(self, xs: torch.Tensor) -> torch.Tensor:
        """Distinct input per sub-model. ``xs`` shape: ``(n_models, B, ...)``."""
        if self._use_vmap:
            params, buffers = self._vmap_params_buffers()
            params = self._cast_for_autocast(params)
            xs = self._cast_input_for_autocast(xs)
            out = vmap(self._vmap_fwd, in_dims=(0, 0, 0), randomness="different")(
                params, buffers, xs
            )
            return self._post_vmap(out)

        device = xs.device
        self._ensure_streams(device)
        if self._streams is None:
            return self._post([m(xs[i]) for i, m in enumerate(self.models)])
        outs: list[torch.Tensor] = [None] * len(self.models)  # type: ignore[list-item]
        for i, (m, s) in enumerate(zip(self.models, self._streams)):
            self._enter_stream(s, device, xs)
            with torch.cuda.stream(s):
                outs[i] = m(xs[i])
        self._wait_streams(self._streams, device)
        self._hand_back(outs, device)
        return self._post(outs)

    _stat_gating: bool = True

    def set_stat_gating(self, enabled: bool) -> None:
        """Say whether any sub-model can stop before the others.

        The BatchNorm layers cannot know: whether a member stops early is a
        property of the bucket — its epochs and its loader lengths — not of a
        layer. When none can, the gate never closes, and leaving it on only
        adds a few ops per BatchNorm layer per step under vmap (a stacked
        buffer through functional_call, the momentum as a tensor). Off, each
        layer updates with a Python 1.0: the same arithmetic, fewer kernels.
        """
        self._stat_gating = enabled
        for mod in self.modules():
            if isinstance(mod, _Float32BatchNormMixin):
                mod.stat_gating = enabled

    def close_stat_gates(self, i: int) -> None:
        """Stop sub-model ``i`` from tracking normalisation statistics.

        Called when it exhausts its epoch budget.  Its forward keeps running
        so the dispatched shape stays constant, and the two things that do
        freeze it — masking its loss, zeroing its lr — leave BatchNorm
        untouched, because those buffers are written by the forward.  Without
        this the sub-model goes on absorbing batches it is no longer training
        on, and is then evaluated with statistics it never trained with.

        Both routes zero the momentum, which makes the update the identity
        rather than an approximation of it, and differ only in where the zero
        can live.  On the eager path each sub-model owns its modules, so the
        attribute is enough.  On the vmap path all K share one template and
        one ``momentum`` float, so it has to be a per-sub-model buffer.
        """
        if self._use_vmap:
            for k in self._vgate_keys:
                getattr(self, f"_vbuf_{k.replace('.', self._SEP)}")[i] = 0.0
            return
        for mod in self.models[i].modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.momentum = 0.0

    def get_sub_model_state(self, i: int) -> dict[str, torch.Tensor]:
        """Return a state_dict-compatible dict for sub-model ``i`` (vmap path).

        Used by the evaluation pass in ``_finalize``.  For K == 1
        use ``self.models[0].state_dict()`` directly instead.
        """
        state: dict[str, torch.Tensor] = {}
        for k, v in self._vparams.items():
            state[k.replace(self._SEP, ".")] = v[i].detach()
        for k in self._vbuffers_keys:
            safe = k.replace(".", self._SEP)
            buf_name = f"_vbuf_{safe}"
            buf = getattr(self, buf_name)
            state[k] = buf[i].detach()
        return state


def _drop_inplace(model: nn.Module) -> nn.Module:
    """Turn off ``inplace`` on every module that has it (ReLU, Hardswish, ...).

    In a dense model an in-place activation saves one buffer. Under vmap it
    writes into a view of the batched activation, and autograd's CopySlices
    pays that back on every backward with a zeroed buffer and a full copy of
    the activation: ResNet-50 at K=2, batch 64, copied ~86 M elements per step
    for its ReLUs alone, against none for the dense model. Out of place, the
    backward is the activation's own.

    Eager only (see TEMPLATE_RULES): compiled, AOTAutograd functionalises the
    graph and the copies are gone anyway, and Inductor's forced channels_last
    layout (see _BucketState) asserts on the strides of a ResNet convolution
    backward when the template is traced this way.
    """
    for mod in model.modules():
        if isinstance(getattr(mod, "inplace", None), bool):
            mod.inplace = False  # type: ignore[assignment]
    return model


class _PointwiseConv2d(nn.Conv2d):
    """A 1x1 convolution computed as a matmul over the channels.

    Same parameters, same result; only the kernel changes. Under vmap a
    convolution lowers to cuDNN's grouped convolution with ``groups=K``, and
    for 1x1 kernels that is the slow path: on a T4 (fp16, NHWC, batch 64,
    forward + backward) ResNet-50's 1x1 convs took 7.9 ms grouped against
    3.1 ms as a batched matmul at K=2, and 19.9 against 4.2 at K=5, where K
    dense convs take 2.5 and 5.2. As a 2-D matmul per member, vmap lowers it to
    that batched matmul instead.

    Per step on the same T4, against the template with its convs: compiled,
    ResNet-50 -12 % (K=2) and -6 % (K=3), ResNet-18 and MobileNetV3 within
    2 %; eager, 0 to -3 % (the eager step is bound by dispatch, not by these
    kernels). F.linear on the 4-D activation is not the same thing: with
    stacked weights vmap expands them over the batch into matrix-vector
    products, 3-6x slower than the convolution it replaces. Applied to a
    dense model the change gains nothing (compiled) or costs 14-20 % (eager):
    it pays back a cost vmap adds, which is why it lives here.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh, sw = self.stride
        if sh != 1 or sw != 1:
            x = x[..., ::sh, ::sw]
        *lead, c, h, w = x.shape
        # One 2-D matmul per member, which vmap stacks into a single bmm.
        # F.linear on the 4-D activation does not: with stacked weights vmap
        # expands them over the batch and runs matrix-vector products.
        x2 = x.movedim(-3, -1).reshape(-1, c)
        w2 = self.weight.flatten(1).t()
        y = x2 @ w2 if self.bias is None else torch.addmm(self.bias, x2, w2)
        return y.reshape(*lead, h, w, -1).movedim(-1, -3)


def _pointwise_convs_as_matmul(model: nn.Module) -> nn.Module:
    """Compute every plain 1x1 Conv2d as a matmul (see _PointwiseConv2d).

    Only convolutions where the two are the same operation: kernel 1x1, no
    padding, no groups. Swapping the class keeps the module's parameters.
    """
    for mod in model.modules():
        if (
            type(mod) is nn.Conv2d
            and mod.kernel_size == (1, 1)
            and mod.padding in ((0, 0), "valid")
            and mod.groups == 1
        ):
            mod.__class__ = _PointwiseConv2d
    return model


@dataclasses.dataclass(frozen=True)
class TemplateRule:
    """One change the unified model makes to the template it runs under vmap.

    The template only lends its structure to ``functional_call``; the stacked
    parameters and buffers are swapped in by name on every call. A rule may
    change how a module computes, never what: parameter and buffer names and
    shapes stay, so the state, the optimizer and every other strategy see the
    model as built.

    Registered in :data:`TEMPLATE_RULES` under ``name``; a plugin whose model
    pays a vmap cost the built-ins do not cover registers its own the same way.
    """

    name: str
    apply: Callable[[nn.Module], nn.Module]
    eager: bool  # applies when the bucket's forward runs eager
    compiled: bool  # applies when it runs under torch.compile


#: Every change the unified model makes to its template, and when, applied in
#: registration order. Two more live elsewhere because they are not optional:
#:   * vmap-safe norms (_make_vmap_safe_norms), applied by MultiModel itself:
#:     without them BatchNorm is wrong under vmap + AMP, not slower;
#:   * the channels_last layout a compiled bucket is given when its member
#:     would get it alone (_member_wants_channels_last), an Inductor option
#:     rather than a module change.
#: Everything here is a cost vmap adds that the dense model does not pay, and
#: the measurement behind each built-in is in its function's docstring.
TEMPLATE_RULES: Registry[TemplateRule] = Registry("template rule")


def register_template_rule(rule: TemplateRule) -> TemplateRule:
    """Add ``rule`` to :data:`TEMPLATE_RULES`; a name already taken fails."""
    TEMPLATE_RULES.register(rule.name, rule)
    return rule


register_template_rule(
    TemplateRule("out_of_place_activations", _drop_inplace, eager=True, compiled=False)
)


register_template_rule(
    TemplateRule(
        "pointwise_convs_as_matmul",
        _pointwise_convs_as_matmul,
        eager=True,
        compiled=True,
    )
)


def _adapt_template(multi: MultiModel) -> list[str]:
    """Apply the template rules that fit how ``multi`` will run.

    Called once the bucket has settled whether its forward is compiled --
    ``multi._compiled``, not the job's flag: compile is skipped off CUDA and
    falls back to eager when wrapping fails -- and before the first forward,
    since ``torch.compile`` traces lazily. Returns the names applied.
    """
    if not multi._use_vmap:
        return []
    applied = []
    for rule in TEMPLATE_RULES.values():
        if rule.compiled if multi._compiled else rule.eager:
            rule.apply(multi._base)
            applied.append(rule.name)
    return applied


def build_bucket_model(
    members: Sequence[nn.Module],
    task: str,
    device: torch.device,
    *,
    use_streams: bool,
    use_vmap: bool,
) -> MultiModel:
    """The bucket's ``MultiModel`` over ``members``, on ``device``, training.

    The one way a bucket's model is assembled: the trainer builds it from
    members it seeded one by one, the precompile helper (``_precompile_main``)
    from fresh ones of the same shape, and both must trace the same graph.
    The template is finished later, by :func:`settle_template`, once the
    bucket knows whether its forward is compiled.
    """
    multi = MultiModel(
        list(members), task=task, use_streams=use_streams, use_vmap=use_vmap
    ).to(device)
    multi.train()
    return multi


def settle_template(multi: MultiModel) -> list[str]:
    """Finish a bucket's template once its compile decision is made: apply the
    :data:`TEMPLATE_RULES` that fit, then move the template to ``meta``.

    The template only lends its structure to ``functional_call``, which swaps
    in the stacked parameters and buffers on every call: its own tensors are
    never read. Kept on the device it held one model's worth of memory for the
    whole run. Returns the names of the rules applied.
    """
    applied = _adapt_template(multi)
    if multi._use_vmap:
        multi._base.to("meta")
    return applied


# compile: the bucket's forward under torch.compile, with the layout one
# member would get alone. build_loaders needs nothing beyond the trainer's
# step, and build_optimizer lives in helpers.stacked_optim.


def _compile_forward(
    multi: MultiModel, target: str, compile_mode: str, force_layout: bool
) -> Callable[..., torch.Tensor]:
    """``torch.compile`` of the bucket's forward, the one way it is compiled.

    Static shapes: a bucket's batch does not change (its last short batch is
    dropped unless the run keeps it, and K stacked batches must match; a kept
    short batch compiles one more static graph), and a later bucket of
    the same model would otherwise inherit, through Dynamo's per-process
    automatic-dynamic state, a symbolic batch from an earlier one. It costs
    the step nothing measurable here (forced channels_last keeps the layout),
    but a symbolic graph is not the one a precompiling helper, starting
    fresh, would trace, and the cache would never hit.

    Every static graph of the process hangs off the same code object
    (``MultiModel.forward``), across buckets and chunks, so the recompile
    limit is raised past what a group can produce, and hitting it raises
    instead of silently training the rest eagerly under ``compile=True``.
    """
    cfg = torch._dynamo.config
    cfg.recompile_limit = max(cfg.recompile_limit, 64)
    cfg.fail_on_recompile_limit_hit = True
    fn = getattr(multi, target)
    if force_layout:
        options = dict(torch._inductor.list_mode_options(compile_mode))
        options["force_layout_optimization"] = True
        return torch.compile(fn, options=options, dynamic=False)
    return torch.compile(fn, mode=compile_mode, dynamic=False)


_LAYOUT_DECISIONS: dict[tuple, bool] = {}


def _member_wants_channels_last(
    model: nn.Module, in_shape: tuple[int, ...], batch_size: int
) -> bool:
    """Whether Inductor would compile ``model``, alone, channels_last.

    Asked of Inductor's own heuristic (``GraphLowering.decide_layout_opt``)
    on the member traced with fake tensors: nothing runs, nothing is
    compiled. CPU's oneDNN shortcut is switched off so the answer is the
    one the CUDA rules give. Any failure to trace answers no, which keeps
    the bucket exactly as it compiled before.

    The answer is kept per (architecture, input shape, batch size): the trace
    runs inside the group's clock -- about a second for ResNet-50 -- and a run
    with several buckets of the same model asks the same question each time.
    Dense executors pay the equivalent inside their own compile.
    """
    if not any(isinstance(m, nn.modules.conv._ConvNd) for m in model.modules()):
        return False  # nothing to lay out: MLPs, transformers
    shapes = tuple((n, tuple(t.shape)) for n, t in model.named_parameters())
    key = (type(model), in_shape, batch_size, shapes)
    if key in _LAYOUT_DECISIONS:
        return _LAYOUT_DECISIONS[key]
    decision = _trace_layout_decision(model, in_shape, batch_size)
    _LAYOUT_DECISIONS[key] = decision
    return decision


def _trace_layout_decision(
    model: nn.Module, in_shape: tuple[int, ...], batch_size: int
) -> bool:
    """The uncached answer of :func:`_member_wants_channels_last`."""
    try:
        from torch._inductor.graph import GraphLowering
        from torch.func import functional_call
        from torch.fx.experimental.proxy_tensor import make_fx

        params = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        device = next(iter(params.values())).device
        x = torch.empty((batch_size, *in_shape), device=device)
        was_training = model.training
        model.train()
        try:
            with torch.backends.mkldnn.flags(enabled=False):
                gm = make_fx(
                    lambda p, b, t: functional_call(model, (p, b), (t,)),
                    tracing_mode="fake",
                )(params, buffers, x)
                return bool(GraphLowering.decide_layout_opt(gm, is_inference=False))
        finally:
            model.train(was_training)
    except Exception as exc:
        print(
            f"  [compile] layout probe failed ({exc}); keeping the default", flush=True
        )
        return False


# train_epoch: the lockstep loop and the bucket dispatcher's step.


def _stacked_ops(task: str):
    """The K-sub-model kernels for ``task``, or a refusal naming it."""
    return get_task(task).stacked_ops()


def _check_gating(s: _BucketState) -> None:
    """With the gate off, nobody may finish while others still train.

    The bucket switched it off having worked out that every member ends on
    the same step. A member ending early means that was wrong, and it would
    then go on updating BatchNorm on batches it no longer trains on: fail
    where it can be seen instead of measuring the wrong statistics.
    """
    if not s.multi._stat_gating and 0 < s.active_count < len(s.jobs):
        raise RuntimeError(
            "a sub-model finished before the rest of its bucket with the "
            "BatchNorm gate switched off"
        )


#: Steps between two looks at the loss scale. Reading it waits for the GPU, so
#: not on every step.
_SCALE_CHECK_EVERY = 50
#: A scale nobody needs: fp16 gradients that only fit under it are above 6e7.
#: Reaching it takes 26 overflows more than good runs, so somebody overflows
#: whatever the scale, in its own forward.
_SCALE_LOST = 2.0**-10
#: Overflows under a lost scale, within ``_SCALE_CHECK_EVERY`` steps, that take
#: a sub-model out. Not one: a single bad batch can happen to a healthy model.
_OVERFLOWS_OUT = 3


def _member_params(s: _BucketState, i: int) -> list[torch.Tensor]:
    """Sub-model ``i``'s parameters, as views they can be written through."""
    if s.multi._use_vmap:
        return [p[i] for p in s.multi._vparams.values()]
    return list(s.multi.models[i].parameters())


def _member_grads(s: _BucketState, i: int) -> list[torch.Tensor]:
    """Sub-model ``i``'s gradients, likewise. Those it has on this step."""
    if s.multi._use_vmap:
        stacked = [p.grad for p in s.multi._vparams.values()]
        return [g[i] for g in stacked if g is not None]
    own = [p.grad for p in s.multi.models[i].parameters()]
    return [g for g in own if g is not None]


def _amp_step(s: _BucketState, total: torch.Tensor) -> None:
    """Backward and optimizer step under AMP, for all K sub-models.

    The bucket has one loss scale and one ``found_inf``, so an overflow in one
    sub-model skips the step for all. That is what a calibrating scale costs
    now and then, but a sub-model that has diverged overflows at every scale,
    and the rest would never train again. Alone, as in the other strategies,
    it only stops itself.

    So such a sub-model is taken out: its gradient is zeroed before the scaler
    looks for overflows, and its weights are put back after the step, which is
    where skipping every step would have left them. Until the scale is lost the
    only cost is reading it every ``_SCALE_CHECK_EVERY`` steps.
    """
    assert s.scaler is not None
    s.scaler.scale(total).backward()
    if s.diverged:
        with torch.no_grad():
            for i in s.diverged:
                for grad in _member_grads(s, i):
                    grad.zero_()
    overflowed = _overflowed(s) if s.watch_left else []
    _clip_grads(s, s.scaler)
    s.scaler.step(s.opt_fused)
    if s.diverged:
        with torch.no_grad():
            for held in s.diverged.values():
                for param, value in held:
                    param.copy_(value)
    s.scaler.update()
    s.amp_steps += 1
    if s.watch_left:
        _watch(s, overflowed)
    elif (
        len(s.jobs) > 1
        and s.amp_steps % _SCALE_CHECK_EVERY == 0
        and s.scaler.get_scale() < _SCALE_LOST
    ):
        s.watch_left = _SCALE_CHECK_EVERY
        s.overflows = [0] * len(s.jobs)


@torch.no_grad()
def _overflowed(s: _BucketState) -> list[int]:
    """The sub-models whose gradients are not finite on this step."""
    return [
        i
        for i in range(len(s.jobs))
        if i not in s.diverged
        and not all(bool(torch.isfinite(g).all()) for g in _member_grads(s, i))
    ]


@torch.no_grad()
def _watch(s: _BucketState, overflowed: list[int]) -> None:
    """Count who overflows under a lost scale, and take out who keeps at it.

    The scale is held meanwhile: falling on, it would reach zero and make every
    gradient NaN, the healthy ones included. Once somebody is taken out, or the
    window ends with nobody to blame, it goes back to its initial value: left
    low, gradients would underflow to zero for the thousands of steps it takes
    to grow.
    """
    assert s.scaler is not None
    for i in overflowed:
        s.overflows[i] += 1
    out = [i for i in overflowed if s.overflows[i] >= _OVERFLOWS_OUT]
    for i in out:
        s.diverged[i] = [(p, p.detach().clone()) for p in _member_params(s, i)]
        s.out_at[i] = s.amp_steps
        print(
            f"  [WARN] [{s.jobs[i].job_id}/unified_model] diverged: its gradients "
            "overflow at any loss scale. Its weights stay as they are and the "
            "rest of the bucket goes on without it.",
            flush=True,
        )
    s.watch_left = 0 if out else s.watch_left - 1
    s.scaler.update(_SCALE_LOST if s.watch_left else s.scaler._init_scale)


def _clip_grads(s: _BucketState, scaler: torch.amp.GradScaler | None) -> None:
    """Clip each sub-model's gradient norm, between backward and step.

    Per member, so one model's gradient never shrinks another's. Under AMP the
    gradients are unscaled first, or the threshold would apply to the scaled
    values; GradScaler.step knows they already were.
    """
    if s.grad_clip is None:
        return
    if scaler is not None:
        scaler.unscale_(s.opt_fused)
    for m in s.multi.models:
        torch.nn.utils.clip_grad_norm_(m.parameters(), s.grad_clip)


def _lockstep_epoch(s: _BucketState, device: torch.device, epoch: int) -> None:
    """One epoch of the fast path for single-bucket + shared_loader + lockstep epochs.

    Skips the bucket dispatcher's per-step overhead (closures, epoch_mask,
    try/except iterator reset, ambient stream context) by running a plain
    for-epoch/for-batch loop directly on the existing ``_BucketState``.
    Reuses ``MultiModel.forward`` and the bucket's resolved task kernels
    (with mask=None since active_count==K for the full run by construction).
    """
    # A plain loop: extra abstractions here (loss_fn dispatch, multi.forward
    # direct calls) measurably regressed E02 K=7 by +5%. It no longer matches
    # the b0b222d reference byte for byte -- the optimizer is the shared fused
    # one and the batch order comes from the job's seeded generator.
    ref = s.jobs[0]
    loader = s.loaders[0]
    multi = s.multi
    opt = s.opt_fused
    scaler = s.scaler
    device_type = s.device_type
    lockstep_loss = s.ops.lockstep_loss

    multi.train()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        if scaler is not None:
            with torch.amp.autocast(device_type):
                total = lockstep_loss(multi(x), y)
            _amp_step(s, total)
        else:
            total = lockstep_loss(multi(x), y)
            total.backward()
            _clip_grads(s, None)
            opt.step()
    for job in s.jobs:
        print(
            f"[{job.job_id}/unified_model] epoch {epoch + 1}/{ref.epochs}",
            flush=True,
        )


def _hand_off_to_stream(
    s: _BucketState,
    device: torch.device,
    single_bucket: bool,
    *tensors: torch.Tensor,
) -> None:
    """Hand the input tensors over to the bucket's ambient stream, in order.

    Host-to-device copies are issued on the default stream (``.to(device,
    non_blocking=True)`` ) but consumed on ``s.ambient_stream``. Without this
    there are two races, both silent:

    * **Ordering.** The ambient stream can start the forward before the async
      copy has finished, reading half-written memory.
    * **Lifetime.** The caching allocator ties each block to the stream it was
      reserved on. Freed on the default stream, it can be handed out again for
      the next batch while the ambient stream is still reading it.

    The damage grows with how much work runs concurrently, which is exactly the
    pattern observed: LeNet untouched, ResNet-50 destroyed.

    ``wait_stream`` also orders the write to ``epoch_mask`` that ``_finish_sub``
    performs on the default stream during the fetch.
    """
    st = s.ambient_stream
    if st is None or single_bucket:
        return
    st.wait_stream(torch.cuda.current_stream(device))
    for t in tensors:
        t.record_stream(st)


def _step_bucket(s: _BucketState, device: torch.device, single_bucket: bool) -> None:
    """Advance ``s`` by one batch over all K sub-models (fixed shape).

    All K sub-models always iterate so the dispatched forward shape stays
    static — required for vectorised loss + CUDA Graph capture stability.
    Sub-models that have exhausted their epoch budget keep consuming
    batches but contribute zero to the loss (``epoch_mask[i]=0``) and have
    their param_group lr frozen at 0, so their weights do not move.

    The body runs inside ``s.ambient_stream`` so kernels of different
    buckets can overlap on the GPU instead of serialising on the default
    stream.  When ``ref.compile`` is on, ``MultiModel.use_streams`` is
    false: kernel-level overlap inside one bucket comes from CUDA Graph
    replay rather than per-sub-model side streams.
    """
    K = len(s.jobs)
    if not s.iters:
        s.iters = (
            [iter(s.loaders[0])] if s.shared_loader else [iter(tl) for tl in s.loaders]
        )

    def _finish_sub(i: int) -> None:
        s.finish_times[i] = s.clock.since_start()
        s.epoch_mask[i] = 0.0
        s.active_count -= 1
        if not s.multi._stat_gating:
            # Every member finishes on this same fetch (_check_gating raises
            # otherwise) and no step follows, so there is nothing to freeze.
            # The optimizer may hold a single param_group for all K here, with
            # no lr of sub-model i to zero: a bucket that could run lockstep
            # but shares the dispatcher with another one.
            return
        # Normalisation statistics are the case neither the mask nor the lr
        # covers: BatchNorm writes its buffers from the forward, and the
        # forward is exactly what has to keep running.
        s.multi.close_stat_gates(i)
        # The mask stops sub-model i contributing to the loss, so its gradient
        # becomes zero. That alone does not hold its weights still: momentum
        # keeps applying a velocity that decays only as momentum**n, Adam keeps
        # stepping from its moving averages, and AdamW's decoupled weight decay
        # shrinks the weights from p itself with no gradient involved. Every one
        # of those is scaled by lr, so zeroing it is what actually freezes the
        # member — the mask keeps the dispatched shape constant, the lr keeps
        # the weights still.
        if isinstance(s.opt_fused, _SlicedStacked):
            # Vectorised path: one param_group per sub-model inside the
            # stacked optimizer.
            s.opt_fused.freeze_sub(i)
        else:
            # Eager path with collapse=False: one param_group per sub-model.
            s.opt_fused.param_groups[i]["lr"] = 0.0

    if s.shared_loader:
        # One DataLoader: same batch fed to all sub-models via forward(x).
        # Saves K× input GPU memory versus the stacked (K, B, …) path.
        try:
            x, y = next(s.iters[0])
        except StopIteration:
            for i in range(K):
                if s.epoch_mask[i] > 0:
                    s.epochs_done[i] += 1
                    print(
                        f"[{s.jobs[i].job_id}/unified_model] "
                        f"epoch {s.epochs_done[i]}/{s.max_epochs[i]}",
                        flush=True,
                    )
                    if s.epochs_done[i] >= s.max_epochs[i]:
                        _finish_sub(i)
            if s.fully_done():
                # Everyone just finished: a step now would train no one and,
                # with the gate off, still move BatchNorm's statistics.
                return
            _check_gating(s)
            s.iters[0] = iter(s.loaders[0])
            x, y = next(s.iters[0])
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        _hand_off_to_stream(s, device, single_bucket, x, y)

        def _loss_fn(yp: torch.Tensor) -> torch.Tensor:
            # Pass y directly: the loss functions detect shared targets by
            # rank and either repeat for CE or broadcast for MSE — no
            # K-replicated copy materialised in Python.
            mask = None if s.active_count == K else s.epoch_mask
            if s.fused_loss:
                return s.ops.fused_loss(yp, y, mask)
            return s.ops.unfused_loss(yp, y, mask)

        def _do_step() -> None:
            s.opt_fused.zero_grad(set_to_none=True)
            if s.scaler is not None:
                with torch.amp.autocast(s.device_type):
                    yp = s.multi.forward(x)
                    total = _loss_fn(yp)
                _amp_step(s, total)
            else:
                yp = s.multi.forward(x)
                total = _loss_fn(yp)
                total.backward()
                _clip_grads(s, None)
                s.opt_fused.step()
    else:
        # K separate DataLoaders: distinct batch per sub-model via forward_per_sub(X).
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for i in range(K):
            try:
                xi, yi = next(s.iters[i])
            except StopIteration:
                if s.epochs_done[i] < s.max_epochs[i]:
                    s.epochs_done[i] += 1
                    print(
                        f"[{s.jobs[i].job_id}/unified_model] "
                        f"epoch {s.epochs_done[i]}/{s.max_epochs[i]}",
                        flush=True,
                    )
                    if s.epochs_done[i] >= s.max_epochs[i]:
                        _finish_sub(i)
                if s.fully_done():
                    # The last member just finished: restarting its iterator
                    # would make its workers prepare a batch nobody reads.
                    return
                s.iters[i] = iter(s.loaders[i])
                xi, yi = next(s.iters[i])
            xs.append(xi.to(device, non_blocking=True))
            ys.append(yi.to(device, non_blocking=True))

        if s.fully_done():
            # The last members finished on this fetch: nobody is left to train.
            return
        _check_gating(s)
        X = torch.stack(xs, dim=0)
        Y = torch.stack(ys, dim=0)
        _hand_off_to_stream(s, device, single_bucket, X, Y)

        def _loss_fn(yp: torch.Tensor) -> torch.Tensor:
            mask = None if s.active_count == K else s.epoch_mask
            if s.fused_loss:
                return s.ops.fused_loss(yp, Y, mask)
            return s.ops.unfused_loss(yp, Y, mask)

        def _do_step() -> None:
            s.opt_fused.zero_grad(set_to_none=True)
            if s.scaler is not None:
                with torch.amp.autocast(s.device_type):
                    yp = s.multi.forward_per_sub(X)
                    total = _loss_fn(yp)
                _amp_step(s, total)
            else:
                yp = s.multi.forward_per_sub(X)
                total = _loss_fn(yp)
                total.backward()
                _clip_grads(s, None)
                s.opt_fused.step()

    if s.ambient_stream is not None and not single_bucket:
        with torch.cuda.stream(s.ambient_stream):
            _do_step()
    else:
        _do_step()


# evaluate: every member scored, in one pass where they share a loader, and
# the rows built.


def _evaluate_per_model(
    multi: MultiModel,
    loader: DataLoader,
    device: torch.device,
    task: str,
    amp: bool = False,
) -> list[dict[str, float]]:
    """Score all K sub-models in one loader pass via the streamed forward.

    Replaces K sequential ``_evaluate`` calls (K full loader passes) with a
    single pass that drives ``multi(x)`` once per batch and accumulates
    per-model numbers on-device. For ENS K=7 on CIFAR-10 this collapses eval
    from ~22 s to ~3 s.
    """
    multi.eval()
    with eval_context(device, amp):
        return _stacked_ops(task).evaluate(multi, loader, device)


def _finalize(
    trainer: UnifiedModelTrainer,
    states: list[_BucketState],
    measured: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate each sub-model and build the per-job rows.

    ``measured`` is what the trainer's callbacks measured over the run (see
    :meth:`Trainer.measured`): one process trains the whole run, so every job
    in it records the same steady-state memory, and its time is the run's
    unless it finished early (its own finish time then).

    When the bucket shares a single loader across its K jobs (ENS, same-split
    HPO), :meth:`UnifiedModelTrainer.evaluate` scores all K sub-models in one
    pass via MultiModel.forward, saving K-1 redundant loader passes -- on the
    vmap path too: a bucket that reads its data once per step to train K
    models has no reason to read it K times to score them, and the evaluation
    runs inside the group's clock. Evaluated eager, as every executor
    evaluates (see ``evaluate_model``): a compiled forward is dropped first.
    """
    device = trainer.device
    env_info = HardwareInfo.get_env_info(gpu_index=trainer.opts.gpu_index)
    results: list[dict[str, Any]] = []
    for s in states:
        K = len(s.jobs)
        shared_tr = K > 1 and all(s.loaders[i] is s.loaders[0] for i in range(K))
        shared_va = K > 1 and all(
            s.val_loaders[i] is s.val_loaders[0] for i in range(K)
        )
        if shared_tr and shared_va:
            train_metrics = trainer.evaluate(s, _train_eval_loader(s, 0, device))
            val_metrics = trainer.evaluate(s, s.val_loaders[0])
        elif (masked := _evaluate_partitions(s, device)) is not None:
            train_metrics, val_metrics = masked
        else:
            train_metrics, val_metrics = _evaluate_one_by_one(s, device)
        for i, job in enumerate(s.jobs):
            finished = s.finish_times[i]
            results.append(
                job_result(
                    job,
                    pid=os.getpid(),
                    train_metrics=train_metrics[i],
                    val_metrics=val_metrics[i],
                    total_samples=_trained(s, i)[0],
                    epochs_run=_trained(s, i)[1],
                    env=env_info,
                    seed=s.seeds[i],
                    measured=(
                        measured
                        if finished is None
                        else {**measured, "total_time_s": finished}
                    ),
                )
            )
    return results


def _trained(s: _BucketState, i: int) -> tuple[int, int]:
    """The samples and epochs job ``i``'s row says it trained: its whole
    budget, or up to where it was taken out for diverging (see _amp_step),
    which the row then records as stopped early. One that had already
    finished its own budget did not stop."""
    epochs, steps = s.jobs[i].epochs, len(s.loaders[i])
    out_at = s.out_at.get(i, epochs * steps)
    if out_at >= epochs * steps:
        return s.sizes[i] * epochs, epochs
    whole, rest = divmod(out_at, steps)
    return s.sizes[i] * whole + s.jobs[i].batch_size * rest, whole


def _evaluate_one_by_one(
    s: _BucketState, device: torch.device
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    """``(train, val)`` metrics per member, one member at a time: the bucket
    neither shares its loaders nor reads one dataset's partitions.

    One dense model per bucket, reloaded per member: building it for each
    member initialised K sets of weights only to overwrite them.
    """
    eval_model: nn.Module | None = None
    if s.multi._use_vmap:
        eval_model = Registries.get_model(
            s.jobs[0].model,
            n_classes=s.n_classes,
            in_shape=s.in_shape,
            dataset=s.jobs[0].dataset,
        ).to(device)
    train_metrics: list[dict[str, float]] = []
    val_metrics: list[dict[str, float]] = []
    for i, job in enumerate(s.jobs):
        if eval_model is not None:
            eval_model.load_state_dict(s.multi.get_sub_model_state(i))
            eval_model.eval()
            sub_for_eval: nn.Module = eval_model
        else:
            sub_for_eval = s.multi.models[i]
        train_metrics.append(
            evaluate_model(
                sub_for_eval,
                _train_eval_loader(s, i, device),
                device,
                task=job.task,
                amp=job.amp,
            )
        )
        val_metrics.append(
            evaluate_model(
                sub_for_eval, s.val_loaders[i], device, task=job.task, amp=job.amp
            )
        )
    return train_metrics, val_metrics


def _same_view(a: Any, b: Any) -> bool:
    """Whether ``a`` and ``b`` read the same samples the same way.

    ``eval_view`` builds a shallow copy per member: distinct objects sharing
    the dataset's storage and the test transform. Same class, same attribute
    objects -- bar torchvision's ``transforms`` pair, rebuilt per copy from
    those same parts -- means the same view.
    """
    if a is b:
        return True
    if type(a) is not type(b) or not hasattr(a, "__dict__"):
        return False
    va, vb = vars(a), vars(b)
    if va.keys() != vb.keys():
        return False
    return all(va[k] is vb[k] for k in va if k != "transforms")


def _partition_indices(subset: Any) -> tuple[Any, list[int]] | None:
    """``(base, indices)`` of a flat ``Subset``; None for anything else."""
    from torch.utils.data import Subset

    if isinstance(subset, Subset) and not isinstance(subset.dataset, Subset):
        return subset.dataset, list(subset.indices)
    return None


def _evaluate_partitions(
    s: _BucketState, device: torch.device
) -> tuple[list[dict[str, float]], list[dict[str, float]]] | None:
    """Score every member's train and validation sides in one pass, or None.

    K-fold members hold their own partitions, but those partitions cut one
    dataset: each member's training and validation samples are index sets of
    the same evaluation view. Scoring them member by member read that dataset
    2K times, one dense model at a time, while the K processes of the other
    executors score theirs side by side. One sequential pass over the view
    with the stacked forward, summing each member's loss and hits only over
    the samples of its own sides, gives the same sums in one read. Only for
    classification on the vmap path with flat subsets of one shared view;
    anything else keeps the per-member evaluation.
    """
    if not s.multi._use_vmap or s.jobs[0].task != "classification":
        return None
    sides = []
    base = None
    for i in range(len(s.jobs)):
        tr = _partition_indices(s.train_evals[i])
        va = _partition_indices(s.val_loaders[i].dataset)
        if tr is None or va is None:
            return None
        if any(len(set(idx)) != len(idx) for _, idx in (tr, va)):
            return None  # a split that repeats samples: a mask counts each once
        for b, _ in (tr, va):
            if base is None:
                base = b
            elif not _same_view(b, base):
                return None
        sides.append((tr[1], va[1]))
    assert base is not None
    k, n = len(s.jobs), len(base)
    m_tr = torch.zeros(k, n, dtype=torch.bool)
    m_va = torch.zeros(k, n, dtype=torch.bool)
    for i, (tr_idx, va_idx) in enumerate(sides):
        m_tr[i, tr_idx] = True
        m_va[i, va_idx] = True
    m_tr, m_va = m_tr.to(device), m_va.to(device)

    if getattr(s.multi, "_compiled", False):
        for target in ("forward", "forward_per_sub"):
            s.multi.__dict__.pop(target, None)
        s.multi._compiled = False
    loader = make_eval_loader(
        base, s.jobs[0].batch_size, s.eval_workers, device, s.seeds[0]
    )
    sums = {
        key: torch.zeros(k, device=device)
        for key in ("tr_loss", "tr_hit", "va_loss", "va_hit")
    }
    s.multi.eval()
    off = 0
    with torch.no_grad(), eval_context(device, s.jobs[0].amp):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yp = s.multi(x)
            kk, b, c = yp.shape
            loss = F.cross_entropy(
                yp.reshape(kk * b, c).float(), y.repeat(kk), reduction="none"
            ).reshape(kk, b)
            hit = (yp.argmax(dim=-1) == y.unsqueeze(0)).float()
            in_tr, in_va = m_tr[:, off : off + b], m_va[:, off : off + b]
            # where, not a product: a NaN loss on one side (a diverged
            # member) must not leak into the other through NaN * 0.
            zero = loss.new_zeros(())
            sums["tr_loss"] += torch.where(in_tr, loss, zero).sum(dim=1)
            sums["tr_hit"] += (hit * in_tr).sum(dim=1)
            sums["va_loss"] += torch.where(in_va, loss, zero).sum(dim=1)
            sums["va_hit"] += (hit * in_va).sum(dim=1)
            off += b
    out = {key: v.cpu().tolist() for key, v in sums.items()}
    counts = {"tr": m_tr.sum(dim=1).tolist(), "va": m_va.sum(dim=1).tolist()}

    def _metrics(prefix: str) -> list[dict[str, float]]:
        # Divided in Python floats, as the per-member evaluation does.
        return [
            {
                "loss": out[f"{prefix}_loss"][i] / counts[prefix][i]
                if counts[prefix][i]
                else 0.0,
                "acc": out[f"{prefix}_hit"][i] / counts[prefix][i]
                if counts[prefix][i]
                else 0.0,
            }
            for i in range(k)
        ]

    return _metrics("tr"), _metrics("va")


def _train_eval_loader(s: _BucketState, i: int, device: torch.device) -> DataLoader:
    """Job ``i``'s training samples, in order and without augmentation.

    The training metrics used to be read off the training loader itself:
    shuffled, augmented and with ``drop_last`` on the dispatcher, so they
    covered fewer samples than every other executor's, seen through random
    crops. Same loader every executor now builds for this pass.
    """
    return make_eval_loader(
        s.train_evals[i], s.jobs[i].batch_size, s.eval_workers, device, s.seeds[i]
    )
