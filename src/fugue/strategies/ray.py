"""Ray: an actor pool for independent jobs, Ray Tune for the trials of a search.

Laid out like every strategy file: 1. the strategy, 2. the trainers, 3. the
transport to the process that trains, 4. the strategy's own pieces.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import itertools
import logging
import math
import os
import shutil
import time
import uuid
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fugue.helpers.compiling import DEFAULT_COMPILE_MODE
from fugue.helpers.hardware import HardwareInfo, gpu_compute_mode
from fugue.helpers.layout import get_available_ram_mb
from fugue.helpers.registries import HOST_KEY, Registries
from fugue.helpers.runtime_env import scratch_dir
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.strategies import catalog
from fugue.strategies.base import RunContext
from fugue.training.callbacks import Callback
from fugue.training.trainer import (
    CachingTrainer,
    JobSpec,
    JobState,
    Trainer,
    Unit,
    UnitOptions,
    UnitState,
    job_result,
)

# Ray 2.53: internal FutureWarnings about API changes (tune, air, accelerators)
warnings.filterwarnings("ignore", category=FutureWarning, module="ray")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ray")
# Reduce Ray log verbosity to errors only (skip scheduler/resource chatter)
logging.getLogger("ray").setLevel(logging.ERROR)
logging.getLogger("ray.tune").setLevel(logging.ERROR)


#: Longest directory Ray can be given. A unix socket's path holds 103 bytes on
#: macOS (107 on Linux), and Ray appends up to 64 to the directory:
#: ``/session_<date>_<time>_<pid>/sockets/plasma_store``.
_RAY_DIR_MAX = 103 - 64


def ray_session_dir() -> Path:
    """Where Ray keeps its session: the scratch directory, or a short path
    under /tmp where that one is too long for its sockets (macOS's $TMPDIR)."""
    path = scratch_dir() / "ray"
    if len(os.fsencode(path)) <= _RAY_DIR_MAX:
        return path
    return Path("/tmp") / f"fugue_ray_{os.getpid()}"


#: Ray's minimum object store. What travels through it is a job's spec and its
#: row, a few kB each.
RAY_OBJECT_STORE_MB = 78


def ray_init_kwargs(
    *, log_to_driver: bool, temp_dir: Path | None = None
) -> dict[str, object]:
    """The arguments every ``ray.init`` in fugue passes: the Ray strategy's
    and the profiler's, which measures what that one starts.

    Written once: five copies of the same call drifted only where they had a
    reason to — whether worker output reaches the driver, and where the
    session lives.
    """
    kwargs: dict[str, object] = {
        "num_cpus": os.cpu_count() or 4,
        "num_gpus": 1,
        "object_store_memory": RAY_OBJECT_STORE_MB * 1024 * 1024,
        "ignore_reinit_error": True,
        "logging_level": "error",
        "configure_logging": False,
        "log_to_driver": log_to_driver,
        "include_dashboard": False,
    }
    if temp_dir is not None:
        kwargs["_temp_dir"] = str(temp_dir)
    return kwargs


class TuneReport(Callback):
    """Ray Tune's per-epoch report: validate, and hand the figures to the
    scheduler so it can stop the trials going worse.

    Only a scheduler that prunes reads it. FIFO lets every trial finish, so
    its trials evaluate once at the end, like seq, mp and the unified model.
    """

    per_epoch = True

    def on_epoch_end(
        self,
        trainer: Trainer,
        state: UnitState,
        epoch: int,
        elapsed_s: float,
        steady_mb: float | None,
    ) -> None:
        # A trial is one job: its unit, set up, is a JobState.
        assert isinstance(state, JobState)
        [val] = trainer.evaluate(state, state.val_loader)
        report_to_tune(
            epoch,
            elapsed_s,
            steady_mb,
            total_samples=state.train_size * (epoch + 1),
            val_loss=val["loss"],
            val_acc=val["acc"],
        )


def report_to_tune(
    epoch: int,
    elapsed_s: float,
    steady_mb: float | None,
    *,
    total_samples: int,
    **metrics: float | None,
) -> None:
    """One report to Ray Tune, in the shape ``RayStrategy`` reads back."""
    import ray.tune

    ray.tune.report(
        {
            **metrics,
            "epoch": epoch,
            "total_time_s": elapsed_s,
            "total_samples": total_samples,
            "vram_steady_mb": steady_mb,
            "pid": os.getpid(),
        }
    )


# ── 1. Strategy ──────────────────────────────────────────────────────────────


class RayStrategy(catalog.Ray):
    """
    Ray: parallel training on Ray actors or Tune trials.

    Two paths, chosen by the workload: those whose jobs are trials of one
    search (``uses_trial_scheduler``) run under Ray Tune, so a scheduler can
    stop the ones going worse; every other workload runs on an ActorPool of
    eff_parallel actors, each a :class:`RayTrainer`, with greedy scheduling.
    """

    #: The session directory :meth:`start` opened, for :meth:`stop` to remove.
    _ray_tmp: Path | None = None

    @staticmethod
    def setup_env() -> None:
        """Configure env vars for Ray actor execution.

        Sets PyTorch memory fragmentation mitigation, shared compilation cache,
        and Ray logging/rotation settings. Must be called before ray.init() so
        all actors inherit these settings.
        """
        from fugue.helpers.runtime_env import setup_process_env

        setup_process_env()
        os.environ.setdefault("RAY_DEDUP_LOGS", "0")
        os.environ.setdefault("RAY_AIR_NEW_OUTPUT", "0")
        os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
        os.environ.setdefault("RAY_memory_usage_threshold", "0.95")
        os.environ["RAY_ROTATION_MAX_BYTES"] = "1000"
        os.environ["RAY_ROTATION_BACKUP_COUNT"] = "0"

    def __init__(
        self,
        scheduler: str = "fifo",
        *,
        max_parallel: int | None = None,
        num_workers: int | None = None,
        vram_safety: float = DEFAULT_SAFETY,
        ram_safety: float = DEFAULT_SAFETY,
    ) -> None:
        """Args:
        scheduler: Ray Tune trial scheduler for HPO runs.
                   Supported values: fifo, asha, median, hyperband.
        max_parallel: Concurrent trials, overriding the estimate.
        num_workers: DataLoader workers per trial, overriding the estimate.
        vram_safety, ram_safety: Fractions of free VRAM / RAM the estimate
            may fill.
        """
        super().__init__(
            max_parallel=max_parallel,
            num_workers=num_workers,
            vram_safety=vram_safety,
            ram_safety=ram_safety,
        )
        self._scheduler = scheduler

    @classmethod
    def ram_first(cls, profile: dict, compiled: bool) -> float:
        """An actor costs more than a subprocess; falls back to the
        subprocess's figure when the actor's was not profiled."""
        if compiled and "ram_mb_ray_compiled" in profile:
            return profile["ram_mb_ray_compiled"]
        if not compiled and "ram_mb_ray" in profile:
            return profile["ram_mb_ray"]
        return super().ram_first(profile, compiled)

    @classmethod
    def ram_marginal(cls, profile: dict, compiled: bool) -> float | None:
        """None for compiled jobs, so each actor is charged ``ram_first``.

        torch.compile spawns triton daemon subprocesses per actor; when N
        actors compile simultaneously each pays the full compilation spike
        independently, so there is no page-cache sharing to model.
        """
        return None if compiled else profile.get("ram_mb_ray_marginal")

    @classmethod
    def required_host_fields(cls) -> tuple[str, ...]:
        """Ray also needs its head node's RAM, measured."""
        return (*super().required_host_fields(), "ram_ray_head_mb")

    @classmethod
    def group_ram_mb(cls, host: Mapping[str, Any]) -> float:
        """The head node's RAM, paid once per group.

        Each actor's own runtime (its Python process and Ray's core worker) is
        not charged here: ``ram_mb_ray`` is measured from a baseline taken
        after ``ray.init`` and before the actor exists, so it already holds
        it. Charging it again per actor was a double count.
        """
        return float(host["ram_ray_head_mb"])

    def _execute_tasks(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        effective_nw: int,
        eff_parallel: int,
    ) -> list[dict[str, Any]]:
        """Independent jobs: eff_parallel actors keep the CUDA context and the
        dataset across the jobs each is handed, so neither is paid per job."""
        import ray
        from ray.util import ActorPool

        units = [Unit.of(job, seed + i) for i, job in enumerate(jobs)]
        # The actor is the strategy's trainer itself, looked up by slug so a
        # variant registered on this strategy trains with its own.
        from fugue.strategies.catalog import get_strategy

        trainer_cls = get_strategy(self.slug).load_trainer()
        RemoteActor = ray.remote(trainer_cls).options(
            num_gpus=1.0 / eff_parallel, num_cpus=0.5
        )
        # Heterogeneous workloads (multi_model) load each dataset on the first
        # job that needs it. For homogeneous workloads the single dataset is
        # loaded when the actor starts — inside the group's clock, which is
        # already running when the actors are created.
        prewarm_ds = None if RayStrategy._is_heterogeneous(jobs) else jobs[0].dataset
        opts = UnitOptions(gpu_index=gpu_index, num_workers=effective_nw)
        actors = [RemoteActor.remote(opts, prewarm_ds) for _ in range(eff_parallel)]
        pool = ActorPool(actors)
        try:
            # Greedy scheduling: seed the pool, then fill each freed slot
            # immediately with the next job instead of round-robin assignment.
            results: list[dict[str, Any]] = []
            pending = iter(units)
            in_flight = 0
            for unit in itertools.islice(pending, eff_parallel):
                pool.submit(lambda a, u: a.run.remote(u), unit)
                in_flight += 1
            for unit in pending:
                results.extend(pool.get_next_unordered())
                in_flight -= 1
                pool.submit(lambda a, u: a.run.remote(u), unit)
                in_flight += 1
            while in_flight > 0:
                results.extend(pool.get_next_unordered())
                in_flight -= 1
            return results
        finally:
            for a in actors:
                ray.kill(a)

    @staticmethod
    def _make_tune_scheduler(name: str, max_epochs: int, grace_period: int):
        """Factory for Ray Tune trial schedulers.

        Supported names:
            fifo      – FIFOScheduler (naive, no early stopping).
            asha      – ASHAScheduler (async successive halving).
            median    – MedianStoppingRule (stops trials below running median).
            hyperband – HyperBandScheduler (synchronous successive halving).
        """
        from ray.tune import schedulers

        # Every pruning scheduler judges a trial by its validation loss.
        metric, mode = "val_loss", "min"
        makers: dict[str, Callable[[], Any]] = {
            "fifo": lambda: schedulers.FIFOScheduler(),
            "asha": lambda: schedulers.ASHAScheduler(
                max_t=max_epochs,
                grace_period=grace_period,
                reduction_factor=2,
                metric=metric,
                mode=mode,
            ),
            "median": lambda: schedulers.MedianStoppingRule(
                grace_period=grace_period, metric=metric, mode=mode
            ),
            "hyperband": lambda: schedulers.HyperBandScheduler(
                max_t=max_epochs, metric=metric, mode=mode
            ),
        }
        maker = makers.get(name.lower())
        if maker is None:
            raise ValueError(
                f"Unknown scheduler {name!r}. Supported: {', '.join(makers)}"
            )
        return maker()

    def _execute_hpo(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        effective_nw: int,
        eff_parallel: int,
        scheduler: str = "fifo",
    ) -> list[dict[str, Any]]:
        """HPO execution via Ray Tune with a configurable trial scheduler.

        Runs eff_parallel concurrent trials. The scheduler controls early
        stopping: 'asha' prunes low-performing trials after each epoch rung;
        'fifo' runs all trials to completion (naive baseline); 'median' stops
        trials whose val_loss falls below the running median; 'hyperband' uses
        synchronous successive halving.
        """
        from ray import tune

        max_epochs = jobs[0].epochs
        # Never longer than the run itself: ASHA asserts grace_period <= max_t,
        # and a one-epoch sweep asked for two. Unreachable while experiments
        # came only from the registry, where every sweep trains for at least
        # five — `--epochs 1` on the command line is what made it possible.
        grace_period = min(max_epochs, max(2, max_epochs // 2))
        units = [Unit.of(job, seed + i).to_dict() for i, job in enumerate(jobs)]
        opts = UnitOptions(gpu_index=gpu_index, num_workers=effective_nw)

        tune_scheduler = self._make_tune_scheduler(scheduler, max_epochs, grace_period)

        tuner = tune.Tuner(
            tune.with_resources(
                _tune_trainable,
                resources={"gpu": 1.0 / eff_parallel, "cpu": 0.5},
            ),
            param_space={
                "unit": tune.grid_search(units),
                "opts": dataclasses.asdict(opts),
                # Only a scheduler that prunes reads the per-epoch validation.
                # FIFO lets every trial finish, so its trials evaluate once at
                # the end, like seq, mp and the unified model do.
                "evaluate_each_epoch": scheduler != "fifo",
            },
            # Stated, not left to the version's default: every trial in its own
            # fresh process, as every MPS job is. Reusing a finished trial's
            # worker would hand the next one a warm CUDA context, cuDNN
            # autotune cache and dynamo state that no other executor gets.
            tune_config=tune.TuneConfig(
                scheduler=tune_scheduler, num_samples=1, reuse_actors=False
            ),
            run_config=tune.RunConfig(
                name=f"hpo_{uuid.uuid4().hex[:8]}",
                storage_path=str(scratch_dir() / "ray_tune"),
                verbose=0,
                log_to_file=False,
            ),
        )
        result_grid = tuner.fit()
        # ResultGrid defines __getitem__ and __len__ but no __iter__, so this
        # iterates through Python's legacy sequence protocol — correct at
        # runtime (the delegate is a plain list, and its IndexError ends the
        # loop) and invisible to mypy, which does not implement that fallback.
        return [
            self._build_result_from_tune(r, gpu_index)
            for r in result_grid  # type: ignore[attr-defined]
        ]

    @staticmethod
    def _build_result_from_tune(tune_result, gpu_index: int = 0) -> dict[str, Any]:
        """Convert a Ray Tune Result to the standard benchmark result dict.

        A trial that raised carries its exception in ``.error`` and an empty
        metrics dict. Read without that check, the empty dict synthesised a row
        of zeros — no time, no samples, ``epochs_run = 1`` — which then satisfied
        ``epochs_run < max_epochs`` and was written down as *early stopped*: an
        infrastructure failure recorded as a scheduler's pruning decision, with
        its zero samples pulling the group's throughput down.
        """
        error = getattr(tune_result, "error", None)
        if error is not None:
            unit = (tune_result.config or {}).get("unit", {})
            job_id = (unit.get("jobs") or [{}])[0].get("job_id", "?")
            raise RuntimeError(f"Ray Tune trial {job_id} failed: {error}")
        metrics = tune_result.metrics or {}
        # The seed the trial ran with, and its split_id, which is the trial id.
        unit = Unit.from_dict(tune_result.config["unit"])
        return job_result(
            unit.job,
            seed=unit.seed,
            pid=metrics.get("pid"),
            total_samples=int(metrics.get("total_samples", 0)),
            # Only FIFO trials evaluate the train side; a pruning scheduler's
            # trials report validation only, every epoch.
            train_metrics={
                "loss": metrics.get("train_loss"),
                "acc": metrics.get("train_acc"),
            },
            val_metrics={
                "loss": metrics.get("val_loss"),
                "acc": metrics.get("val_acc"),
            },
            measured={
                "total_time_s": float(metrics.get("total_time_s", 0.0)),
                "vram_steady_mb": metrics.get("vram_steady_mb"),
            },
            # The card this ran on, not device 0: hardcoded, every HPO row of a
            # `--gpu 1` run recorded the name, driver and VRAM of a card it
            # never touched.
            env=HardwareInfo.get_env_info(gpu_index=gpu_index),
            epochs_run=int(metrics.get("epoch", 0)) + 1,
        )

    def start(self, run: RunContext) -> None:
        """Bring Ray up for the group, planned first.

        The plan comes before ``ray.init``: the head's RAM is charged to the
        layout from the profile (:meth:`group_ram_mb`), and measuring free RAM
        with the head already up would count it a second time. ``ray.init``
        itself stays outside the group's clock, which starts after this.
        """
        RayStrategy.setup_env()

        import ray

        if not run.jobs:
            raise ValueError("No jobs to execute")

        # Ray opens one CUDA context per worker, which EXCLUSIVE_PROCESS
        # forbids. A GPU left in that mode by an interrupted MPS run fails
        # here in a way that looks like a bug in this executor. The
        # precondition is fatal, so fail on it rather than warn and then bury
        # the cause under a wall of actor tracebacks — once per cell, with the
        # remedy on the last line.
        if gpu_compute_mode(run.gpu_index) == "EXCLUSIVE_PROCESS":
            raise RuntimeError(
                f"GPU {run.gpu_index} is in EXCLUSIVE_PROCESS, which lets only one "
                "process hold a CUDA context, so Ray workers cannot start. "
                f"Run: nvidia-smi -i {run.gpu_index} -c DEFAULT"
            )

        # The head's RAM is a cost of the group, so it comes from the profile
        # like every other cost; it is recorded with the row so a narrow
        # layout can be traced back to the figure it was planned with. Blank
        # when the profile is incomplete and nothing was charged.
        layout = run.plan()
        run.record(
            head_overhead_mb=(
                float(run.budget.host_section()["ram_ray_head_mb"])
                if layout.estimated
                else None
            )
        )

        # Its own session directory, so removing it in stop() cannot take
        # another Ray session's.
        self._ray_tmp = ray_session_dir()
        ray.init(**ray_init_kwargs(log_to_driver=True, temp_dir=self._ray_tmp))

    def execute(self, units: list[Unit], run: RunContext) -> list[dict[str, Any]]:
        """The Tune path or the ActorPool one, depending on whether the
        workload's jobs are trials of a single search."""
        jobs = [unit.job for unit in units]
        eff_parallel, effective_nw = run.layout.units, run.layout.workers
        if eff_parallel < len(jobs):
            print(f"  [INFO] {len(jobs)} jobs, max_parallel={eff_parallel}")

        scheduled = run.workload is not None and run.workload.uses_trial_scheduler
        # Declared in this executor's spec as ``records``; only a run that
        # schedules trials has one to report.
        run.record(scheduler=self._scheduler if scheduled else None)
        if scheduled:
            print(f"  [ray] scheduler={self._scheduler}")
            return self._execute_hpo(
                jobs,
                run.gpu_index,
                run.seed,
                effective_nw,
                eff_parallel,
                self._scheduler,
            )
        return self._execute_tasks(
            jobs, run.gpu_index, run.seed, effective_nw, eff_parallel
        )

    def stop(self, run: RunContext) -> None:
        """Ray down, and its session and Tune directories removed."""
        try:
            import ray
        except ImportError:
            # start() failed on the same import; its error is the one to see.
            return
        ray.shutdown()
        leftovers = [scratch_dir() / "ray_tune"]
        if self._ray_tmp is not None:
            leftovers.insert(0, self._ray_tmp)
            self._ray_tmp = None
        for leftover in leftovers:
            shutil.rmtree(leftover, ignore_errors=True)


# ── 2. Trainers ──────────────────────────────────────────────────────────────


class RayTrainer(CachingTrainer):
    """A Ray actor: trains every job the pool hands it, in one process.

    The actor keeps what is a property of the process — the CUDA context —
    and the dataset, loaded once. Everything per job (model, loaders,
    optimizer, the allocator's cache) is built and released per job, as in
    seq and MPS.
    """

    reasons = {
        "load_data": (
            "an actor trains several jobs: each dataset is loaded once, on "
            "the first job that needs it (at start-up for a homogeneous "
            "group), and kept"
        ),
    }

    def __init__(self, opts: UnitOptions, dataset: str | None = None) -> None:
        super().__init__(opts)
        if dataset is not None:
            self._datasets[dataset] = Registries.get_dataset(dataset)


class RayTuneTrainer(Trainer):
    """A Ray Tune trial: one job, in a fresh worker, reported to the scheduler.

    Overrides no step. A pruning scheduler gets the :class:`TuneReport`
    callback, which validates after every epoch outside the clock; FIFO
    reads none of that — validating each epoch was work only the ray rows of
    an HPO experiment paid, in the one configuration that compares directly
    with seq, mp and the unified model — so its trials train to the end,
    evaluate once and report the final figures.
    """

    def __init__(self, opts: UnitOptions, *, evaluate_each_epoch: bool) -> None:
        super().__init__(opts, callbacks=[TuneReport()] if evaluate_each_epoch else ())

    def run_trial(self, unit: Unit) -> None:
        """Train the trial and report it to Ray Tune."""
        if any(cb.per_epoch for cb in self.callbacks):
            state = self.setup(unit)
            self.fire("on_train_begin", state)
            self.train_epochs(state)
            return
        [row] = self.run(unit)
        report_to_tune(
            unit.job.epochs - 1,
            row["total_time_s"],
            row["vram_steady_mb"],
            total_samples=row["total_samples"],
            val_loss=row["final_val_loss"],
            val_acc=row["final_val_acc"],
            train_loss=row["final_train_loss"],
            train_acc=row["final_train_acc"],
        )


# ── 3. Transport ─────────────────────────────────────────────────────────────


def _tune_trainable(config: dict[str, Any]) -> None:
    """What Ray Tune calls in each trial's worker."""
    opts = UnitOptions(**config["opts"])
    trainer = RayTuneTrainer(opts, evaluate_each_epoch=config["evaluate_each_epoch"])
    trainer.run_trial(Unit.from_dict(config["unit"]))


# ── 4. Profiling ─────────────────────────────────────────────────────────────
# What `fugue profile` measures for this strategy and no other: the head node's
# RAM and an actor's, which the layout charges instead of a plain process's.
# The profiler's own pieces (the MemAvailable sampler, the page-cache drop,
# one profiled training run) are imported where they are used: importing the
# profiler configures logging, which a run must not pay for.


def profile_actor_n(
    cfg: dict[str, Any],
    gpu: int,
    n: int = 3,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Launch n Ray actors sequentially, each staying alive, to measure
    incremental RAM costs inside the Ray runtime.

    Because the Ray head already loaded torch/cuda before actor 1 starts,
    all actors typically pay the marginal cost (no cold-cache spike). This
    function verifies that empirically via the same delta approach as
    profile_subprocess_n.

    Returns:
        Dict with ram_first_mb, ram_marginal_mb, vram_peak_mb, epoch_s,
        costs_mb list, and ram_ray_init_mb.
    """
    import ray

    from fugue.profiling import profile_resources as prof

    mem_before_ray = get_available_ram_mb()

    was_init = ray.is_initialized()
    if not was_init:
        ray.init(**ray_init_kwargs(log_to_driver=False))

    mem_after_init = get_available_ram_mb()

    # Drop page cache after ray.init so actor1 measures a true cold-start cost.
    # ray.init overhead is captured separately via mem_before_ray / mem_after_init.
    dropped = prof._drop_page_cache()
    if not dropped:
        print(
            "    [warn] drop_caches failed (no root?) — first actor cost may be underestimated"
        )
    baseline = get_available_ram_mb()
    if baseline is None:
        raise RuntimeError("Cannot read /proc/meminfo after ray.init")

    gpu_frac = 1.0 / n

    @ray.remote(num_gpus=gpu_frac, num_cpus=0.5)
    class _ProfileActorN:
        def run(self, cfg: dict, gpu: int, compile_: bool, mode: str) -> dict:
            return prof.profile_one(cfg, gpu, compile_=compile_, compile_mode=mode)

    actors = []
    mem_samples: list[float] = []
    first_result: dict[str, Any] | None = None

    for _ in range(n):
        actor = _ProfileActorN.remote()  # type: ignore[attr-defined]
        actors.append(actor)
        result = ray.get(actor.run.remote(cfg, gpu, compile_, compile_mode))
        if first_result is None:
            first_result = result
        time.sleep(0.5)
        mem_samples.append(get_available_ram_mb() or baseline)

    for actor in actors:
        ray.kill(actor)

    if not was_init:
        ray.shutdown()

    costs, ram_marginal = prof._compute_marginal_costs(baseline, mem_samples)
    assert first_result is not None
    out: dict[str, Any] = {
        "costs_mb": [round(c, 1) for c in costs],
        "ram_first_mb": round(costs[0], 1),
        "ram_marginal_mb": round(ram_marginal, 1),
        "vram_peak_mb": first_result["vram_peak_mb"],
        "epoch_s": first_result["epoch_s"],
    }

    if mem_before_ray is not None and mem_after_init is not None:
        out["ram_ray_init_mb"] = round(max(0.0, mem_before_ray - mem_after_init), 1)

    return out


def profile_concurrent(
    cfg: dict[str, Any],
    gpu: int,
    n: int = 3,
    compile_: bool = False,
    compile_mode: str = DEFAULT_COMPILE_MODE,
) -> dict[str, Any]:
    """
    Profile RAM by launching n Ray actors CONCURRENTLY and measuring peak.

    All n actors train simultaneously (including compilation for compile_=True).
    A continuous prof._MemSampler captures the minimum MemAvailable during the full
    concurrent training window — this is the true peak including:
      - n compiled models' .so files mapped in parallel
      - n sets of triton daemons coexisting during compilation
      - concurrent activation/gradient memory during backward passes

    Per-actor cost = (baseline − min_MemAvailable) / n

    For compiled jobs, simultaneous execution produces higher memory pressure
    than profiling one actor at a time can capture.

    Returns:
        Dict with ram_per_actor_mb, vram_peak_mb, epoch_s, n_actors.
    """
    import ray

    from fugue.profiling import profile_resources as prof

    RayStrategy.setup_env()
    was_init = ray.is_initialized()
    if not was_init:
        ray.init(**ray_init_kwargs(log_to_driver=False))

    # Baseline after ray.init — this is the production starting state.
    # (drop_caches is not useful here: Ray head keeps PyTorch in RSS.)
    baseline = get_available_ram_mb()
    if baseline is None:
        raise RuntimeError("Cannot read /proc/meminfo")

    gpu_frac = 1.0 / n

    @ray.remote(num_gpus=gpu_frac, num_cpus=0.5)
    class _ConcurrentActor:
        def run(self, cfg: dict, gpu: int, compile_: bool, mode: str) -> dict:
            return prof.profile_one(cfg, gpu, compile_=compile_, compile_mode=mode)

    actors = [_ConcurrentActor.remote() for _ in range(n)]  # type: ignore[attr-defined]

    # Launch all actors simultaneously; sampler runs during concurrent training.
    sampler = prof._MemSampler(interval_s=0.1).start()
    refs = [actor.run.remote(cfg, gpu, compile_, compile_mode) for actor in actors]
    results = ray.get(refs)  # blocks until all n actors finish
    sampler.stop()

    for actor in actors:
        ray.kill(actor)
    if not was_init:
        ray.shutdown()

    min_mem = sampler.min_observed
    if min_mem is None:
        min_mem = get_available_ram_mb() or baseline
    total_drop = max(0.0, baseline - min_mem)
    ram_per_actor = total_drop / n

    first_result = results[0]
    return {
        "ram_per_actor_mb": round(ram_per_actor, 1),
        "total_drop_mb": round(total_drop, 1),
        "vram_peak_mb": first_result["vram_peak_mb"],
        "epoch_s": first_result["epoch_s"],
        "n_actors": n,
    }


def profile_head() -> float:
    """RAM of Ray's head node: the MemAvailable drop across ``ray.init``.

    With the executor's arguments, and nothing else started. What each actor
    costs is not measured here: ``ram_mb_ray`` already holds it, runtime
    included, because its baseline is taken after ``ray.init`` and before the
    actor exists. Needs a Ray that is not running yet.
    """
    import ray

    if ray.is_initialized():
        raise RuntimeError("Ray is already running: its head cannot be measured")
    RayStrategy.setup_env()
    gc.collect()
    time.sleep(0.3)
    before = get_available_ram_mb()
    ray.init(**ray_init_kwargs(log_to_driver=False))
    try:
        time.sleep(1.0)
        after = get_available_ram_mb()
    finally:
        ray.shutdown()
    if before is None or after is None:
        raise RuntimeError("Cannot read /proc/meminfo")
    return max(0.0, before - after)


# ============================================================
# Main
# ============================================================


def measure(
    configs: list[dict[str, Any]],
    args: argparse.Namespace,
    profiles: dict[str, dict[str, Any]],
    host: dict[str, Any],
    with_margin: Callable[[float | None], int | None],
) -> None:
    """What a Ray run costs beyond a plain process: the head node, then each
    pair inside real actors. ``fugue profile`` calls it, as the measurement
    this strategy declares (``Ray.measure`` in the catalog), after the
    measurements every strategy shares."""

    RayStrategy.setup_env()
    print("\n--- Ray head node ---\n")
    host["ram_ray_head_mb"] = with_margin(profile_head())
    print(f"  {HOST_KEY}.ram_ray_head_mb = {host['ram_ray_head_mb']}MB")
    print("\n--- Ray actor profiling ---\n")
    for i, cfg in enumerate(configs):
        key = Registries.pair_key(cfg["model"], cfg["dataset"])
        print(f"  [{i + 1}/{len(configs)}] {key}")

        print("    Ray base    ... ", end="", flush=True)
        r = profile_actor_n(cfg, args.gpu, n=args.n, compile_=False)
        ram_ray = math.ceil(r["ram_first_mb"] * args.margin)
        ram_ray_m = math.ceil(r["ram_marginal_mb"] * args.margin)
        init_mb = r.get("ram_ray_init_mb", 0)
        print(
            f"RAM first={ram_ray}MB  marginal={ram_ray_m}MB  (init={init_mb:.0f}MB)  costs={r['costs_mb']}"
        )

        # Ray compiled: use concurrent measurement — n actors train simultaneously
        # so the peak captures coexisting .so files, triton daemons, and
        # activation memory from parallel backward passes.
        # per_actor = (baseline − min_MemAvailable_during_concurrent_training) / n
        print("    Ray compiled... ", end="", flush=True)
        rc = profile_concurrent(
            cfg, args.gpu, n=args.n, compile_=True, compile_mode=args.compile_mode
        )
        ram_ray_c = math.ceil(rc["ram_per_actor_mb"] * args.margin)
        print(
            f"RAM per_actor={ram_ray_c}MB  (total_drop={rc['total_drop_mb']:.0f}MB, n={rc['n_actors']})"
        )

        # Invariant: Ray actor cost >= subprocess cost.
        # Ray-base first is unreliable (head keeps libs in RSS after drop_caches),
        # so clamp it to the subprocess floor.
        # Ray-compiled uses concurrent measurement — no clamping needed, it
        # measures the true concurrent peak directly.
        # Every ram_mb_ray* figure is the whole actor — its Python process,
        # Ray's core worker and the job — because its baseline is taken after
        # ray.init and before the actor starts. Only the head is apart.
        profiles[key]["ram_mb_ray"] = max(ram_ray, profiles[key]["ram_mb"])
        profiles[key]["ram_mb_ray_marginal"] = max(
            ram_ray_m, profiles[key]["ram_mb_marginal"]
        )
        profiles[key]["ram_mb_ray_compiled"] = max(
            ram_ray_c, profiles[key]["ram_mb_compiled"]
        )
        profiles[key]["ram_mb_ray_marginal_compiled"] = (
            None  # not used: executor forces uniform for compiled Ray
        )
