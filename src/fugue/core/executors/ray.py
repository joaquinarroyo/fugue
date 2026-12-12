"""Ray execution strategy."""

from __future__ import annotations

import itertools
import math
import os
import shutil
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch.utils.data import DataLoader

from fugue.core.executors.base import ExecutionStrategy
from fugue.helpers.hardware import (
    GPUMonitor,
    HardwareInfo,
    gpu_compute_mode,
)
from fugue.helpers.registries import Registries
from fugue.helpers.runtime_env import scratch_dir
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.helpers.splitting import Splitter
from fugue.helpers.training import JobSpec, TrainingManager
from fugue.helpers.utils import Utils


def _uses_trial_scheduler(workload: str | None) -> bool:
    """Whether this workload's jobs are trials of one search.

    Asked of the workload instead of testing for the "hpo" slug, which is how
    an executor came to name a workload it should not know about.
    """
    from fugue.core.workloads import workload_class

    try:
        return workload_class(workload).uses_trial_scheduler
    except ValueError:
        return False


class RayExecutor(ExecutionStrategy):
    """
    Executor using Ray for parallel training.

    Two paths, chosen by the workload: those whose jobs are trials of one
    search (``uses_trial_scheduler``) run under Ray Tune, so a scheduler can
    stop the ones going worse; every other workload runs on an ActorPool of
    eff_parallel pre-warmed actors with greedy scheduling.
    """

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
        """All workloads: eff_parallel pre-warmed actors share CUDA context
        and dataset across all K jobs, eliminating per-job cold-start overhead."""
        import ray
        from ray.util import ActorPool

        job_dicts = [
            TrainingManager.job_to_ray_dict(job, seed + i, gpu_index)
            for i, job in enumerate(jobs)
        ]
        RemoteActor = ray.remote(TrainActor).options(
            num_gpus=1.0 / eff_parallel, num_cpus=0.5
        )
        K = len(jobs)
        # Heterogeneous workloads (multi_model) populate the actor's dataset
        # cache lazily on the first run() call.  For homogeneous workloads we
        # pre-load the single dataset to keep the warm-actor optimisation.
        prewarm_ds = None if RayExecutor._is_heterogeneous(jobs) else jobs[0].dataset
        actors = [
            RemoteActor.remote(prewarm_ds, gpu_index, effective_nw, eff_parallel, K)
            for _ in range(eff_parallel)
        ]
        pool = ActorPool(actors)
        try:
            # Greedy scheduling: seed the pool, then fill each freed slot
            # immediately with the next job instead of round-robin assignment.
            results: list[dict[str, Any]] = []
            pending = iter(job_dicts)
            in_flight = 0
            for jd in itertools.islice(pending, eff_parallel):
                pool.submit(lambda a, jd=jd: a.run.remote(jd), jd)
                in_flight += 1
            for jd in pending:
                results.append(pool.get_next_unordered())
                in_flight -= 1
                pool.submit(lambda a, jd=jd: a.run.remote(jd), jd)
                in_flight += 1
            while in_flight > 0:
                results.append(pool.get_next_unordered())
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

        judged = {"metric": "val_loss", "mode": "min"}
        makers: dict[str, Callable[[], Any]] = {
            "fifo": lambda: schedulers.FIFOScheduler(),
            "asha": lambda: schedulers.ASHAScheduler(
                max_t=max_epochs,
                grace_period=grace_period,
                reduction_factor=2,
                **judged,
            ),
            "median": lambda: schedulers.MedianStoppingRule(
                grace_period=grace_period, **judged
            ),
            "hyperband": lambda: schedulers.HyperBandScheduler(
                max_t=max_epochs, **judged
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
        job_dicts = [
            TrainingManager.job_to_ray_dict(j, seed + i, gpu_index)
            for i, j in enumerate(jobs)
        ]

        tune_scheduler = self._make_tune_scheduler(scheduler, max_epochs, grace_period)

        tuner = tune.Tuner(
            tune.with_resources(
                HpoTrainable(),
                resources={"gpu": 1.0 / eff_parallel, "cpu": 0.5},
            ),
            param_space={
                "job_dict": tune.grid_search(job_dicts),
                "num_workers": effective_nw,
                "eff_parallel": eff_parallel,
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
            job_id = (tune_result.config or {}).get("job_dict", {}).get("job_id", "?")
            raise RuntimeError(f"Ray Tune trial {job_id} failed: {error}")
        metrics = tune_result.metrics or {}
        # The seed the trial ran with, and its split_id, which is the trial id.
        job, seed, _ = TrainingManager.ray_dict_to_job(tune_result.config["job_dict"])
        return TrainingManager.job_result(
            job,
            seed=seed,
            pid=metrics.get("pid"),
            total_time_s=float(metrics.get("total_time_s", 0.0)),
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
            vram_steady_mb=metrics.get("vram_steady_mb"),
            # The card this ran on, not device 0: hardcoded, every HPO row of a
            # `--gpu 1` run recorded the name, driver and VRAM of a card it
            # never touched.
            env=HardwareInfo.get_env_info(gpu_index=gpu_index),
            epochs_run=int(metrics.get("epoch", 0)) + 1,
        )

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs using Ray.

        Dispatches to the Tune path or the ActorPool one depending on whether
        the workload's jobs are trials of a single search. Concurrency and
        DataLoader workers are jointly optimised via optimize_cluster_layout.
        """
        RayExecutor.setup_env()

        import ray

        if not jobs:
            raise ValueError("No jobs to execute")

        # Ray opens one CUDA context per worker, which EXCLUSIVE_PROCESS
        # forbids. A GPU left in that mode by an interrupted MPS run fails
        # here in a way that looks like a bug in this executor. The
        # precondition is fatal, so fail on it rather than warn and then bury
        # the cause under a wall of actor tracebacks — once per cell, with the
        # remedy on the last line.
        if gpu_compute_mode(gpu_index) == "EXCLUSIVE_PROCESS":
            raise RuntimeError(
                f"GPU {gpu_index} is in EXCLUSIVE_PROCESS, which lets only one "
                "process hold a CUDA context, so Ray workers cannot start. "
                f"Run: nvidia-smi -i {gpu_index} -c DEFAULT"
            )

        group_id = self.new_group_id()
        K = len(jobs)

        # The head's RAM is a cost of the group, so it comes from the profile
        # like every other cost; it is recorded with the row so a narrow
        # layout can be traced back to the figure it was planned with. Blank
        # when the profile is incomplete and nothing was charged.
        budget = self.profile_budget(jobs)
        head_overhead_mb = (
            float(budget.host["ram_ray_head_mb"]) if budget is not None else None
        )
        eff_parallel, effective_nw = self.layout_for(jobs, gpu_index, budget)

        _obj_store_mb = 78  # Ray minimum; job dicts are ~1KB each
        # Its own session directory, so removing it below cannot take another
        # Ray session's. Kept short: Ray puts unix sockets in it, and their
        # paths are limited to 107 characters.
        ray_tmp = scratch_dir() / "ray"
        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        ray.init(
            _temp_dir=str(ray_tmp),
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=_obj_store_mb * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=True,
            include_dashboard=False,
        )
        try:
            if eff_parallel < K:
                print(f"  [INFO] {K} jobs, max_parallel={eff_parallel}")

            group_mon.start()
            t0 = time.perf_counter()

            scheduled = _uses_trial_scheduler(self.workload)
            if scheduled:
                print(f"  [ray] scheduler={self._scheduler}")
                results = self._execute_hpo(
                    jobs, gpu_index, seed, effective_nw, eff_parallel, self._scheduler
                )
            else:
                results = self._execute_tasks(
                    jobs, gpu_index, seed, effective_nw, eff_parallel
                )

            T_group = time.perf_counter() - t0
            group_mon.stop()
            gpu_group = group_mon.summary()

            return results, self.finish(
                jobs,
                results,
                group_id=group_id,
                T_group=T_group,
                units=eff_parallel,
                workers=effective_nw,
                gpu_group=gpu_group,
                K=K,
                # Declared in this executor's spec as ``records``; only a run
                # that schedules trials has one to report.
                scheduler=self._scheduler if scheduled else None,
                # The other one is the head's RAM the layout charged, from
                # the profile's `_host` section.
                head_overhead_mb=head_overhead_mb,
            )
        finally:
            group_mon.stop()
            ray.shutdown()
            for leftover in (ray_tmp, scratch_dir() / "ray_tune"):
                shutil.rmtree(leftover, ignore_errors=True)


# ── Ray actor ─────────────────────────────────────────────────────────────────


def _worker_process_setup(gpu_index: int) -> None:
    """What a Ray worker needs to train like an MPS process does.

    * Determinism: the driver's choice reaches workers only through the
      environment (see ``Utils.apply_inherited_determinism``).
    * The card: a worker resolves its own profiles, and device 0 is not
      necessarily the one this run is on.
    * Intra-op threads: Ray pins ``OMP_NUM_THREADS`` from the actor's
      ``num_cpus`` (0.5 -> 1 thread). An MPS process, a fresh interpreter, gets
      torch's default instead -- which the launching process recorded in
      ``FUGUE_INTRAOP_THREADS`` before anything changed it.

    No per-process memory cap: no other executor has one, and it changed what
    the caching allocator keeps and so the VRAM peak recorded.
    """
    Utils.apply_inherited_determinism()
    Registries.use_gpu(gpu_index)
    threads = os.environ.get("FUGUE_INTRAOP_THREADS")
    if threads:
        torch.set_num_threads(int(threads))


class TrainActor:
    """Pre-warmed Ray actor for ensemble/CV jobs.

    CUDA context, dataset, and DataLoader workers are initialised once in
    __init__ and reused across run() calls, eliminating per-job cold-start
    overhead (~200–700 ms on first CUDA init + dataset I/O).
    """

    def __init__(
        self,
        dataset_name: str | None,
        gpu_index: int,
        num_workers: int,
        eff_parallel: int,
        k_jobs: int = 1,
    ) -> None:
        # ── Process setup (once) ──────────────────────────────────────
        _worker_process_setup(gpu_index)
        self.device, self.device_type = Utils.get_device(gpu_index)
        # Benchmark mode unless this run asked for determinism, which
        # Utils.set_seed has already recorded in cudnn.deterministic:
        # assigning True unconditionally made the request a no-op.
        torch.backends.cudnn.benchmark = not torch.backends.cudnn.deterministic

        # ── Datasets (lazy, keyed by name) ────────────────────────────
        # Homogeneous workloads pre-load the only dataset they will see;
        # heterogeneous (multi_model) workloads pass dataset_name=None and
        # let run() populate the cache on demand.
        self._datasets: dict[str, tuple[Any, Any, int, tuple]] = {}
        if dataset_name is not None:
            train_ds, test_ds, n_classes, in_shape = Registries.get_dataset(
                dataset_name
            )
            self._datasets[dataset_name] = (train_ds, test_ds, n_classes, in_shape)

        # ── Reused params ─────────────────────────────────────────────
        self.num_workers = num_workers
        self.eff_parallel = eff_parallel
        self.gpu_index = gpu_index

        # ── DataLoader LRU cache ──────────────────────────────────────
        # Greedy scheduling means a fast actor may occasionally see more
        # distinct splits than ceil(K / P), causing an LRU eviction and
        # DataLoader re-creation (~50-100 ms).  This is acceptable: the
        # cap keeps persistent_workers processes bounded (2 * nw per entry).
        self._max_cached: int = math.ceil(k_jobs / eff_parallel)
        self._loader_cache: dict[tuple, tuple[DataLoader, DataLoader]] = {}
        self._loader_lru: list[tuple] = []  # oldest-first

    def _get_or_create_loaders(
        self,
        job: JobSpec,
        train_subset,
        val_subset,
        seed: int,
    ) -> tuple[DataLoader, DataLoader]:
        """Return cached (train, val) DataLoaders, creating them on miss.

        Uses an LRU eviction policy bounded by ``_max_cached`` entries so
        persistent-worker processes don't pile up across CV folds.
        """
        cache_key = (job.batch_size, id(train_subset), id(val_subset))

        if cache_key in self._loader_cache:
            self._loader_lru.remove(cache_key)
            self._loader_lru.append(cache_key)
            return self._loader_cache[cache_key]

        # Evict oldest entry when at capacity
        while len(self._loader_cache) >= self._max_cached:
            evict_key = self._loader_lru.pop(0)
            del self._loader_cache[evict_key]

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset,
            val_subset,
            job.batch_size,
            self.num_workers,
            self.device,
            seed,
            drop_last=job.drop_last,
        )
        self._loader_cache[cache_key] = (train_loader, val_loader)
        self._loader_lru.append(cache_key)
        return train_loader, val_loader

    def run(self, job_dict: dict) -> dict:
        job, seed, _ = TrainingManager.ray_dict_to_job(job_dict)
        Utils.set_seed(seed)

        if job.dataset not in self._datasets:
            ds, test, n_cls, ishape = Registries.get_dataset(job.dataset)
            self._datasets[job.dataset] = (ds, test, n_cls, ishape)
        train_ds, test_ds, n_classes, in_shape = self._datasets[job.dataset]

        train_subset, val_subset, train_eval = Splitter.resolve(
            train_ds, test_ds, job.split
        )

        model: torch.nn.Module = Registries.get_model(
            job.model,
            n_classes=n_classes,
            in_shape=in_shape,
            dataset=job.dataset,
        ).to(self.device)
        model = TrainingManager.maybe_compile(model, job, self.device)

        train_loader, val_loader = self._get_or_create_loaders(
            job, train_subset, val_subset, seed
        )

        train_size = TrainingManager.trained_samples(train_loader, len(train_subset))
        (
            total_time_s,
            train_metrics,
            val_metrics,
            steady_vram_mb,
        ) = TrainingManager._run_training_loop(
            job,
            model,
            train_loader,
            val_loader,
            self.device,
            self.device_type,
            train_eval_loader=TrainingManager.make_eval_loader(
                train_eval, job.batch_size, self.num_workers, self.device, seed
            ),
        )

        result = TrainingManager.job_result(
            job,
            seed=seed,
            pid=os.getpid(),
            total_time_s=total_time_s,
            total_samples=train_size * job.epochs,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            vram_steady_mb=steady_vram_mb,
            env=HardwareInfo.get_env_info(gpu_index=self.gpu_index),
        )

        # Free per-job objects; dataset and CUDA context stay alive in actor
        del model

        return result


# ── Ray Tune trainable ────────────────────────────────────────────────────────


class HpoTrainable:
    """Ray Tune trainable for HPO with per-epoch metric reporting.

    Implemented as a callable class following the project's class-based convention.
    Ray Tune accepts any callable as a trainable, so this is passed directly to
    ``tune.with_resources(HpoTrainable(), ...)``.

    Expected config keys:
        job_dict:     serialized JobSpec (from job_to_ray_dict)
        num_workers:  DataLoader worker count
        eff_parallel: concurrency level (used for CUDA memory fraction)
    """

    def __call__(self, config: dict) -> None:
        import ray.train

        job, seed, gpu_index = TrainingManager.ray_dict_to_job(config["job_dict"])
        num_workers: int = config["num_workers"]

        _worker_process_setup(gpu_index)
        Utils.set_seed(seed)
        device, device_type = Utils.get_device(gpu_index)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        # Benchmark mode unless this run asked for determinism, which
        # Utils.set_seed has already recorded in cudnn.deterministic:
        # assigning True unconditionally made the request a no-op.
        torch.backends.cudnn.benchmark = not torch.backends.cudnn.deterministic

        train_ds, test_ds, n_classes, in_shape = Registries.get_dataset(job.dataset)
        train_subset, val_subset, train_eval = Splitter.resolve(
            train_ds, test_ds, job.split
        )

        model: torch.nn.Module = Registries.get_model(
            job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
        ).to(device)
        model = TrainingManager.maybe_compile(model, job, device)

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset,
            val_subset,
            job.batch_size,
            num_workers,
            device,
            seed,
            drop_last=job.drop_last,
        )

        train_size = TrainingManager.trained_samples(train_loader, len(train_subset))

        def report(
            epoch: int, seconds: float, steady: float | None, **metrics: float
        ) -> None:
            ray.tune.report(
                {
                    **metrics,
                    "epoch": epoch,
                    "total_time_s": seconds,
                    "total_samples": train_size * (epoch + 1),
                    "vram_steady_mb": steady,
                    "pid": os.getpid(),
                }
            )

        # A pruning scheduler decides from the validation of every epoch. FIFO
        # reads none of it: validating each epoch was work only the ray rows of
        # an HPO experiment paid, in the one configuration that compares
        # directly with seq, mp and the unified model, which train every trial
        # to the end and evaluate once.
        if config.get("evaluate_each_epoch", True):

            def validate(epoch: int, seconds: float, steady: float | None) -> None:
                val = TrainingManager._evaluate(
                    model, val_loader, device, task=job.task, amp=job.amp
                )
                report(epoch, seconds, steady, val_loss=val["loss"], val_acc=val["acc"])

            TrainingManager.train_epochs(
                job, model, train_loader, device, device_type, after_epoch=validate
            )
            return

        seconds, train, val, steady = TrainingManager._run_training_loop(
            job,
            model,
            train_loader,
            val_loader,
            device,
            device_type,
            train_eval_loader=TrainingManager.make_eval_loader(
                train_eval, job.batch_size, num_workers, device, seed
            ),
        )
        report(
            job.epochs - 1,
            seconds,
            steady,
            val_loss=val["loss"],
            val_acc=val["acc"],
            train_loss=train["loss"],
            train_acc=train["acc"],
        )
