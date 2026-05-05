"""Execution strategies for benchmark experiments."""

from __future__ import annotations

import gc
import itertools
import multiprocessing as mp
import os
import queue as _queue
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from helpers.hardware import (
    GPUMonitor,
    HardwareInfo,
    get_available_ram_mb,
    get_free_vram_mb,
    optimize_cluster_layout,
)
from helpers.registries import Registries
from helpers.training import (
    JobSpec,
    TrainActor,
    TrainingManager,
)


def _vram_fits(required_mb: float, gpu_index: int, safety: float = 0.95) -> bool:
    """Whether ``required_mb`` is at most ``safety``× the free VRAM on ``gpu_index``.

    Returns True when NVML cannot be queried (no way to validate, optimistic
    behaviour matching the rest of the codebase).
    """
    free = get_free_vram_mb(gpu_index)
    if free is None:
        return True
    return required_mb <= free * safety


def _mps_ram(profile: dict, compile_mode: bool) -> float:
    """Return first-process RAM for MPS executor (cold page-cache cost)."""
    if compile_mode and "ram_mb_compiled" in profile:
        return profile["ram_mb_compiled"]
    return profile["ram_mb"]


def _mps_ram_marginal(profile: dict, compile_mode: bool) -> float | None:
    """Return marginal RAM for MPS executor (warm page-cache cost). None if not profiled."""
    if compile_mode:
        return profile.get("ram_mb_marginal_compiled", profile.get("ram_mb_marginal"))
    return profile.get("ram_mb_marginal")


def _ray_ram(profile: dict, compile_mode: bool) -> float:
    """Return first-actor RAM for Ray executor (cold cost). Falls back to subprocess profile."""
    if compile_mode:
        return profile.get(
            "ram_mb_ray_compiled", profile.get("ram_mb_compiled", profile["ram_mb"])
        )
    return profile.get("ram_mb_ray", profile["ram_mb"])


def _is_heterogeneous(jobs: list[JobSpec]) -> bool:
    """True when jobs span more than one (model, dataset) — i.e. multi_model."""
    if not jobs:
        return False
    head = (jobs[0].model.lower(), jobs[0].dataset)
    return any((j.model.lower(), j.dataset) != head for j in jobs)


def _aggregate_resource_profile(
    jobs: list[JobSpec],
    *,
    ram_fn,
    ram_marginal_fn,
) -> tuple[float, float, float | None]:
    """Aggregate VRAM/RAM across jobs for parallel execution.

    Returns ``(vram_mb_total, ram_first_mb, ram_marginal_mb)``:

    * ``vram_mb_total`` — sum of per-job VRAM (all jobs co-resident).
    * ``ram_first_mb`` — max cold RAM across (model, dataset) profiles.
      Conservative: when the first process happens to spawn the heaviest
      model, that is what dominates the cold page-cache footprint.
    * ``ram_marginal_mb`` — max marginal RAM across profiles, or ``None``
      if any profile lacks the marginal entry.

    The aggregation degrades to the homogeneous single-profile case when
    every job shares the same key.
    """
    profiles = [Registries.PROFILES[f"{j.model.lower()}__{j.dataset}"] for j in jobs]
    compile_mode = jobs[0].compile
    vram_total = sum(p["vram_mb"] for p in profiles)
    ram_first = max(ram_fn(p, compile_mode) for p in profiles)
    marginals = [ram_marginal_fn(p, compile_mode) for p in profiles]
    ram_marginal = max(marginals) if all(m is not None for m in marginals) else None
    return vram_total, ram_first, ram_marginal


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


class ExecutionStrategy(ABC):
    """Abstract base class for execution strategies."""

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

    @staticmethod
    def _build_group_metrics(
        group_id: str,
        executor: str,
        results: list[dict[str, Any]],
        T_group: float,
        K: int,
        gpu_group: dict[str, Any],
        eff_parallel: int,
        effective_nw: int,
        compile: bool = False,
        scheduler: str | None = None,
    ) -> dict[str, Any]:
        """Build the group-level metrics dict from a completed parallel run."""
        total_samples = sum(r.get("total_samples", 0) for r in results)
        throughput_group = total_samples / T_group if T_group > 0 else 0.0
        return {
            "group_id": group_id,
            "T_group": T_group,
            "total_samples": total_samples,
            "throughput_group": throughput_group,
            "energy_group": gpu_group.get("energy_j"),
            "gpu_util_mean": gpu_group.get("gpu_util_mean"),
            "gpu_util_max": gpu_group.get("gpu_util_max"),
            "vram_peak_mb": gpu_group.get("vram_peak_mb"),
            "K": K,
            "executor": executor,
            "compile": compile,
            "max_parallel": eff_parallel,
            "num_workers": effective_nw,
            "scheduler": scheduler,
        }


class SequentialExecutor(ExecutionStrategy):
    """Execute jobs sequentially on a single GPU."""

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs sequentially on a single GPU.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        group_id = f"seq_{uuid.uuid4().hex[:8]}"
        effective_nw = os.cpu_count() or 0
        t0 = time.perf_counter()
        results = [
            TrainingManager.train_one(
                job, gpu_index=gpu_index, seed=seed + i, num_workers=None
            )
            for i, job in enumerate(jobs)
        ]
        T_group = time.perf_counter() - t0

        # Aggregate metrics
        total_samples = sum(r.get("total_samples", 0) for r in results)
        energy_group = sum(r.get("energy_j", 0) or 0 for r in results)
        throughput_group = total_samples / T_group if T_group > 0 else 0.0
        group_metrics = {
            "group_id": group_id,
            "T_group": T_group,
            "total_samples": total_samples,
            "throughput_group": throughput_group,
            "energy_group": energy_group,
            "K": len(jobs),
            "executor": "seq",
            "compile": jobs[0].compile if jobs else False,
            "num_workers": effective_nw,
        }
        return results, group_metrics


class MPSExecutor(ExecutionStrategy):
    """Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing."""

    @staticmethod
    def setup_env() -> None:
        """Configure PyTorch and TorchInductor env vars for multi-process MPS execution.

        Sets memory fragmentation mitigation and shared compilation cache so that
        concurrent MPS workers don't each recompile from scratch. Call this before
        spawning worker subprocesses (or at the top of each worker).
        """
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
        os.environ.setdefault(
            "TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor")
        )

    @staticmethod
    def _mp_worker(
        job: JobSpec,
        gpu_index: int,
        seed: int,
        num_workers: int | None,
        eff_parallel: int,
        out_q: mp.Queue,
    ) -> None:
        """
        Worker process: train one job and send result to queue.

        Args:
            job: JobSpec instance to train
            gpu_index: CUDA device index
            seed: Random seed for this job
            num_workers: Number of DataLoader workers
            eff_parallel: Number of concurrent MPS clients (used to set SM thread percentage)
            out_q: Queue for sending results back to parent
        """
        try:
            MPSExecutor.setup_env()
            os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(100 // eff_parallel)
            res = TrainingManager.train_one(
                job,
                gpu_index=gpu_index,
                seed=seed,
                num_workers=num_workers,
                monitor_gpu=False,
            )
            out_q.put(("ok", res))
        except Exception as e:
            out_q.put(("err", {"job_id": job.job_id, "error": repr(e)}))

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing.
        Concurrency and DataLoader workers are jointly optimised via optimize_cluster_layout.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        from helpers.mps import MPSManager

        if not jobs:
            raise ValueError("No jobs to execute")
        group_id = f"mp_{uuid.uuid4().hex[:8]}"
        mps_was_started = False

        if MPSManager.start(gpu_index=gpu_index):
            mps_was_started = True
        else:
            raise RuntimeError("MPS start failed, aborting multiprocessing execution")

        # Jointly optimise parallel jobs and DataLoader workers for this hardware
        K = len(jobs)
        if _is_heterogeneous(jobs):
            # Use the heaviest per-job profile as a conservative slot cost; the
            # estimator picks max_parallel under that assumption, and lighter
            # jobs simply leave VRAM/RAM headroom unused at runtime.
            profiles = [
                Registries.PROFILES[f"{j.model.lower()}__{j.dataset}"] for j in jobs
            ]
            vram_per_job = max(p["vram_mb"] for p in profiles)
            ram_per_job = max(_mps_ram(p, jobs[0].compile) for p in profiles)
            marginals = [_mps_ram_marginal(p, jobs[0].compile) for p in profiles]
            ram_marginal = (
                max(marginals) if all(m is not None for m in marginals) else None
            )
        else:
            profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
            vram_per_job = profile["vram_mb"]
            ram_per_job = _mps_ram(profile, jobs[0].compile)
            ram_marginal = _mps_ram_marginal(profile, jobs[0].compile)
        layout = optimize_cluster_layout(
            vram_mb=vram_per_job,
            ram_mb=ram_per_job,
            gpu_index=gpu_index,
            max_jobs=K,
            ram_marginal_mb=ram_marginal,
        )
        eff_parallel = layout["jobs"]
        effective_nw = layout["workers"]
        if eff_parallel < K:
            print(f"  [INFO] Pooling {K} jobs with max_parallel={eff_parallel}")

        try:
            # Use spawn context to avoid inheriting CUDA state
            ctx = mp.get_context("spawn")
            q: mp.Queue = ctx.Queue()

            # Group-level GPU monitor (device-wide metrics for the whole group)
            group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
            group_mon.start()

            # Measure wall-clock time for entire parallel group
            t0 = time.perf_counter()

            results: list[dict[str, Any]] = []

            # Pool: stream jobs through eff_parallel concurrent slots.
            # A new process is launched as soon as any slot frees up,
            # eliminating the idle time caused by batch-level stragglers.
            pending = list(enumerate(jobs))  # (seed_offset, job)
            launched = 0
            all_procs: list[mp.context.SpawnProcess] = []
            running_procs: list[mp.context.SpawnProcess] = []

            def _launch(idx: int) -> None:
                nonlocal launched
                i, job = pending[idx]
                p = ctx.Process(
                    target=self._mp_worker,
                    args=(job, gpu_index, seed + i, effective_nw, eff_parallel, q),
                )
                p.start()
                all_procs.append(p)
                running_procs.append(p)
                launched += 1

            # Seed the pool
            while launched < min(eff_parallel, K):
                _launch(launched)

            while len(results) < K:
                try:
                    tag, payload = q.get(timeout=1.0)
                    results.append(payload)
                    # Prune finished processes and fill the freed slot
                    running_procs[:] = [p for p in running_procs if p.is_alive()]
                    if launched < K:
                        _launch(launched)
                except _queue.Empty:
                    running_procs[:] = [p for p in running_procs if p.is_alive()]
                    if not running_procs:
                        # All active processes died; drain any remaining results
                        while True:
                            try:
                                _, payload = q.get_nowait()
                                results.append(payload)
                            except _queue.Empty:
                                break
                        break

            for p in all_procs:
                p.join(timeout=3)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1)

            gc.collect()

            T_group = time.perf_counter() - t0
            group_mon.stop()
            gpu_group = group_mon.summary()

            group_metrics = self._build_group_metrics(
                group_id,
                "mp",
                results,
                T_group,
                K,
                gpu_group,
                eff_parallel,
                effective_nw,
                compile=jobs[0].compile if jobs else False,
            )
            return results, group_metrics
        finally:
            if mps_was_started:
                MPSManager.stop()


class RayExecutor(ExecutionStrategy):
    """
    Executor using Ray for parallel training.

    All workloads (ensemble, CV, HPO) use the same ActorPool path:
    eff_parallel pre-warmed actors share CUDA context and dataset,
    with greedy scheduling via ActorPool.
    """

    _RAY_WORKER_OVERHEAD_MB: float = 150  # Per-worker RAM overhead

    @staticmethod
    def setup_env() -> None:
        """Configure env vars for Ray actor execution.

        Sets PyTorch memory fragmentation mitigation, shared compilation cache,
        and Ray logging/rotation settings. Must be called before ray.init() so
        all actors inherit these settings.
        """
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
        os.environ.setdefault(
            "TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/torchinductor")
        )
        os.environ.setdefault("RAY_DEDUP_LOGS", "0")
        os.environ.setdefault("RAY_AIR_NEW_OUTPUT", "0")
        os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
        os.environ.setdefault("RAY_memory_usage_threshold", "0.95")
        os.environ["RAY_ROTATION_MAX_BYTES"] = "1000"
        os.environ["RAY_ROTATION_BACKUP_COUNT"] = "0"

    def __init__(self, scheduler: str = "fifo") -> None:
        """Args:
        scheduler: Ray Tune trial scheduler for HPO runs.
                   Supported values: fifo, asha, median, hyperband.
        """
        self._scheduler = scheduler

    def _estimate_parallelism(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        head_overhead_mb: float,
    ) -> tuple[int, int, int]:
        """
        Two-pass estimation of (eff_parallel, effective_nw, cpu_per_trial).

        Each pass uses optimize_cluster_layout to jointly optimise parallel jobs
        and DataLoader workers. The first pass uses head overhead only; the second
        pass adds per-worker overhead derived from the preliminary concurrency level.

        Heterogeneous jobs (multi_model) use the heaviest per-job VRAM/RAM as a
        conservative slot cost; lighter jobs leave headroom unused at runtime.
        """
        K = len(jobs)
        if _is_heterogeneous(jobs):
            profiles = [
                Registries.PROFILES[f"{j.model.lower()}__{j.dataset}"] for j in jobs
            ]
            vram_per_job = max(p["vram_mb"] for p in profiles)
            ram_per_job = max(_ray_ram(p, jobs[0].compile) for p in profiles)
            marginals = [_ray_ram_marginal(p, jobs[0].compile) for p in profiles]
            ram_marginal = (
                max(marginals) if all(m is not None for m in marginals) else None
            )
        else:
            profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
            vram_per_job = profile["vram_mb"]
            ram_per_job = _ray_ram(profile, jobs[0].compile)
            ram_marginal = _ray_ram_marginal(profile, jobs[0].compile)

        # Pass 1: estimate per-worker overhead using uncapped hardware max
        preliminary_layout = optimize_cluster_layout(
            vram_mb=vram_per_job,
            ram_mb=ram_per_job,
            gpu_index=gpu_index,
            ray_overhead_mb=head_overhead_mb,
            ram_marginal_mb=ram_marginal,
        )
        total_overhead_mb = (
            head_overhead_mb + preliminary_layout["jobs"] * self._RAY_WORKER_OVERHEAD_MB
        )
        # Pass 2: re-optimise with full overhead and cap at K so spare headroom
        # goes to DataLoader workers instead of phantom extra jobs
        final_layout = optimize_cluster_layout(
            vram_mb=vram_per_job,
            ram_mb=ram_per_job,
            gpu_index=gpu_index,
            ray_overhead_mb=total_overhead_mb,
            max_jobs=K,
            ram_marginal_mb=ram_marginal,
        )
        eff_parallel = final_layout["jobs"]
        effective_nw = final_layout["workers"]
        cpu_per_trial = max(1, (os.cpu_count() or 4) // eff_parallel)
        return eff_parallel, effective_nw, cpu_per_trial

    def _execute_tasks(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        effective_nw: int,
        eff_parallel: int,
        cpu_per_trial: int,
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
        prewarm_ds = None if _is_heterogeneous(jobs) else jobs[0].dataset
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
        from ray.tune.schedulers import (
            ASHAScheduler,
            FIFOScheduler,
            HyperBandScheduler,
            MedianStoppingRule,
        )

        name = name.lower()
        if name == "fifo":
            return FIFOScheduler()
        elif name == "asha":
            return ASHAScheduler(
                metric="val_loss",
                mode="min",
                max_t=max_epochs,
                grace_period=grace_period,
                reduction_factor=2,
            )
        elif name == "median":
            return MedianStoppingRule(
                metric="val_loss",
                mode="min",
                grace_period=grace_period,
            )
        elif name == "hyperband":
            return HyperBandScheduler(
                metric="val_loss",
                mode="min",
                max_t=max_epochs,
            )
        else:
            raise ValueError(
                f"Unknown scheduler '{name}'. Supported: fifo, asha, median, hyperband"
            )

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

        from helpers.training import HpoTrainable

        max_epochs = jobs[0].epochs
        grace_period = max(2, max_epochs // 2)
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
            },
            tune_config=tune.TuneConfig(scheduler=tune_scheduler, num_samples=1),
            run_config=tune.RunConfig(
                name=f"hpo_{uuid.uuid4().hex[:8]}",
                storage_path="/tmp/ray_tune",
                verbose=0,
                log_to_file=False,
            ),
        )
        result_grid = tuner.fit()
        return [self._build_result_from_tune(r) for r in result_grid]

    @staticmethod
    def _build_result_from_tune(tune_result) -> dict[str, Any]:
        """Convert a Ray Tune Result to the standard benchmark result dict."""
        metrics = tune_result.metrics or {}
        config = tune_result.config or {}
        job_dict = config.get("job_dict", {})
        epochs_run = int(metrics.get("epoch", 0)) + 1
        max_epochs = job_dict.get("epochs", epochs_run)
        early_stopped = epochs_run < max_epochs
        total_time_s = float(metrics.get("total_time_s", 0.0))
        total_samples = int(metrics.get("total_samples", 0))
        throughput_sps = total_samples / total_time_s if total_time_s > 0 else 0.0
        return {
            "job_id": job_dict.get("job_id"),
            "exp_id": job_dict.get("exp_id"),
            "config": {
                "dataset": job_dict.get("dataset"),
                "model": job_dict.get("model"),
                "batch_size": job_dict.get("batch_size"),
                "epochs": job_dict.get("epochs"),
                "lr": job_dict.get("lr"),
                "amp": job_dict.get("amp"),
            },
            "compile": job_dict.get("compile", False),
            "total_time_s": total_time_s,
            "total_samples": total_samples,
            "throughput_sps": throughput_sps,
            "gpu_util_mean": None,
            "gpu_util_max": None,
            "vram_peak_mb": None,
            "energy_j": None,
            "final_train_loss": None,
            "final_train_acc": None,
            "final_val_loss": metrics.get("val_loss"),
            "final_val_acc": metrics.get("val_acc"),
            "gpu_samples": [],
            "env": HardwareInfo.get_env_info(gpu_index=0),
            "seed": job_dict.get("seed"),
            "early_stopped": early_stopped,
            "epochs_run": epochs_run,
        }

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs using Ray.

        All workloads use the ActorPool path. Concurrency and DataLoader
        workers are jointly optimised via optimize_cluster_layout.
        """
        RayExecutor.setup_env()

        import ray

        if not jobs:
            raise ValueError("No jobs to execute")

        group_id = f"ray_{uuid.uuid4().hex[:8]}"
        K = len(jobs)

        _ram_before_mb = get_available_ram_mb()
        if _ram_before_mb is None:
            raise RuntimeError(
                "Cannot read /proc/meminfo — Ray head overhead cannot be measured"
            )
        _obj_store_mb = 78  # Ray minimum; job dicts are ~1KB each
        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=_obj_store_mb * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=True,
            include_dashboard=False,
        )
        _ram_after_mb = get_available_ram_mb()
        if _ram_after_mb is None:
            raise RuntimeError(
                "Cannot read /proc/meminfo after ray.init — head overhead cannot be measured"
            )
        _measured_head_mb = max(50.0, _ram_before_mb - _ram_after_mb)
        try:
            eff_parallel, effective_nw, cpu_per_trial = self._estimate_parallelism(
                jobs, gpu_index, _measured_head_mb
            )
            if eff_parallel < K:
                print(f"  [INFO] {K} jobs, max_parallel={eff_parallel}")

            group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
            group_mon.start()
            t0 = time.perf_counter()

            exp_type = Registries.RUNS.get(jobs[0].exp_id, {}).get("type")
            if exp_type == "hpo":
                print(f"  [ray] scheduler={self._scheduler}")
                results = self._execute_hpo(
                    jobs, gpu_index, seed, effective_nw, eff_parallel, self._scheduler
                )
            else:
                results = self._execute_tasks(
                    jobs, gpu_index, seed, effective_nw, eff_parallel, cpu_per_trial
                )

            T_group = time.perf_counter() - t0
            group_mon.stop()
            gpu_group = group_mon.summary()

            group_metrics = self._build_group_metrics(
                group_id,
                "ray",
                results,
                T_group,
                K,
                gpu_group,
                eff_parallel,
                effective_nw,
                compile=jobs[0].compile if jobs else False,
                scheduler=self._scheduler if exp_type == "hpo" else None,
            )
            return results, group_metrics
        finally:
            ray.shutdown()
            import shutil

            shutil.rmtree("/tmp/ray", ignore_errors=True)


class UnifiedNNExecutor(ExecutionStrategy):
    """Framework-level executor: train multiple models in a single process / CUDA context.

    Two paths, dispatched on the experiment ``type`` registered in ``Registries.RUNS``:

    * ``ensemble`` → POC-style ``MultiModel`` wrapper: a single forward over N
      sub-models on the same batch, sum-of-losses backward, one optimizer.
    * ``cv`` / ``hpo`` → paper UnifiedNN style: each sub-model owns its loaders
      and optimizer, round-robin batches inside the same process (Phase 2).

    When the combined VRAM of all jobs would exceed the free VRAM, jobs are
    chunked into sub-groups that fit and the sub-groups are run sequentially —
    same pooling pattern as ``MPSExecutor`` when ``eff_parallel < K``.
    """

    def __init__(self, features=None):
        """Args:
        features: Ablation flags (``UnifiedNNFeatures``) controlling which
                  UnifiedNN extensions are enabled.  Defaults to ``full()``
                  i.e. every extension on (current production behaviour).
        """
        from experiments.unifiednn import UnifiedNNFeatures

        self._features = features if features is not None else UnifiedNNFeatures.full()

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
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

        from experiments.unifiednn import (
            UnifiedTrainerEnsemble,
            UnifiedTrainerHomogeneous,
            UnifiedTrainerPerModel,
            group_by_homogeneity,
        )

        K_total = len(jobs)
        profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
        ram = _mps_ram(profile, jobs[0].compile)
        exp_type = Registries.RUNS.get(jobs[0].exp_id, {}).get("type")

        # Heterogeneous (multi_model) totals — each job carries its own profile.
        all_profiles = [
            Registries.PROFILES[f"{j.model.lower()}__{j.dataset}"] for j in jobs
        ]
        het_vram_total = sum(p["vram_mb"] for p in all_profiles)
        het_ram_max = max(_mps_ram(p, jobs[0].compile) for p in all_profiles)

        # Build the execution plan: list of (sub_jobs, num_workers, trainer).
        # Different paths populate it differently; _execute_subgrouped iterates it.
        plan: list[tuple[list[JobSpec], int, Any]] = []

        match exp_type:
            case "ensemble":
                # All K sub-models in one process / one MultiModel.
                layout = optimize_cluster_layout(
                    vram_mb=profile["vram_mb"] * K_total,
                    ram_mb=ram,
                    gpu_index=gpu_index,
                    max_jobs=1,
                )
                plan.append((jobs, layout["workers"], UnifiedTrainerEnsemble.run))
            case "cv" | "hpo":
                # Partition jobs by structural compatibility, then pool:
                #   * fusable (buckets of size >= 2): handed to the
                #     Homogeneous trainer in one call.  When >1 fusable
                #     bucket exists, the trainer interleaves their batches
                #     in a single outer loop so kernels of different
                #     buckets overlap on CUDA streams instead of running
                #     sequentially.
                #   * loners (buckets of size 1): pooled into one Per-model
                #     round-robin pass.  Wrapping a single sub-model in a
                #     MultiModel adds streams + dispatch overhead with no
                #     kernel-overlap benefit.
                buckets = group_by_homogeneity(jobs)
                fusable_buckets = [b for b in buckets if len(b) >= 2]
                fusable_jobs = [j for b in fusable_buckets for j in b]
                loners = [b[0] for b in buckets if len(b) == 1]

                sizes = [len(b) for b in fusable_buckets]
                if fusable_jobs and loners:
                    print(
                        f"  [unifiednn] mixed plan: {K_total} jobs → "
                        f"homogeneous buckets {sizes} (interleaved) + "
                        f"{len(loners)} loner(s) in a per-model round-robin"
                    )
                elif fusable_jobs:
                    if len(fusable_buckets) == 1:
                        print(
                            f"  [unifiednn] homogeneous: {K_total} jobs → "
                            f"1 bucket {sizes} (fused forward)"
                        )
                    else:
                        print(
                            f"  [unifiednn] homogeneous: {K_total} jobs → "
                            f"{len(fusable_buckets)} buckets {sizes} (interleaved fused forwards)"
                        )
                else:
                    print(
                        f"  [unifiednn] per-model fallback "
                        f"({K_total} sub-models, all structurally distinct → round-robin)"
                    )

                if fusable_jobs:
                    # All fusable sub-models share one outer loop and live
                    # in VRAM together → charge K_fusable × vram_mb to the
                    # estimator.  Before committing to that, verify they
                    # actually fit: if not, fall back to running each bucket
                    # sequentially (each bucket is by construction the
                    # minimum unit of homogeneity, so it fits on its own).
                    fits_all = _vram_fits(
                        profile["vram_mb"] * len(fusable_jobs), gpu_index
                    )
                    if fits_all:
                        layout_f = optimize_cluster_layout(
                            vram_mb=profile["vram_mb"] * len(fusable_jobs),
                            ram_mb=ram,
                            gpu_index=gpu_index,
                            max_jobs=1,
                        )
                        plan.append(
                            (
                                fusable_jobs,
                                layout_f["workers"],
                                UnifiedTrainerHomogeneous.run,
                            )
                        )
                    else:
                        print(
                            f"  [unifiednn] interleaved fusables would need "
                            f"{profile['vram_mb'] * len(fusable_jobs):.0f} MB of VRAM — "
                            f"falling back to sequential buckets"
                        )
                        for b in fusable_buckets:
                            layout_b = optimize_cluster_layout(
                                vram_mb=profile["vram_mb"] * len(b),
                                ram_mb=ram,
                                gpu_index=gpu_index,
                                max_jobs=1,
                            )
                            plan.append(
                                (b, layout_b["workers"], UnifiedTrainerHomogeneous.run)
                            )

                if loners:
                    layout_l = optimize_cluster_layout(
                        vram_mb=profile["vram_mb"],
                        ram_mb=ram,
                        gpu_index=gpu_index,
                        max_jobs=len(loners),
                    )
                    plan.append(
                        (loners, layout_l["workers"], UnifiedTrainerPerModel.run)
                    )
            case "multi_model":
                # Heterogeneous workload: every job differs in (model, dataset,
                # batch_size) → no homogeneity bucket of size >= 2 is possible,
                # so the per-model round-robin trainer is the only viable path.
                # VRAM/RAM use the aggregate across ALL co-resident sub-models.
                print(
                    f"  [unifiednn] multi_model: {K_total} heterogeneous sub-models "
                    f"→ per-model round-robin (Phase 2 fallback)"
                )
                if not _vram_fits(het_vram_total, gpu_index):
                    raise RuntimeError(
                        f"UnifiedNN multi_model: aggregate VRAM "
                        f"{het_vram_total:.0f} MB exceeds free VRAM on GPU {gpu_index}"
                    )
                layout_m = optimize_cluster_layout(
                    vram_mb=het_vram_total,
                    ram_mb=het_ram_max,
                    gpu_index=gpu_index,
                    max_jobs=1,
                )
                plan.append((jobs, layout_m["workers"], UnifiedTrainerPerModel.run))
            case _:
                raise ValueError(
                    f"UnifiedNNExecutor: unknown experiment type '{exp_type}' "
                    f"for {jobs[0].exp_id}"
                )

        return self._execute_subgrouped(jobs, gpu_index, seed, plan)

    def _execute_subgrouped(
        self,
        all_jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        plan: list[tuple[list[JobSpec], int, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Run each (bucket, num_workers, trainer) tuple in ``plan`` sequentially
        and aggregate group metrics.

        Each tuple represents one structurally-coherent group of sub-models.
        Buckets share the single GPUMonitor and the single CUDA context — only
        the model/loader/optimizer state is reset between buckets.
        """
        group_id = f"unn_{uuid.uuid4().hex[:8]}"
        K_total = len(all_jobs)

        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        group_mon.start()
        t0 = time.perf_counter()

        # Bucketing reorders jobs, so a sequential seed_offset would assign
        # job j_2 a seed of seed+0 inside its bucket instead of seed+2 like
        # mp/ray do. Map each job back to its original index for reproducible
        # cross-executor comparisons.
        original_idx = {id(j): i for i, j in enumerate(all_jobs)}

        results: list[dict[str, Any]] = []
        for bucket, nw, trainer in plan:
            seeds = [seed + original_idx[id(j)] for j in bucket]
            sg_results, _ = trainer(
                bucket, gpu_index, seeds, nw, features=self._features
            )
            results.extend(sg_results)
            gc.collect()

        T_group = time.perf_counter() - t0
        group_mon.stop()
        gpu_group = group_mon.summary()

        # Group-level metrics report the largest bucket as max_parallel
        # (peak co-resident sub-models) and the workers used for it.
        biggest = max(plan, key=lambda p: len(p[0]))
        K_eff = len(biggest[0])
        num_workers = biggest[1]

        metrics = self._build_group_metrics(
            group_id,
            "unifiednn",
            results,
            T_group,
            K_total,
            gpu_group,
            K_eff,
            num_workers,
            compile=all_jobs[0].compile,
        )
        # Ablation provenance: tag the group row with the feature config so
        # downstream analysis can compare full vs baseline vs single-feature
        # runs without needing the CLI flags.
        metrics["unn_features"] = self._features.to_csv_str()
        return results, metrics
