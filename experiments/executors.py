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

import torch

from helpers.hardware import (
    GPUMonitor,
    get_available_ram_mb,
    get_process_rss_mb,
    optimize_cluster_layout,
)
from helpers.registries import Registries
from helpers.training import (
    JobSpec,
    TrainActor,
    TrainingManager,
    job_to_ray_dict,
    ray_dict_to_job,
)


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
            "max_parallel": eff_parallel,
            "num_workers": effective_nw,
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
            "num_workers": effective_nw,
        }
        return results, group_metrics


class MPSExecutor(ExecutionStrategy):
    """Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing."""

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
        profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
        spawn_baseline_mb = get_process_rss_mb()
        layout = optimize_cluster_layout(
            vram_mb=profile["vram_mb"],
            ram_mb=profile["ram_mb"] + spawn_baseline_mb,
            gpu_index=gpu_index,
            max_jobs=K,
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
            )
            return results, group_metrics
        finally:
            if mps_was_started:
                MPSManager.stop()


class RayExecutor(ExecutionStrategy):
    """
    Executor using Ray for parallel training.

    Dispatches to two different Ray APIs based on workload type:
    - Ensemble / CV  → ray.remote tasks (Ray Core): K independent jobs submitted
      as futures; Ray auto-queues them using fractional GPU allocation.
    - HPO            → ray.tune grid search (Ray Tune): native hyperparameter
      search with per-trial resource management.
    """

    _RAY_HEAD_OVERHEAD_MB: float = 400  # Ray head only (tasks path)
    _TUNE_HEAD_OVERHEAD_MB: float = 700  # Ray head + Tune dashboard
    _RAY_WORKER_OVERHEAD_MB: float = 150  # Per-worker RAM overhead

    @staticmethod
    def _is_hpo(jobs: list[JobSpec]) -> bool:
        """Return True if jobs represent an HPO sweep (varying lr or batch_size)."""
        return len({(j.lr, j.batch_size) for j in jobs}) > 1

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
        """
        K = len(jobs)
        profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
        spawn_baseline_mb = get_process_rss_mb()
        ram_per_job = profile["ram_mb"] + spawn_baseline_mb

        # Pass 1: estimate per-worker overhead using uncapped hardware max
        preliminary_layout = optimize_cluster_layout(
            vram_mb=profile["vram_mb"],
            ram_mb=ram_per_job,
            gpu_index=gpu_index,
            ray_overhead_mb=head_overhead_mb,
        )
        total_overhead_mb = (
            head_overhead_mb + preliminary_layout["jobs"] * self._RAY_WORKER_OVERHEAD_MB
        )
        # Pass 2: re-optimise with full overhead and cap at K so spare headroom
        # goes to DataLoader workers instead of phantom extra jobs
        final_layout = optimize_cluster_layout(
            vram_mb=profile["vram_mb"],
            ram_mb=ram_per_job,
            gpu_index=gpu_index,
            ray_overhead_mb=total_overhead_mb,
            max_jobs=K,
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
        """Ensemble / CV path: eff_parallel pre-warmed actors share CUDA context
        and dataset across all K jobs, eliminating per-job cold-start overhead."""
        import ray
        from ray.util import ActorPool

        job_dicts = [
            job_to_ray_dict(job, seed + i, gpu_index) for i, job in enumerate(jobs)
        ]
        RemoteActor = ray.remote(TrainActor).options(
            num_gpus=1.0 / eff_parallel, num_cpus=0.5
        )
        K = len(jobs)
        actors = [
            RemoteActor.remote(
                jobs[0].dataset, gpu_index, effective_nw, eff_parallel, K
            )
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

    def _execute_tune(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        effective_nw: int,
        eff_parallel: int,
        cpu_per_trial: int,
    ) -> list[dict[str, Any]]:
        """
        HPO path: run all trials via Ray Tune grid search.

        Each trial corresponds to one (lr, batch_size, ...) combination.
        Tune manages concurrency via resources_per_trial and max_concurrent_trials.
        """
        from ray import tune
        from ray.tune import FailureConfig, RunConfig

        job_dicts = [
            job_to_ray_dict(job, seed + i, gpu_index) for i, job in enumerate(jobs)
        ]
        job_dict_by_id = {d["job_id"]: d for d in job_dicts}
        K = len(jobs)

        # Process-level cache: a local TrainActor is created once per Tune
        # worker process and reused across trials (reuse_actors=True).
        # This eliminates per-trial cold-start: dataset loading, CUDA context
        # init, and DataLoader worker spawning happen only once.
        _actor_cache: dict[str, TrainActor] = {}

        def _trainable(config):
            job_dict = config["job_dict"]
            job, _, trial_gpu = ray_dict_to_job(job_dict)
            if "actor" not in _actor_cache:
                _actor_cache["actor"] = TrainActor(
                    dataset_name=job.dataset,
                    gpu_index=trial_gpu,
                    num_workers=effective_nw,
                    eff_parallel=eff_parallel,
                    k_jobs=K,
                )
            return _actor_cache["actor"].run(job_dict)

        tuner = tune.Tuner(
            tune.with_resources(
                _trainable,
                resources={"cpu": 0.5, "gpu": 1.0 / eff_parallel},
            ),
            param_space={"job_dict": tune.grid_search(job_dicts)},
            tune_config=tune.TuneConfig(
                max_concurrent_trials=eff_parallel,
                reuse_actors=True,
            ),
            run_config=RunConfig(
                storage_path="/tmp/ray_results",
                verbose=0,
                failure_config=FailureConfig(fail_fast=True),
            ),
        )
        result_grid = tuner.fit()

        if result_grid.num_errors > 0:
            raise RuntimeError(f"Ray Tune had {result_grid.num_errors} failed trial(s)")

        # Ray overwrites result["config"] with its own trial config;
        # rebuild it from the original job_dict.
        _skip = {
            "config",
            "time_this_iter_s",
            "done",
            "training_iteration",
            "trial_id",
            "date",
            "timestamp",
            "time_total_s",
            "pid",
            "hostname",
            "node_ip",
            "time_since_restore",
            "iterations_since_restore",
            "experiment_id",
            "experiment_tag",
        }
        results = []
        for i in range(len(result_grid)):
            result = result_grid[i]
            metrics = result.metrics or {}
            if "job_id" in metrics:
                row = {k: v for k, v in metrics.items() if k not in _skip}
                jd = job_dict_by_id.get(row["job_id"], {})
                row["config"] = {
                    "dataset": jd.get("dataset"),
                    "model": jd.get("model"),
                    "batch_size": jd.get("batch_size"),
                    "epochs": jd.get("epochs"),
                    "lr": jd.get("lr"),
                    "amp": jd.get("amp"),
                }
                results.append(row)
        return results

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs using Ray.

        Detects workload type and dispatches to ray.remote tasks (ensemble/CV)
        or Ray Tune grid search (HPO). Concurrency and DataLoader workers are
        jointly optimised via optimize_cluster_layout.
        """
        os.environ.setdefault("RAY_DEDUP_LOGS", "0")
        os.environ.setdefault("RAY_AIR_NEW_OUTPUT", "0")
        os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
        os.environ["RAY_memory_usage_threshold"] = "0.90"
        os.environ["RAY_ROTATION_MAX_BYTES"] = "1000"
        os.environ["RAY_ROTATION_BACKUP_COUNT"] = "0"

        import ray

        if not jobs:
            raise ValueError("No jobs to execute")

        group_id = f"ray_{uuid.uuid4().hex[:8]}"
        K = len(jobs)
        is_hpo = self._is_hpo(jobs)

        _ram_before_mb = get_available_ram_mb() or 4096.0
        _obj_store_mb = 78  # Ray minimum; job dicts are ~1KB each
        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=_obj_store_mb * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=False,
            include_dashboard=False,
        )
        _ram_after_mb = get_available_ram_mb()
        if _ram_after_mb is not None:
            _measured_head_mb = max(50.0, _ram_before_mb - _ram_after_mb)
            _measured_tune_mb = _measured_head_mb + 300.0
        else:
            _measured_head_mb = self._RAY_HEAD_OVERHEAD_MB
            _measured_tune_mb = self._TUNE_HEAD_OVERHEAD_MB
        try:
            head_overhead_mb = _measured_tune_mb if is_hpo else _measured_head_mb
            eff_parallel, effective_nw, cpu_per_trial = self._estimate_parallelism(
                jobs, gpu_index, head_overhead_mb
            )
            if eff_parallel < K:
                mode_label = "HPO/Tune" if is_hpo else "tasks"
                print(f"  [INFO] {K} jobs, max_parallel={eff_parallel} ({mode_label})")

            group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
            group_mon.start()
            t0 = time.perf_counter()

            if is_hpo:
                results = self._execute_tune(
                    jobs, gpu_index, seed, effective_nw, eff_parallel, cpu_per_trial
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
            )
            return results, group_metrics
        finally:
            ray.shutdown()
            import shutil

            shutil.rmtree("/tmp/ray", ignore_errors=True)
            shutil.rmtree("/tmp/ray_results", ignore_errors=True)


class UnifiedNNExecutor(ExecutionStrategy):
    """Not yet implemented - placeholder for future executor that uses UnifiedNN for dynamic scheduling."""

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        UnifiedNN executor - not yet implemented.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        raise NotImplementedError("UnifiedNN executor not implemented")
