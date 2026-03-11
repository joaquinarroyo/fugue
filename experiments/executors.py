"""Execution strategies for benchmark experiments."""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import queue as _queue
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from helpers.hardware import GPUMonitor, _get_process_rss_mb, estimate_max_parallel
from helpers.registries import Registries
from helpers.training import JobSpec, train_one


class ExecutionStrategy(ABC):
    """Abstract base class for execution strategies."""

    @abstractmethod
    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        num_workers: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute a list of jobs using a specific execution strategy.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility
            num_workers: Number of DataLoader workers per job (None for auto-detect)

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        ...


class SequentialExecutor(ExecutionStrategy):
    """Execute jobs sequentially on a single GPU."""

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        num_workers: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs sequentially on a single GPU.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility
            num_workers: Number of DataLoader workers per job (None for auto-detect)
        Returns:
            Tuple of (results list, group_metrics dict)
        """
        group_id = f"seq_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        results = [
            train_one(job, gpu_index=gpu_index, seed=seed + i, num_workers=num_workers)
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
        out_q: mp.Queue,
    ) -> None:
        """
        Worker process: train one job and send result to queue.

        Args:
            job: JobSpec instance to train
            gpu_index: CUDA device index
            seed: Random seed for this job
            num_workers: Number of DataLoader workers
            out_q: Queue for sending results back to parent
        """
        try:
            res = train_one(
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
        num_workers: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs in parallel using multiprocessing with CUDA MPS for GPU time-slicing.
        Concurrency is auto-estimated from CPU, RAM, and VRAM.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility
            num_workers: DataLoader workers per job (None for auto-detect)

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

        # Determine effective concurrency limit from available resources
        K = len(jobs)
        profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
        effective_nw = (
            num_workers if num_workers is not None else min(4, (os.cpu_count() or 2))
        )
        spawn_baseline_mb = _get_process_rss_mb()
        eff_parallel = min(
            K,
            estimate_max_parallel(
                vram_mb=profile["vram_mb"],
                ram_mb=profile["ram_mb"] + spawn_baseline_mb,
                num_workers=effective_nw,
                gpu_index=gpu_index,
            ),
        )
        if eff_parallel < K:
            print(f"  [INFO] Batching {K} jobs with max_parallel={eff_parallel}")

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

            # Launch jobs in batches of eff_parallel
            for batch_start in range(0, K, eff_parallel):
                batch_jobs = list(enumerate(jobs))[
                    batch_start : batch_start + eff_parallel
                ]
                batch_size = len(batch_jobs)

                procs = []
                for i, job in batch_jobs:
                    p = ctx.Process(
                        target=self._mp_worker,
                        args=(job, gpu_index, seed + i, num_workers, q),
                    )
                    p.start()
                    procs.append(p)

                # Collect results for this batch
                remaining = batch_size
                poll_interval = 1.0

                while remaining > 0:
                    try:
                        tag, payload = q.get(timeout=poll_interval)
                        if tag == "ok":
                            results.append(payload)
                        else:
                            results.append(payload)
                        remaining -= 1
                    except _queue.Empty:
                        alive = any(p.is_alive() for p in procs)
                        if not alive:
                            while True:
                                try:
                                    _, payload = q.get_nowait()
                                    results.append(payload)
                                    remaining -= 1
                                except _queue.Empty:
                                    break
                            break

                for p in procs:
                    p.join(timeout=3)
                    if p.is_alive():
                        p.terminate()
                        p.join(timeout=1)

                gc.collect()

            T_group = time.perf_counter() - t0
            group_mon.stop()
            gpu_group = group_mon.summary()

            # Aggregate metrics (GPU data from group-level monitor)
            total_samples = sum(
                r.get("total_samples", 0) for r in results if "total_samples" in r
            )
            throughput_group = total_samples / T_group if T_group > 0 else 0.0
            group_metrics = {
                "group_id": group_id,
                "T_group": T_group,
                "total_samples": total_samples,
                "throughput_group": throughput_group,
                "energy_group": gpu_group.get("energy_j"),
                "gpu_util_mean": gpu_group.get("gpu_util_mean"),
                "gpu_util_max": gpu_group.get("gpu_util_max"),
                "vram_peak_mb": gpu_group.get("vram_peak_mb"),
                "K": K,
                "executor": "mp",
                "max_parallel": eff_parallel,
            }
            return results, group_metrics
        finally:
            if mps_was_started:
                MPSManager.stop()


# ── Ray module-level helpers ──────────────────────────────────────────────────
# Must be at module level so Ray can serialize them across worker processes.


def _job_to_ray_dict(job: JobSpec, seed: int, gpu_index: int) -> dict:
    """Serialize a JobSpec to a picklable dict for Ray tasks or Tune."""
    return {
        "job_id": job.job_id,
        "exp_id": job.exp_id,
        "dataset": job.dataset,
        "model": job.model,
        "batch_size": job.batch_size,
        "epochs": job.epochs,
        "lr": job.lr,
        "split": {
            "kind": job.split.kind,
            "split_id": job.split.split_id,
            "seed": job.split.seed,
            "k": job.split.k,
            "holdout": job.split.holdout,
        },
        "amp": job.amp,
        "optimizer": job.optimizer,
        "optimizer_kwargs": list(job.optimizer_kwargs),
        "task": job.task,
        "seed": seed,
        "gpu_index": gpu_index,
    }


def _ray_dict_to_job(d: dict) -> tuple[JobSpec, int, int]:
    """Deserialize a dict back to a (JobSpec, seed, gpu_index) tuple."""
    from helpers.splitting import SplitSpec

    job = JobSpec(
        job_id=d["job_id"],
        exp_id=d["exp_id"],
        dataset=d["dataset"],
        model=d["model"],
        batch_size=d["batch_size"],
        epochs=d["epochs"],
        lr=d["lr"],
        split=SplitSpec(**d["split"]),
        amp=d["amp"],
        optimizer=d.get("optimizer", "adamw"),
        optimizer_kwargs=tuple(tuple(p) for p in d.get("optimizer_kwargs", [])),
        task=d.get("task", "classification"),
    )
    return job, d["seed"], d["gpu_index"]


def _ray_task_worker(job_dict: dict, num_workers: int | None) -> dict:
    """Module-level worker for ray.remote tasks (ensemble / CV)."""
    job, seed, gpu_index = _ray_dict_to_job(job_dict)
    return train_one(
        job,
        gpu_index=gpu_index,
        seed=seed,
        num_workers=num_workers,
        monitor_gpu=False,
    )


class RayExecutor(ExecutionStrategy):
    """
    Executor using Ray for parallel training.

    Dispatches to two different Ray APIs based on workload type:
    - Ensemble / CV  → ray.remote tasks (Ray Core): K independent jobs submitted
      as futures; Ray auto-queues them using fractional GPU allocation.
    - HPO            → ray.tune grid search (Ray Tune): native hyperparameter
      search with per-trial resource management.
    """

    _RAY_HEAD_OVERHEAD_MB: float = 400   # Ray head only (tasks path)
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
        effective_nw: int,
        head_overhead_mb: float,
    ) -> tuple[int, int]:
        """
        Two-pass estimation of (eff_parallel, cpu_per_trial).

        First pass uses head overhead only; second pass adds per-worker overhead
        for the preliminary concurrency level.
        """
        K = len(jobs)
        profile = Registries.PROFILES[f"{jobs[0].model.lower()}__{jobs[0].dataset}"]
        spawn_baseline_mb = _get_process_rss_mb()
        ram_per_job = profile["ram_mb"] + spawn_baseline_mb

        preliminary = estimate_max_parallel(
            vram_mb=profile["vram_mb"],
            ram_mb=ram_per_job,
            num_workers=effective_nw,
            gpu_index=gpu_index,
            ray_overhead_mb=head_overhead_mb,
        )
        total_overhead_mb = head_overhead_mb + preliminary * self._RAY_WORKER_OVERHEAD_MB
        eff_parallel = min(
            K,
            estimate_max_parallel(
                vram_mb=profile["vram_mb"],
                ram_mb=ram_per_job,
                num_workers=effective_nw,
                gpu_index=gpu_index,
                ray_overhead_mb=total_overhead_mb,
            ),
        )
        cpu_per_trial = max(1, (os.cpu_count() or 4) // eff_parallel)
        return eff_parallel, cpu_per_trial

    def _execute_tasks(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        effective_nw: int,
        eff_parallel: int,
        cpu_per_trial: int,
    ) -> list[dict[str, Any]]:
        """
        Ensemble / CV path: submit all jobs as ray.remote tasks.

        Ray schedules concurrency automatically: with num_gpus=1/eff_parallel per
        task, at most eff_parallel tasks run simultaneously on the single GPU.
        """
        import ray

        remote_fn = ray.remote(_ray_task_worker).options(
            num_gpus=1.0 / eff_parallel,
            num_cpus=cpu_per_trial,
        )
        job_dicts = [
            _job_to_ray_dict(job, seed + i, gpu_index) for i, job in enumerate(jobs)
        ]
        futures = [remote_fn.remote(jd, effective_nw) for jd in job_dicts]
        return ray.get(futures)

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

        job_dicts = [
            _job_to_ray_dict(job, seed + i, gpu_index) for i, job in enumerate(jobs)
        ]
        job_dict_by_id = {d["job_id"]: d for d in job_dicts}

        def _trainable(config):
            job, trial_seed, trial_gpu = _ray_dict_to_job(config["job_dict"])
            return train_one(
                job,
                gpu_index=trial_gpu,
                seed=trial_seed,
                num_workers=effective_nw,
                monitor_gpu=False,
            )

        analysis = tune.run(
            _trainable,
            config={"job_dict": tune.grid_search(job_dicts)},
            resources_per_trial={"cpu": cpu_per_trial, "gpu": 1.0 / eff_parallel},
            max_concurrent_trials=eff_parallel,
            verbose=0,
            raise_on_failed_trial=True,
            storage_path="/tmp/ray_results",
        )

        # Ray overwrites result["config"] with its own trial config;
        # rebuild it from the original job_dict.
        _skip = {
            "config", "time_this_iter_s", "done", "training_iteration", "trial_id",
            "date", "timestamp", "time_total_s", "pid", "hostname", "node_ip",
            "time_since_restore", "iterations_since_restore", "experiment_id",
            "experiment_tag",
        }
        results = []
        for trial in analysis.trials:
            if trial.last_result and "job_id" in trial.last_result:
                result = {k: v for k, v in trial.last_result.items() if k not in _skip}
                jd = job_dict_by_id.get(result["job_id"], {})
                result["config"] = {
                    "dataset": jd.get("dataset"),
                    "model": jd.get("model"),
                    "batch_size": jd.get("batch_size"),
                    "epochs": jd.get("epochs"),
                    "lr": jd.get("lr"),
                    "amp": jd.get("amp"),
                }
                results.append(result)
        return results

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        num_workers: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs using Ray.

        Detects workload type and dispatches to ray.remote tasks (ensemble/CV)
        or Ray Tune grid search (HPO).
        """
        os.environ.setdefault("RAY_DEDUP_LOGS", "0")
        os.environ.setdefault("RAY_AIR_NEW_OUTPUT", "0")
        os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")
        os.environ["RAY_memory_usage_threshold"] = "0.98"
        os.environ["RAY_ROTATION_MAX_BYTES"] = "1000"
        os.environ["RAY_ROTATION_BACKUP_COUNT"] = "0"

        import ray

        if not jobs:
            raise ValueError("No jobs to execute")

        group_id = f"ray_{uuid.uuid4().hex[:8]}"
        K = len(jobs)
        is_hpo = self._is_hpo(jobs)
        effective_nw = (
            num_workers if num_workers is not None else min(4, (os.cpu_count() or 2))
        )

        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=True,
            include_dashboard=False,
        )
        try:
            head_overhead_mb = (
                self._TUNE_HEAD_OVERHEAD_MB if is_hpo else self._RAY_HEAD_OVERHEAD_MB
            )
            eff_parallel, cpu_per_trial = self._estimate_parallelism(
                jobs, gpu_index, effective_nw, head_overhead_mb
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

            total_samples = sum(r.get("total_samples", 0) for r in results)
            throughput_group = total_samples / T_group if T_group > 0 else 0.0
            group_metrics = {
                "group_id": group_id,
                "T_group": T_group,
                "total_samples": total_samples,
                "throughput_group": throughput_group,
                "energy_group": gpu_group.get("energy_j"),
                "gpu_util_mean": gpu_group.get("gpu_util_mean"),
                "gpu_util_max": gpu_group.get("gpu_util_max"),
                "vram_peak_mb": gpu_group.get("vram_peak_mb"),
                "K": K,
                "executor": "ray",
                "max_parallel": eff_parallel,
            }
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
        num_workers: int | None = None,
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
