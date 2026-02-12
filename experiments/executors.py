"""Execution strategies for benchmark experiments."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue as _queue
import time
import uuid
from typing import Any, Dict, List, Tuple

from helpers.hardware import GPUMonitor, estimate_max_parallel
from helpers.mps import MPSManager
from helpers.registries import Registries
from helpers.train_core import JobSpec, train_one


def exec_sequential(
    jobs: List[JobSpec],
    gpu_index: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute jobs sequentially.

    Returns:
        (individual_results, group_metrics)

    group_metrics contains:
        - group_id: unique identifier
        - T_group: wall-clock time for entire group (sum of individual times)
        - total_samples: sum of all samples processed
        - throughput_group: total_samples / T_group
        - energy_group: sum of individual energy estimates
        - K: number of jobs
        - executor: "seq"
    """
    group_id = f"seq_{uuid.uuid4().hex[:8]}"

    t0 = time.perf_counter()
    results = [
        train_one(job, gpu_index=gpu_index, seed=seed + i) for i, job in enumerate(jobs)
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


def exec_multiproc(
    jobs: List[JobSpec],
    gpu_index: int,
    seed: int,
    num_workers: int | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute jobs in parallel using multiprocessing + CUDA MPS.

    MPS is always enabled to allow efficient GPU time-slicing between
    concurrent training processes.
    num_workers: DataLoader workers per job (None = env var / auto).

    Concurrency is automatically estimated from available CPU, RAM, and VRAM
    via estimate_max_parallel(). Jobs are batched when necessary.

    Returns:
        (individual_results, group_metrics)

    group_metrics contains:
        - group_id: unique identifier
        - T_group: wall-clock time (parallel makespan)
        - total_samples: sum of all samples processed
        - throughput_group: total_samples / T_group
        - energy_group: sum of individual energy estimates
        - K: number of jobs
        - executor: "mp"
        - max_parallel: concurrency limit used (auto-estimated)
    """
    if not jobs:
        raise ValueError("No jobs to execute")
    group_id = f"mp_{uuid.uuid4().hex[:8]}"
    mps_was_started = False

    if MPSManager.start(gpu_index=gpu_index):
        mps_was_started = True
    else:
        print("Warning: Failed to start MPS, continuing without it")

    # Determine effective concurrency limit from available resources
    K = len(jobs)
    profile = Registries._PROFILES[jobs[0].model.lower()]
    effective_nw = (
        num_workers if num_workers is not None else min(4, (os.cpu_count() or 2))
    )
    eff_parallel = min(
        K,
        estimate_max_parallel(
            vram_mb=profile["vram_mb"],
            ram_mb=profile["ram_mb"],
            num_workers=effective_nw,
            gpu_index=gpu_index,
        ),
    )
    if eff_parallel < K:
        print(f"  [INFO] Batching {K} jobs with max_parallel={eff_parallel}")

    def _worker(
        job: JobSpec,
        gpu_index: int,
        seed: int,
        num_workers: int | None,
        out_q: mp.Queue,
    ) -> None:
        """Worker process: train one job and send result to queue."""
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

    try:
        # Use spawn context to avoid inheriting CUDA state
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()

        # Group-level GPU monitor (device-wide metrics for the whole group)
        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        group_mon.start()

        # Measure wall-clock time for entire parallel group
        t0 = time.perf_counter()

        results: List[Dict[str, Any]] = []

        # Launch jobs in batches of eff_parallel
        for batch_start in range(0, K, eff_parallel):
            batch_jobs = list(enumerate(jobs))[batch_start : batch_start + eff_parallel]
            batch_size = len(batch_jobs)

            procs = []
            for i, job in batch_jobs:
                p = ctx.Process(
                    target=_worker, args=(job, gpu_index, seed + i, num_workers, q)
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


def exec_ray(
    jobs: List[JobSpec],
    gpu_index: int,
    seed: int,
    num_workers: int | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute jobs using Ray Tune (runtime-level).

    Ray manages resource allocation and scheduling. Uses the same
    concurrency estimator as exec_multiproc for fair comparison.

    Without CUDA MPS, GPU contexts are serialized by the driver,
    limiting actual concurrency despite Ray's scheduling.
    """
    # Silence Ray warnings and noisy logs before import
    os.environ.setdefault("RAY_DEDUP_LOGS", "0")
    os.environ.setdefault("RAY_AIR_NEW_OUTPUT", "0")
    os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")

    import ray
    from ray import tune

    if not jobs:
        raise ValueError("No jobs to execute")

    group_id = f"ray_{uuid.uuid4().hex[:8]}"

    # Initialize Ray
    ray.init(
        num_cpus=os.cpu_count() or 4,
        num_gpus=1,
        ignore_reinit_error=True,
        logging_level="error",
        configure_logging=True,
    )

    try:
        K = len(jobs)
        effective_nw = (
            num_workers if num_workers is not None else min(4, (os.cpu_count() or 2))
        )

        # Use same estimator as multiproc for fair comparison
        profile = Registries._PROFILES[jobs[0].model.lower()]
        eff_parallel = min(
            K,
            estimate_max_parallel(
                vram_mb=profile["vram_mb"],
                ram_mb=profile["ram_mb"],
                num_workers=effective_nw,
                gpu_index=gpu_index,
            ),
        )

        # Calculate CPU allocation to not create artificial bottleneck
        total_cpus = os.cpu_count() or 4
        cpu_per_trial = max(1, total_cpus // eff_parallel)

        if eff_parallel < K:
            print(f"  [INFO] Batching {K} jobs with max_parallel={eff_parallel}")

        # Convert JobSpec to dict for Ray serialization
        def job_to_dict(job: JobSpec, trial_seed: int, gpu_idx: int) -> Dict:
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
                "seed": trial_seed,
                "gpu_index": gpu_idx,
            }

        def dict_to_job(d: Dict) -> Tuple[JobSpec, int, int]:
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
            )
            return job, d["seed"], d["gpu_index"]

        # Ray trainable function
        def train_ray_trial(config):
            job, trial_seed, trial_gpu = dict_to_job(config["job_dict"])
            result = train_one(
                job,
                gpu_index=trial_gpu,
                seed=trial_seed,
                num_workers=effective_nw,
                monitor_gpu=False,
            )
            return result

        # Prepare configs
        job_dicts = [
            job_to_dict(job, seed + i, gpu_index) for i, job in enumerate(jobs)
        ]

        # Group-level GPU monitor (device-wide metrics for the whole group)
        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        group_mon.start()

        # Measure wall-clock time
        t0 = time.perf_counter()

        # Run with Ray
        analysis = tune.run(
            train_ray_trial,
            config={
                "job_dict": tune.grid_search(job_dicts),
            },
            resources_per_trial={
                "cpu": cpu_per_trial,
                "gpu": 1.0 / eff_parallel,
            },
            verbose=0,
            raise_on_failed_trial=True,
            storage_path="/tmp/ray_results",
        )

        T_group = time.perf_counter() - t0
        group_mon.stop()
        gpu_group = group_mon.summary()

        # Extract results (filter Ray metadata)
        # Ray overwrites result["config"] with its own trial config,
        # so we rebuild it from the original job_dict.
        job_dict_by_id = {d["job_id"]: d for d in job_dicts}
        results = []
        for trial in analysis.trials:
            if trial.last_result and "job_id" in trial.last_result:
                result = {
                    k: v
                    for k, v in trial.last_result.items()
                    if k
                    not in [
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
                    ]
                }
                # Re-inject config from original JobSpec (Ray overwrites it)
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

        # Aggregate metrics (GPU data from group-level monitor)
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


def exec_unifiednn(
    jobs: List[JobSpec],
    gpu_index: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """UnifiedNN executor - not implemented."""
    raise NotImplementedError("UnifiedNN executor not implemented")
