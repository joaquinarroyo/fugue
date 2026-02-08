"""Execution strategies for benchmark experiments."""

from __future__ import annotations

import time
import os
import uuid
import multiprocessing as mp
import queue as _queue
from typing import Any, Dict, List, Tuple

from helpers.train_core import JobSpec, train_one
from helpers.mps import MPSManager
from helpers.hardware import estimate_max_parallel
from helpers.registries import Registries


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
    results = [train_one(job, gpu_index=gpu_index, seed=seed + i) for i, job in enumerate(jobs)]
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


def _worker(job: JobSpec, gpu_index: int, seed: int, num_workers: int | None,
            out_q: mp.Queue) -> None:
    """Worker process: train one job and send result to queue."""
    try:
        res = train_one(job, gpu_index=gpu_index, seed=seed, num_workers=num_workers)
        out_q.put(("ok", res))
    except Exception as e:
        out_q.put(("err", {"job_id": job.job_id, "error": repr(e)}))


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
    effective_nw = num_workers if num_workers is not None else min(4, (os.cpu_count() or 2))
    eff_parallel = min(K, estimate_max_parallel(
        vram_mb=profile["vram_mb"],
        ram_mb=profile["ram_mb"],
        num_workers=effective_nw,
        gpu_index=gpu_index,
    ))
    if eff_parallel < K:
        print(f"  [INFO] Batching {K} jobs with max_parallel={eff_parallel}")

    try:
        # Use spawn context to avoid inheriting CUDA state
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()

        # Measure wall-clock time for entire parallel group
        t0 = time.perf_counter()

        results: List[Dict[str, Any]] = []

        # Launch jobs in batches of eff_parallel
        for batch_start in range(0, K, eff_parallel):
            batch_jobs = list(enumerate(jobs))[batch_start:batch_start + eff_parallel]
            batch_size = len(batch_jobs)

            procs = []
            for i, job in batch_jobs:
                p = ctx.Process(target=_worker, args=(job, gpu_index, seed + i, num_workers, q))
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

        # Aggregate metrics
        total_samples = sum(r.get("total_samples", 0) for r in results if "total_samples" in r)
        energy_group = sum(r.get("energy_j", 0) or 0 for r in results if "energy_j" in r)
        throughput_group = total_samples / T_group if T_group > 0 else 0.0

        group_metrics = {
            "group_id": group_id,
            "T_group": T_group,
            "total_samples": total_samples,
            "throughput_group": throughput_group,
            "energy_group": energy_group,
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
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Ray executor - not implemented."""
    raise NotImplementedError("Ray executor not implemented")


def exec_unifiednn(
    jobs: List[JobSpec],
    gpu_index: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """UnifiedNN executor - not implemented."""
    raise NotImplementedError("UnifiedNN executor not implemented")
