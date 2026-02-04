"""Execution strategies for benchmark experiments."""

from __future__ import annotations

import time
import uuid
import multiprocessing as mp
import queue as _queue
from typing import Any, Dict, List, Tuple

from helpers.train_core import JobSpec, train_one
from helpers.mps import MPSManager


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


def _worker(job: JobSpec, gpu_index: int, seed: int, out_q: mp.Queue) -> None:
    """Worker process: train one job and send result to queue."""
    try:
        res = train_one(job, gpu_index=gpu_index, seed=seed)
        out_q.put(("ok", res))
    except Exception as e:
        out_q.put(("err", {"job_id": job.job_id, "error": repr(e)}))


def exec_multiproc(
    jobs: List[JobSpec],
    gpu_index: int,
    seed: int,
    use_mps: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute jobs in parallel using multiprocessing.
    
    If use_mps=True, enables CUDA MPS for GPU sharing.
    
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
        - use_mps: whether MPS was enabled
    """
    group_id = f"mp_{uuid.uuid4().hex[:8]}"
    mps_was_started = False
    
    if use_mps:
        if not MPSManager.is_running():
            if MPSManager.start():
                mps_was_started = True
            else:
                print("Warning: Failed to start MPS, continuing without it")
    
    try:
        # Use spawn context to avoid inheriting CUDA state
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()

        # Measure wall-clock time for entire parallel group
        t0 = time.perf_counter()
        
        # Start all workers
        procs = []
        for i, job in enumerate(jobs):
            p = ctx.Process(target=_worker, args=(job, gpu_index, seed + i, q))
            p.start()
            procs.append(p)

        # Collect results
        results: List[Dict[str, Any]] = []
        remaining = len(jobs)
        poll_interval = 1.0
        
        while remaining > 0:
            try:
                tag, payload = q.get(timeout=poll_interval)
                if tag == "ok":
                    results.append(payload)
                else:
                    # Error case - still append for tracking
                    results.append(payload)
                remaining -= 1
            except _queue.Empty:
                # Check if processes are still alive
                alive = any(p.is_alive() for p in procs)
                if not alive:
                    # Drain remaining items
                    while True:
                        try:
                            _, payload = q.get_nowait()
                            results.append(payload)
                            remaining -= 1
                        except _queue.Empty:
                            break
                    break

        # Ensure processes terminate
        for p in procs:
            p.join(timeout=2)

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
            "K": len(jobs),
            "executor": "mp",
            "use_mps": use_mps,
        }

        return results, group_metrics
    
    finally:
        if use_mps and mps_was_started:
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
