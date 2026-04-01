"""
Saturation sweep: empirical measurement of GPU concurrency ceilings.

For each representative model, runs N=1..N_max identical concurrent jobs via MPS
and measures how aggregate throughput, SM utilization, and memory bandwidth
utilization scale with concurrency. Saves results to runs/saturation_sweep.csv.

Usage:
    python scripts/run_saturation_sweep.py [--models mlp mobilenet_v3_small resnet18 resnet50]
                                           [--epochs 3] [--max-n 20] [--gpu 0] [--seed 42]
                                           [--output runs/saturation_sweep.csv]
"""

from __future__ import annotations

import argparse
import csv
import gc
import multiprocessing as mp
import multiprocessing.queues as _queue
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow running as a standalone script from the repo root
sys.path.insert(0, str(Path(__file__).parent.parent))

from helpers.hardware import GPUMonitor, compute_theoretical_limits
from helpers.mps import MPSManager
from helpers.splitting import SplitSpec
from helpers.training import JobSpec, train_one

# ---------------------------------------------------------------------------
# Sweep configurations — one entry per representative model
# ---------------------------------------------------------------------------

SWEEP_CONFIGS: list[dict] = [
    {
        "model": "mlp",
        "dataset": "cal_housing",
        "batch_size": 256,
        "task": "regression",
        "lr": 1e-3,
        "amp": False,  # MLP is too small to benefit from AMP
    },
    {
        "model": "mobilenet_v3_small",
        "dataset": "cifar10",
        "batch_size": 256,
        "task": "classification",
        "lr": 1e-3,
        "amp": True,
    },
    {
        "model": "resnet18",
        "dataset": "cifar10",
        "batch_size": 128,
        "task": "classification",
        "lr": 1e-3,
        "amp": True,
    },
    {
        "model": "resnet50",
        "dataset": "cifar100",
        "batch_size": 64,
        "task": "classification",
        "lr": 1e-3,
        "amp": True,
    },
]

# ---------------------------------------------------------------------------
# CSV schema
# ---------------------------------------------------------------------------

SWEEP_COLUMNS = [
    "model",
    "dataset",
    "batch_size",
    "epochs",
    "N",
    "executor",
    "throughput_agg_sps",
    "throughput_per_job_sps",
    "gpu_util_mean",
    "gpu_util_max",
    "mem_bw_util_mean",
    "mem_bw_util_max",
    "vram_peak_mb",
    "power_mean_w",
    "wall_time_s",
    "total_samples",
    "N_theoretical",
    "binding_resource",
    "status",
    "timestamp",
]


# ---------------------------------------------------------------------------
# Worker process (mirrors MPSExecutor._mp_worker)
# ---------------------------------------------------------------------------


def _worker(
    job: JobSpec,
    gpu_index: int,
    seed: int,
    num_workers: int,
    eff_parallel: int,
    out_q: mp.Queue,
) -> None:
    """Spawn-safe worker: train one job and push result to queue."""
    try:
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(100 // eff_parallel)
        res = train_one(
            job,
            gpu_index=gpu_index,
            seed=seed,
            num_workers=num_workers,
            monitor_gpu=False,  # group-level monitor in parent
        )
        out_q.put(("ok", res))
    except Exception as e:
        out_q.put(("err", {"job_id": job.job_id, "error": repr(e)}))


# ---------------------------------------------------------------------------
# Single sweep point: run N concurrent identical jobs
# ---------------------------------------------------------------------------


def _run_n_jobs(
    cfg: dict,
    N: int,
    epochs: int,
    gpu_index: int,
    seed: int,
    num_workers: int,
    timeout_s: float,
) -> dict:
    """
    Run N identical concurrent jobs via MPS and return aggregated metrics.

    Returns a dict with throughput, utilization, and status ("ok" | "oom" | "timeout").
    """
    split = SplitSpec(kind="fixed", split_id=0, seed=seed)
    jobs = [
        JobSpec(
            job_id=f"sweep_{cfg['model']}_n{N}_j{i}",
            exp_id="sweep",
            dataset=cfg["dataset"],
            model=cfg["model"],
            batch_size=cfg["batch_size"],
            epochs=epochs,
            lr=cfg["lr"],
            split=split,
            amp=cfg["amp"],
            optimizer="adamw",
            task=cfg["task"],
        )
        for i in range(N)
    ]

    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()

    group_mon = GPUMonitor(interval_s=0.3, gpu_index=gpu_index)
    group_mon.start()
    t0 = time.perf_counter()

    all_procs: list = []
    running_procs: list = []
    results: list[dict] = []
    launched = 0

    def _launch(idx: int) -> None:
        nonlocal launched
        p = ctx.Process(
            target=_worker,
            args=(jobs[idx], gpu_index, seed + idx, num_workers, N, q),
        )
        p.start()
        all_procs.append(p)
        running_procs.append(p)
        launched += 1

    # Launch all N jobs at once (no pooling — we want true N-way concurrency)
    for i in range(N):
        _launch(i)

    # Collect results with per-group timeout
    deadline = time.perf_counter() + timeout_s
    while len(results) < N:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            break
        try:
            tag, payload = q.get(timeout=min(1.0, remaining))
            results.append(payload)
        except _queue.Empty:
            running_procs[:] = [p for p in running_procs if p.is_alive()]
            if not running_procs:
                # Drain any remaining results
                while True:
                    try:
                        _, payload = q.get_nowait()
                        results.append(payload)
                    except _queue.Empty:
                        break
                break

    wall_time_s = time.perf_counter() - t0
    group_mon.stop()
    gpu_summary = group_mon.summary()

    for p in all_procs:
        p.join(timeout=3)
        if p.is_alive():
            p.terminate()
            p.join(timeout=1)

    gc.collect()

    # Determine status
    errors = [r for r in results if "error" in r]
    ok_results = [r for r in results if "total_samples" in r]

    if errors:
        # Check if any error looks like OOM
        oom = any("CUDA out of memory" in str(r.get("error", "")) for r in errors)
        status = "oom" if oom else "error"
    elif len(ok_results) < N:
        status = "timeout"
    else:
        status = "ok"

    total_samples = sum(r.get("total_samples", 0) for r in ok_results)
    throughput_agg = total_samples / wall_time_s if wall_time_s > 0 and ok_results else 0.0
    throughput_per_job = throughput_agg / N if N > 0 else 0.0

    # Estimate mean power from GPU samples
    power_samples = [s["power_w"] for s in group_mon.samples if s.get("power_w") is not None]
    power_mean_w = sum(power_samples) / len(power_samples) if power_samples else None

    return {
        "throughput_agg_sps": throughput_agg,
        "throughput_per_job_sps": throughput_per_job,
        "gpu_util_mean": gpu_summary.get("gpu_util_mean"),
        "gpu_util_max": gpu_summary.get("gpu_util_max"),
        "mem_bw_util_mean": gpu_summary.get("mem_bw_util_mean"),
        "mem_bw_util_max": gpu_summary.get("mem_bw_util_max"),
        "vram_peak_mb": gpu_summary.get("vram_peak_mb"),
        "power_mean_w": power_mean_w,
        "wall_time_s": wall_time_s,
        "total_samples": total_samples,
        "status": status,
    }


# ---------------------------------------------------------------------------
# Plateau detection
# ---------------------------------------------------------------------------

_PLATEAU_THRESHOLD = 0.05  # < 5% gain counts as plateau
_PLATEAU_CONSECUTIVE = 2   # plateau if 2 consecutive steps are below threshold


def _is_plateau(history: list[float]) -> bool:
    """Return True if the last _PLATEAU_CONSECUTIVE throughput gains are below threshold."""
    if len(history) < _PLATEAU_CONSECUTIVE + 1:
        return False
    gains = [
        (history[i] - history[i - 1]) / max(history[i - 1], 1e-9)
        for i in range(len(history) - _PLATEAU_CONSECUTIVE, len(history))
    ]
    return all(g < _PLATEAU_THRESHOLD for g in gains)


# ---------------------------------------------------------------------------
# Main sweep loop
# ---------------------------------------------------------------------------


def run_sweep(
    models: list[str],
    epochs: int,
    max_n: int,
    gpu_index: int,
    seed: int,
    num_workers: int,
    output_path: Path,
) -> None:
    configs = [c for c in SWEEP_CONFIGS if c["model"] in models]
    if not configs:
        print(f"[ERROR] No matching configs for models: {models}")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists()
    out_f = open(output_path, "a", newline="")
    writer = csv.DictWriter(out_f, fieldnames=SWEEP_COLUMNS)
    if write_header:
        writer.writeheader()

    try:
        for cfg in configs:
            model_name = cfg["model"]
            print(f"\n{'='*60}")
            print(f"  Model: {model_name} | dataset: {cfg['dataset']} | epochs: {epochs}")
            print(f"{'='*60}")

            # Start MPS daemon
            if not MPSManager.start(gpu_index=gpu_index):
                print(f"[ERROR] MPS start failed for model {model_name}, skipping.")
                continue

            try:
                # Establish baseline at N=1 with group-level monitor
                print(f"  [N=1] baseline run...")
                timeout_single = epochs * 300  # generous: 5 min/epoch max
                baseline = _run_n_jobs(
                    cfg, N=1, epochs=epochs,
                    gpu_index=gpu_index, seed=seed,
                    num_workers=num_workers, timeout_s=timeout_single,
                )

                vram_single = baseline.get("vram_peak_mb") or 1.0

                # Compute analytical limits (VRAM + CPU only)
                try:
                    from helpers.registries import Registries
                    profile_key = f"{model_name}__{cfg['dataset']}"
                    profile = Registries.PROFILES.get(profile_key, {})
                    ram_mb = profile.get("ram_mb", 2000)
                except Exception:
                    ram_mb = 2000

                limits = compute_theoretical_limits(
                    vram_per_job_mb=vram_single,
                    ram_per_job_mb=ram_mb,
                    num_workers=num_workers,
                    gpu_index=gpu_index,
                )
                N_theoretical = limits["N_theoretical"]
                binding = limits["binding_resource"]

                print(f"  [THEORY] N_theoretical={N_theoretical} (binding: {binding})")
                print(f"           N_max_vram={limits['N_max_vram']}, "
                      f"N_max_cpu={limits['N_max_cpu']}")

                # Write N=1 row
                _write_row(writer, cfg, N=1, epochs=epochs,
                           metrics=baseline,
                           N_theoretical=N_theoretical, binding=binding)
                out_f.flush()

                # Sweep N=2..min(N_theoretical + 2, max_n)
                sweep_cap = min(N_theoretical + 2, max_n)
                throughput_history = [baseline["throughput_agg_sps"]]
                timeout_s = baseline["wall_time_s"] * 5  # 5× single-job time

                for N in range(2, sweep_cap + 1):
                    print(f"  [N={N}] running...")
                    metrics = _run_n_jobs(
                        cfg, N=N, epochs=epochs,
                        gpu_index=gpu_index, seed=seed,
                        num_workers=num_workers, timeout_s=timeout_s,
                    )
                    print(
                        f"  [N={N}] throughput={metrics['throughput_agg_sps']:.1f} sps "
                        f"| sm_util={metrics.get('gpu_util_mean', 0):.1f}% "
                        f"| bw_util={metrics.get('mem_bw_util_mean', 0):.1f}% "
                        f"| status={metrics['status']}"
                    )

                    _write_row(writer, cfg, N=N, epochs=epochs,
                               metrics=metrics,
                               N_theoretical=N_theoretical, binding=binding)
                    out_f.flush()

                    if metrics["status"] in ("oom", "timeout", "error"):
                        print(f"  [STOP] status={metrics['status']} at N={N}")
                        break

                    throughput_history.append(metrics["throughput_agg_sps"])
                    if _is_plateau(throughput_history):
                        print(f"  [PLATEAU] throughput plateaued at N={N}")

            finally:
                MPSManager.stop()

    finally:
        out_f.close()

    print(f"\n[DONE] Results written to {output_path}")


def _write_row(
    writer: csv.DictWriter,
    cfg: dict,
    N: int,
    epochs: int,
    metrics: dict,
    N_theoretical: int,
    binding: str,
) -> None:
    writer.writerow(
        {
            "model": cfg["model"],
            "dataset": cfg["dataset"],
            "batch_size": cfg["batch_size"],
            "epochs": epochs,
            "N": N,
            "executor": "mps",
            "throughput_agg_sps": metrics.get("throughput_agg_sps"),
            "throughput_per_job_sps": metrics.get("throughput_per_job_sps"),
            "gpu_util_mean": metrics.get("gpu_util_mean"),
            "gpu_util_max": metrics.get("gpu_util_max"),
            "mem_bw_util_mean": metrics.get("mem_bw_util_mean"),
            "mem_bw_util_max": metrics.get("mem_bw_util_max"),
            "vram_peak_mb": metrics.get("vram_peak_mb"),
            "power_mean_w": metrics.get("power_mean_w"),
            "wall_time_s": metrics.get("wall_time_s"),
            "total_samples": metrics.get("total_samples"),
            "N_theoretical": N_theoretical,
            "binding_resource": binding,
            "status": metrics.get("status"),
            "timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    all_models = [c["model"] for c in SWEEP_CONFIGS]
    p = argparse.ArgumentParser(
        description="GPU saturation sweep — measures throughput vs N concurrent jobs"
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=all_models,
        choices=all_models,
        metavar="MODEL",
        help=f"Models to sweep (default: all). Choices: {all_models}",
    )
    p.add_argument("--epochs", type=int, default=3,
                   help="Training epochs per sweep point (default: 3)")
    p.add_argument("--max-n", type=int, default=20,
                   help="Hard cap on N concurrent jobs (default: 20)")
    p.add_argument("--gpu", type=int, default=0, help="CUDA device index (default: 0)")
    p.add_argument("--seed", type=int, default=42, help="Base random seed (default: 42)")
    p.add_argument("--num-workers", type=int, default=2,
                   help="DataLoader workers per job (default: 2)")
    p.add_argument("--output", type=Path, default=Path("runs/saturation_sweep.csv"),
                   help="Output CSV path (default: runs/saturation_sweep.csv)")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_sweep(
        models=args.models,
        epochs=args.epochs,
        max_n=args.max_n,
        gpu_index=args.gpu,
        seed=args.seed,
        num_workers=args.num_workers,
        output_path=args.output,
    )
