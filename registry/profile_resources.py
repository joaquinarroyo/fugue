"""
profile_resources.py — Empirical RAM/VRAM profiling per (model, dataset).

Profiles are executor-specific: MPS jobs run in plain subprocesses, Ray jobs
run inside real Ray actors, and UnifiedNN has a placeholder for future work.
MemAvailable deltas from the parent capture the true system-level cost (RSS +
mmap, page cache, triton .so caches, etc.).

Usage:
    python -m registry.profile_resources [--gpu 0] [--output PATH] [--margin 1.1]
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import multiprocessing as mp
import os
import resource
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logging.getLogger("torch._inductor").setLevel(logging.ERROR)

from helpers.registries import Registries

# ============================================================
# Config extraction
# ============================================================


def build_profile_configs() -> list[dict[str, Any]]:
    """
    Extract unique model-dataset combinations from experiment registry.

    Returns:
        List of configuration dictionaries with model, dataset, batch_size, lr, and amp
    """
    seen: set[tuple[str, str]] = set()
    configs: list[dict[str, Any]] = []

    for _, exp in sorted(Registries.RUNS.items()):
        model = exp["model"]
        dataset = exp["dataset"]

        if exp["type"] == "hpo" and "search_space" in exp:
            max_bs = max(
                exp["search_space"].get("batch_size", [exp.get("batch_size", 64)])
            )
        else:
            max_bs = exp["batch_size"]

        key = (model, dataset)
        if key in seen:
            # Keep the larger batch_size
            for c in configs:
                if c["model"] == model and c["dataset"] == dataset:
                    c["batch_size"] = max(c["batch_size"], max_bs)
            continue
        seen.add(key)

        configs.append(
            {
                "model": model,
                "dataset": dataset,
                "batch_size": max_bs,
                "lr": exp.get("lr", 0.001),
                "amp": exp.get("amp", False),
                "task": exp.get("task", "classification"),
            }
        )

    return configs


# ============================================================
# RAM measurement
# ============================================================


def _proc_field(field: str) -> float:
    """
    Read a field from /proc/self/status and return value in MB.

    Args:
        field: Field name to read (e.g., "VmRSS:", "VmHWM:")

    Returns:
        Field value in megabytes
    """
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field):
                    return int(line.split()[1]) / 1024.0
    except (FileNotFoundError, ValueError):
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def rss_mb() -> float:
    """
    Get current RSS (Resident Set Size) in MB.

    Returns:
        Current RSS in megabytes
    """
    return _proc_field("VmRSS:")


def hwm_mb() -> float:
    """
    Get peak RSS (High Water Mark) in MB.

    Returns:
        Peak RSS in megabytes
    """
    return _proc_field("VmHWM:")


# ============================================================
# Profile one config
# ============================================================


def profile_one(cfg: dict[str, Any], gpu: int, compile_: bool = False) -> dict[str, Any]:
    """
    Profile RAM and VRAM usage for one model-dataset configuration.

    Args:
        cfg: Configuration dictionary with model, dataset, batch_size, lr, amp
        gpu: CUDA device index
        compile_: Whether to apply torch.compile before training

    Returns:
        Dictionary with ram_net_mb, vram_peak_mb, epoch_s, and samples
    """
    gc.collect()
    # Measure RAM before CUDA init so the profile includes the host-side
    # CUDA context cost (~150-250 MB) that each parallel worker pays.
    ram_before = rss_mb()

    torch.cuda.set_device(gpu)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(gpu)

    device = torch.device(f"cuda:{gpu}")

    train_ds, _, n_classes, in_shape = Registries.get_dataset(cfg["dataset"])
    model: nn.Module = Registries.get_model(
        cfg["model"], n_classes, in_shape, dataset=cfg["dataset"]
    ).to(device)

    if compile_:
        model = torch.compile(model)

    loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
    task = cfg.get("task", "classification")
    criterion = nn.MSELoss() if task == "regression" else nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])

    model.train()
    samples = 0
    t0 = time.perf_counter()

    for data, target in loader:
        data, target = data.to(device), target.to(device)
        with torch.amp.autocast(device_type="cuda", enabled=cfg["amp"]):
            out = model(data)
            if task == "regression":
                out = out.squeeze(-1)
            loss = criterion(out, target)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        samples += data.size(0)

    elapsed = time.perf_counter() - t0
    # Compiled runs: use peak RSS (VmHWM) to capture torch.compile spike.
    # Baseline runs: use current RSS — no transient spike to worry about.
    ram_net = (hwm_mb() if compile_ else rss_mb()) - ram_before
    vram_peak = torch.cuda.max_memory_allocated(gpu) / (1024**2)

    del model, optimizer, criterion, scaler, loader, train_ds
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "ram_net_mb": round(ram_net, 1),
        "vram_peak_mb": round(vram_peak, 1),
        "epoch_s": round(elapsed, 1),
        "samples": samples,
    }


# ============================================================
# Subprocess isolation
# ============================================================


def _subprocess_worker(
    cfg: dict[str, Any], gpu: int, compile_: bool, queue: mp.Queue
) -> None:
    """Entry point for isolated profiling subprocess."""
    try:
        result = profile_one(cfg, gpu, compile_=compile_)
        queue.put(("ready", None))  # signal parent to sample MemAvailable
        # Block until parent reads MemAvailable while we're still alive
        queue.get()  # wait for "done" from parent
        queue.put(("result", result))
    except Exception as exc:
        queue.put(("error", exc))


def _get_mem_available_mb() -> float | None:
    """Read MemAvailable from /proc/meminfo (Linux only)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


class _MemSampler:
    """Background thread that samples MemAvailable at a fixed interval.

    Tracks the minimum MemAvailable observed, which corresponds to the
    peak memory consumption of whatever is running concurrently.
    """

    def __init__(self, interval_s: float = 0.2):
        import threading

        self._interval = interval_s
        self._stop = threading.Event()
        self._min: float | None = None
        self._baseline: float | None = _get_mem_available_mb()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "_MemSampler":
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            val = _get_mem_available_mb()
            if val is not None:
                if self._min is None or val < self._min:
                    self._min = val
            self._stop.wait(self._interval)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    @property
    def peak_consumption_mb(self) -> float | None:
        """Return baseline - min_observed (= peak RAM consumed)."""
        if self._baseline is not None and self._min is not None:
            return max(0.0, self._baseline - self._min)
        return None




def profile_subprocess(
    cfg: dict[str, Any], gpu: int, compile_: bool = False
) -> dict[str, Any]:
    """
    Profile in a single spawned subprocess — matches MPS worker behaviour.

    Uses continuous MemAvailable sampling from the parent while the child trains.
    The minimum MemAvailable observed corresponds to peak consumption.

    Returns:
        Profile result dict with ram_net_mb, vram_peak_mb, epoch_s.
    """
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()

    sampler = _MemSampler(interval_s=0.2).start()

    proc = ctx.Process(target=_subprocess_worker, args=(cfg, gpu, compile_, queue))
    proc.start()

    msg_type, payload = queue.get()
    if msg_type == "error":
        sampler.stop()
        proc.join()
        raise payload

    # Child is done training, still alive — capture final sample
    sampler.stop()
    queue.put("done")

    msg_type, result = queue.get()
    proc.join()
    if msg_type == "error":
        raise result

    peak = sampler.peak_consumption_mb
    if peak is not None:
        result["ram_net_mb"] = round(peak, 1)
        result["ram_method"] = "memavailable_sampled"
    else:
        result["ram_method"] = "rss"

    return result


def profile_ray_actor(
    cfg: dict[str, Any], gpu: int, compile_: bool = False
) -> dict[str, Any]:
    """
    Profile inside a real Ray actor — captures actor overhead, object store,
    CUDA context, and triton cache costs that plain subprocesses don't have.

    Uses continuous MemAvailable sampling.  The sampler starts *after* Ray init
    so the measured delta reflects only the actor cost (the estimator accounts
    for Ray head overhead separately).

    Returns:
        Profile result dict with ram_net_mb, vram_peak_mb, epoch_s.
    """
    import ray

    mem_before_ray = _get_mem_available_mb()

    was_init = ray.is_initialized()
    if not was_init:
        ray.init(
            num_cpus=os.cpu_count() or 4,
            num_gpus=1,
            object_store_memory=78 * 1024 * 1024,
            ignore_reinit_error=True,
            logging_level="error",
            configure_logging=False,
            log_to_driver=False,
            include_dashboard=False,
        )

    mem_after_init = _get_mem_available_mb()

    # Start sampling *after* ray.init — we only want the per-actor cost
    sampler = _MemSampler(interval_s=0.2).start()

    @ray.remote(num_gpus=1.0, num_cpus=0.5)
    class _ProfileActor:
        def run(self, cfg: dict, gpu: int, compile_: bool) -> dict:
            return profile_one(cfg, gpu, compile_=compile_)

    actor = _ProfileActor.remote()
    result = ray.get(actor.run.remote(cfg, gpu, compile_))

    sampler.stop()

    ray.kill(actor)
    del actor

    if not was_init:
        ray.shutdown()

    peak = sampler.peak_consumption_mb
    if peak is not None:
        result["ram_net_mb"] = round(peak, 1)
        result["ram_method"] = "memavailable_ray_sampled"
    else:
        result["ram_method"] = "rss"

    if mem_before_ray is not None and mem_after_init is not None:
        result["ram_ray_init_mb"] = round(
            max(0.0, mem_before_ray - mem_after_init), 1
        )

    return result


def profile_unifiednn(
    cfg: dict[str, Any], gpu: int, compile_: bool = False
) -> dict[str, Any]:
    """Placeholder for UnifiedNN executor profiling (not yet implemented)."""
    raise NotImplementedError("UnifiedNN profiler not yet implemented")


# ============================================================
# Main
# ============================================================


def main():
    """
    Main entry point for profiling resources.

    For each (model, dataset) config, runs:
      1. profile_subprocess (base + compiled) → ram_mb for MPS
      2. profile_ray_actor  (base + compiled) → ram_mb_ray for Ray
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="registry/ram_profiles.json")
    parser.add_argument(
        "--margin",
        type=float,
        default=1.1,
        help="Safety margin multiplier (default 1.1 = 10%%)",
    )
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    configs = build_profile_configs()
    gpu_name = torch.cuda.get_device_name(args.gpu)

    print(f"GPU: {gpu_name} | Configs: {len(configs)} | Margin: {args.margin:.0%}")
    print("Phase 1: subprocess profiler (MPS)")
    print("Phase 2: Ray actor profiler\n")

    profiles: dict[str, dict[str, Any]] = {}

    # --- Phase 1: subprocess (MPS) ---
    for i, cfg in enumerate(configs):
        key = f"{cfg['model']}__{cfg['dataset']}"
        print(f"  [{i+1}/{len(configs)}] {key} (bs={cfg['batch_size']})")

        print("    MPS base    ... ", end="", flush=True)
        r = profile_subprocess(cfg, args.gpu, compile_=False)
        ram = math.ceil(r["ram_net_mb"] * args.margin)
        vram = math.ceil(r["vram_peak_mb"] * args.margin)
        print(f"RAM={ram}MB  VRAM={vram}MB  ({r['epoch_s']}s)")

        print("    MPS compiled... ", end="", flush=True)
        rc = profile_subprocess(cfg, args.gpu, compile_=True)
        ram_c = math.ceil(rc["ram_net_mb"] * args.margin)
        print(f"RAM={ram_c}MB  ({rc['epoch_s']}s)")

        profiles[key] = {
            "vram_mb": vram,
            "ram_mb": ram,
            "ram_mb_compiled": ram_c,
        }

    # --- Phase 2: Ray actor ---
    print("\n--- Ray actor profiling ---\n")
    for i, cfg in enumerate(configs):
        key = f"{cfg['model']}__{cfg['dataset']}"
        print(f"  [{i+1}/{len(configs)}] {key}")

        print("    Ray base    ... ", end="", flush=True)
        r = profile_ray_actor(cfg, args.gpu, compile_=False)
        ram_ray = math.ceil(r["ram_net_mb"] * args.margin)
        init_mb = r.get("ram_ray_init_mb", 0)
        print(f"RAM={ram_ray}MB  (init={init_mb:.0f}MB, {r['epoch_s']}s)")

        print("    Ray compiled... ", end="", flush=True)
        rc = profile_ray_actor(cfg, args.gpu, compile_=True)
        ram_ray_c = math.ceil(rc["ram_net_mb"] * args.margin)
        init_mb_c = rc.get("ram_ray_init_mb", 0)
        print(f"RAM={ram_ray_c}MB  (init={init_mb_c:.0f}MB, {rc['epoch_s']}s)")

        profiles[key]["ram_mb_ray"] = ram_ray
        profiles[key]["ram_mb_ray_compiled"] = ram_ray_c

    # --- Invariant: ray >= subprocess ---
    # A Ray actor has strictly more overhead than a plain subprocess.
    # Noisy measurements can violate this; clamp to the subprocess floor.
    for key, p in profiles.items():
        p["ram_mb_ray"] = max(p["ram_mb_ray"], p["ram_mb"])
        p["ram_mb_ray_compiled"] = max(p["ram_mb_ray_compiled"], p["ram_mb_compiled"])

    # Summary
    print(
        f"\n{'Key':<35} {'VRAM':>5} {'MPS':>6} {'MPS(c)':>7}"
        f" {'Ray':>6} {'Ray(c)':>7}"
    )
    print("-" * 75)
    for k, p in profiles.items():
        print(
            f"{k:<35} {p['vram_mb']:>4}M {p['ram_mb']:>5}M {p['ram_mb_compiled']:>6}M"
            f" {p.get('ram_mb_ray', 0):>5}M {p.get('ram_mb_ray_compiled', 0):>6}M"
        )

    with open(args.output, "w") as f:
        json.dump(profiles, f, indent=2)

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
