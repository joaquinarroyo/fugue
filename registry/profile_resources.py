"""
profile_resources.py — Empirical RAM/VRAM profiling per (model, dataset).

Each config is profiled in an isolated subprocess so that dataset loading and
PyTorch/CUDA initialisation are measured from a clean process state — matching
the actual memory footprint of a Ray worker.  Two passes are run per config:
one without torch.compile and one with, producing ram_mb and ram_mb_compiled.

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




def profile_isolated_pair(
    cfg: dict[str, Any], gpu: int, compile_: bool = False
) -> dict[str, Any]:
    """
    Spawn two concurrent processes to measure first-job and marginal RAM cost.

    Process 1 is spawned and measured (delta_1 = MemAvail drop).
    While process 1 is still alive, process 2 is spawned and measured
    (delta_marginal = additional MemAvail drop).  This captures the real
    cost of each additional concurrent job, including duplicated triton/
    inductor caches, COW page divergence, etc.

    Returns:
        Profile result dict with ram_net_mb (first), ram_marginal_mb (each
        additional), vram_peak_mb, epoch_s.
    """
    ctx = mp.get_context("spawn")
    q1: mp.Queue = ctx.Queue()
    q2: mp.Queue = ctx.Queue()

    mem_0 = _get_mem_available_mb()

    # --- Process 1 ---
    p1 = ctx.Process(target=_subprocess_worker, args=(cfg, gpu, compile_, q1))
    p1.start()

    msg1, payload1 = q1.get()
    if msg1 == "error":
        p1.join()
        raise payload1

    mem_1 = _get_mem_available_mb()

    # --- Process 2 (while process 1 is still alive) ---
    p2 = ctx.Process(target=_subprocess_worker, args=(cfg, gpu, compile_, q2))
    p2.start()

    msg2, payload2 = q2.get()
    if msg2 == "error":
        # Clean up process 1 before raising
        q1.put("done")
        q1.get()
        p1.join()
        p2.join()
        raise payload2

    mem_2 = _get_mem_available_mb()

    # Release both
    q1.put("done")
    q2.put("done")

    _, result1 = q1.get()
    _, result2 = q2.get()
    p1.join()
    p2.join()

    result = result1  # use first process's timing/vram data
    if mem_0 is not None and mem_1 is not None and mem_2 is not None:
        delta_1 = max(0.0, mem_0 - mem_1)
        delta_marginal = max(0.0, mem_1 - mem_2)
        result["ram_net_mb"] = round(delta_1, 1)
        result["ram_marginal_mb"] = round(delta_marginal, 1)
        result["ram_method"] = "memavailable_pair"
    else:
        result["ram_method"] = "rss"

    return result


# ============================================================
# Main
# ============================================================


def main():
    """
    Main entry point for profiling resources.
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
    print("Each config runs in an isolated subprocess (no cross-contamination).\n")

    profiles = {}

    for i, cfg in enumerate(configs):
        key = f"{cfg['model']}__{cfg['dataset']}"

        # --- baseline (no compile) ---
        print(f"  [{i+1}/{len(configs)}] {key} (bs={cfg['batch_size']})")
        print("    base    ... ", end="", flush=True)
        result = profile_isolated_pair(cfg, args.gpu, compile_=False)
        vram = math.ceil(result["vram_peak_mb"] * args.margin)
        ram = math.ceil(result["ram_net_mb"] * args.margin)
        ram_m = math.ceil(result["ram_marginal_mb"] * args.margin) if "ram_marginal_mb" in result else ram
        print(
            f"RAM={ram}MB  RAM_m={ram_m}MB  VRAM={vram}MB  "
            f"({result['epoch_s']}s, {result.get('ram_method', '?')})"
        )

        # --- compiled ---
        print("    compiled... ", end="", flush=True)
        result_c = profile_isolated_pair(cfg, args.gpu, compile_=True)
        ram_compiled = math.ceil(result_c["ram_net_mb"] * args.margin)
        ram_compiled_m = math.ceil(result_c["ram_marginal_mb"] * args.margin) if "ram_marginal_mb" in result_c else ram_compiled
        print(
            f"RAM={ram_compiled}MB  RAM_m={ram_compiled_m}MB  "
            f"({result_c['epoch_s']}s, {result_c.get('ram_method', '?')})"
        )

        profiles[key] = {
            "vram_mb": vram,
            "ram_mb": ram,
            "ram_mb_marginal": ram_m,
            "ram_mb_compiled": ram_compiled,
            "ram_mb_compiled_marginal": ram_compiled_m,
        }

    # Summary
    print(f"\n{'Key':<35} {'VRAM':>5} {'RAM':>6} {'RAM_m':>6} {'RAM(c)':>7} {'RAM_m(c)':>9}")
    print("-" * 75)
    for k, p in profiles.items():
        print(
            f"{k:<35} {p['vram_mb']:>4}M {p['ram_mb']:>5}M {p['ram_mb_marginal']:>5}M "
            f"{p['ram_mb_compiled']:>6}M {p['ram_mb_compiled_marginal']:>8}M"
        )

    with open(args.output, "w") as f:
        json.dump(profiles, f, indent=2)

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
