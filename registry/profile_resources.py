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


def profile_isolated(
    cfg: dict[str, Any], gpu: int, compile_: bool = False
) -> dict[str, Any]:
    """
    Run profile_one in a fresh subprocess, measuring system-level RAM impact.

    Measures the MemAvailable delta from the parent process while the child
    is alive. This captures everything the job costs the system — RSS, mmap'd
    shared objects, page cache for triton/inductor .so files, tmpfs, etc. —
    not just what VmRSS reports inside the child process.

    Args:
        cfg: Config dict passed to profile_one
        gpu: CUDA device index
        compile_: Whether to apply torch.compile

    Returns:
        Profile result dict with ram_net_mb from system-level measurement
    """
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()

    mem_before = _get_mem_available_mb()

    proc = ctx.Process(target=_subprocess_worker, args=(cfg, gpu, compile_, queue))
    proc.start()

    msg_type, payload = queue.get()
    if msg_type == "error":
        proc.join()
        raise payload

    # Child finished training and is idle — sample MemAvailable now
    mem_after = _get_mem_available_mb()
    queue.put("done")  # release child

    msg_type, result = queue.get()
    proc.join()
    if msg_type == "error":
        raise result

    # Override RAM measurement with system-level delta
    if mem_before is not None and mem_after is not None:
        system_delta = max(0.0, mem_before - mem_after)
        result["ram_net_mb"] = round(system_delta, 1)
        result["ram_method"] = "memavailable"
    else:
        # Fallback: keep process-level measurement (non-Linux)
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
        result = profile_isolated(cfg, args.gpu, compile_=False)
        vram = math.ceil(result["vram_peak_mb"] * args.margin)
        ram = math.ceil(result["ram_net_mb"] * args.margin)
        print(f"RAM={ram}MB  VRAM={vram}MB  ({result['epoch_s']}s, {result.get('ram_method', '?')})")

        # --- compiled ---
        print("    compiled... ", end="", flush=True)
        result_c = profile_isolated(cfg, args.gpu, compile_=True)
        ram_compiled = math.ceil(result_c["ram_net_mb"] * args.margin)
        print(f"RAM={ram_compiled}MB  ({result_c['epoch_s']}s, {result_c.get('ram_method', '?')})")

        profiles[key] = {
            "vram_mb": vram,
            "ram_mb": ram,
            "ram_mb_compiled": ram_compiled,
        }

    # Summary
    print(f"\n{'Key':<40} {'VRAM':>6} {'RAM':>8} {'RAM(c)':>8}")
    print("-" * 66)
    for k, p in profiles.items():
        print(
            f"{k:<40} {p['vram_mb']:>5}M {p['ram_mb']:>7}M {p['ram_mb_compiled']:>7}M"
        )

    with open(args.output, "w") as f:
        json.dump(profiles, f, indent=2)

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
