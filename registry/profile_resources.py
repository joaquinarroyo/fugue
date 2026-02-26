"""
profile_resources.py — Empirical RAM/VRAM profiling per (model, dataset).

Runs 1 epoch with num_workers=0 for each unique (model, dataset, max_bs)
derived from experiments.json. Outputs ram_profiles.json with keys
in the format "model__dataset".

Usage:
    python -m registry.profile_resources [--gpu 0] [--output]
"""

import argparse
import gc
import json
import math
import resource
import time
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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


def profile_one(cfg: dict[str, Any], gpu: int) -> dict[str, Any]:
    """
    Profile RAM and VRAM usage for one model-dataset configuration.

    Args:
        cfg: Configuration dictionary with model, dataset, batch_size, lr, amp
        gpu: CUDA device index

    Returns:
        Dictionary with ram_net_mb, vram_peak_mb, epoch_s, and samples
    """
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(gpu)

    device = torch.device(f"cuda:{gpu}")
    ram_before = rss_mb()

    train_ds, _, n_classes, in_shape = Registries.get_dataset(cfg["dataset"])
    model = Registries.get_model(
        cfg["model"], n_classes, in_shape, dataset=cfg["dataset"]
    ).to(device)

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
    ram_net = rss_mb() - ram_before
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
# Main
# ============================================================


def main():
    """
    Main entry point for profiling resources.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="registries/ram_profiles.json")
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

    profiles = {}

    for i, cfg in enumerate(configs):
        key = f"{cfg['model']}__{cfg['dataset']}"
        print(
            f"  [{i+1}/{len(configs)}] {key} (bs={cfg['batch_size']}) ... ",
            end="",
            flush=True,
        )

        result = profile_one(cfg, args.gpu)

        vram = math.ceil(result["vram_peak_mb"] * args.margin)
        ram = math.ceil(result["ram_net_mb"] * args.margin)
        profiles[key] = {"vram_mb": vram, "ram_mb": ram}

        print(f"RAM={ram}MB  VRAM={vram}MB  ({result['epoch_s']}s)")

    # Summary
    print(f"\n{'Key':<40} {'VRAM':>6} {'RAM':>6}")
    print("-" * 54)
    for k, p in profiles.items():
        print(f"{k:<40} {p['vram_mb']:>5}M {p['ram_mb']:>5}M")

    with open(args.output, "w") as f:
        json.dump(profiles, f, indent=2)

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
