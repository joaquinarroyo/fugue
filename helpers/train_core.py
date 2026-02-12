"""Core training logic for benchmark experiments."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from helpers.hardware import GPUMonitor, HardwareInfo
from helpers.registries import Registries
from helpers.splitting import SplitSpec, make_split
from helpers.utils import Utils


@dataclass(frozen=True)
class JobSpec:
    """Specification for a single training job."""

    job_id: str  # e.g., "E03_fold2" or "E05_trial5"
    exp_id: str  # e.g., "E03"
    dataset: str
    model: str
    batch_size: int
    epochs: int
    lr: float
    split: SplitSpec
    amp: bool = True


def _evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Dict[str, float]:
    """Evaluate model on a data loader. Returns loss and accuracy."""
    model.eval()
    crit = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = crit(logits, y)
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)

    return {
        "loss": total_loss / total if total > 0 else 0.0,
        "acc": correct / total if total > 0 else 0.0,
    }


def train_one(
    job: JobSpec,
    gpu_index: int = 0,
    seed: int = 42,
    monitor_interval_s: float = 0.2,
    num_workers: int | None = None,
    monitor_gpu: bool = True,
) -> Dict[str, Any]:
    """
    Train one job and return metrics for benchmark.

    Args:
        monitor_gpu: When True (default, sequential mode) runs a per-job
            GPUMonitor and populates gpu_util_*, vram_peak_mb, energy_j.
            Set to False in parallel executors where a group-level monitor
            is used instead (per-job NVML reads are device-wide and misleading).

    Returns dict with:
    - job_id, exp_id: identification
    - config: {dataset, model, batch_size, epochs, lr, amp}
    - total_time_s: wall-clock training time
    - total_samples: total samples processed (train_size × epochs)
    - throughput_sps: samples per second
    - gpu_util_mean, gpu_util_max: GPU utilization stats
    - vram_peak_mb: peak VRAM usage
    - energy_j: estimated energy consumption
    - final_train_loss, final_train_acc: training metrics (sanity check)
    - final_val_loss, final_val_acc: validation metrics (for CV/HPO)
    - gpu_samples: raw time series for optional analysis
    """

    Utils.set_seed(seed)
    device, device_type = Utils.get_device(gpu_index)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True

    # num_workers priority: direct param > env var > auto-detect
    if num_workers is None:
        num_workers_env = os.getenv("DATALOADER_NUM_WORKERS", None)
        if num_workers_env is not None:
            try:
                num_workers = int(num_workers_env)
            except Exception:
                num_workers = min(4, os.cpu_count() or 2)
        else:
            num_workers = min(4, os.cpu_count() or 2)

    # Get dataset
    train_ds, _, n_classes, in_shape = Registries.get_dataset(job.dataset)

    # Apply split (CV / holdout / fixed)
    train_subset, val_subset = make_split(train_ds, job.split)

    if train_subset is None:
        train_subset = train_ds
    if val_subset is None:
        # For "fixed" split, use train as val (just for sanity check)
        val_subset = train_subset

    # Create model
    model = Registries.get_model(job.model, n_classes=n_classes, in_shape=in_shape).to(
        device
    )

    # DataLoaders (pin_memory only when CUDA is actually available)
    use_pin = device.type == "cuda"
    train_loader = DataLoader(
        train_subset,
        batch_size=job.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=job.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=(num_workers > 0),
    )

    # Optimizer and scaler
    optimizer = optim.AdamW(model.parameters(), lr=job.lr)
    scaler = (
        torch.amp.GradScaler("cuda") if (job.amp and device.type == "cuda") else None
    )
    crit = nn.CrossEntropyLoss()

    # GPU Monitor (only in sequential mode; parallel uses group-level monitor)
    gpu_mon = None
    if monitor_gpu:
        gpu_mon = GPUMonitor(interval_s=monitor_interval_s, gpu_index=gpu_index)
        gpu_mon.start()

    # Training loop
    train_size = len(train_subset)
    t0 = time.time()

    for epoch in range(job.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.amp.autocast(device_type):
                    logits = model(x)
                    loss = crit(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                optimizer.step()

        print(f"[{job.job_id}] epoch {epoch+1}/{job.epochs}", flush=True)

    total_time_s = time.time() - t0
    if gpu_mon is not None:
        gpu_mon.stop()

    # Final evaluation (after training completes)
    train_metrics = _evaluate(model, train_loader, device)
    val_metrics = _evaluate(model, val_loader, device)

    # Compute benchmark metrics
    total_samples = train_size * job.epochs
    throughput_sps = total_samples / total_time_s if total_time_s > 0 else 0.0

    gpu_summary = gpu_mon.summary() if gpu_mon is not None else {}
    env_info = HardwareInfo.get_env_info(gpu_index=gpu_index)

    # Build result dict
    result = {
        "job_id": job.job_id,
        "exp_id": job.exp_id,
        "config": {
            "dataset": job.dataset,
            "model": job.model,
            "batch_size": job.batch_size,
            "epochs": job.epochs,
            "lr": job.lr,
            "amp": job.amp,
        },
        "total_time_s": total_time_s,
        "total_samples": total_samples,
        "throughput_sps": throughput_sps,
        "gpu_util_mean": gpu_summary.get("gpu_util_mean"),
        "gpu_util_max": gpu_summary.get("gpu_util_max"),
        "vram_peak_mb": gpu_summary.get("vram_peak_mb"),
        "energy_j": gpu_summary.get("energy_j"),
        # Validation metrics (for realistic CV/HPO scenarios)
        "final_train_loss": train_metrics["loss"],
        "final_train_acc": train_metrics["acc"],
        "final_val_loss": val_metrics["loss"],
        "final_val_acc": val_metrics["acc"],
        "gpu_samples": gpu_mon.samples if gpu_mon is not None else [],
        "env": env_info,
        "seed": seed,
    }

    # Free GPU memory (helps sequential mode between jobs;
    # in multiprocess mode the process exits immediately after)
    del train_loader, val_loader, model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result
