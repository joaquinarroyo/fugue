"""Core training logic for benchmark experiments."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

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
    optimizer: str = "adamw"
    optimizer_kwargs: tuple = ()
    task: str = "classification"


def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    task: str = "classification",
) -> dict[str, float]:
    """
    Evaluate model on a data loader.

    Args:
        model: Neural network model to evaluate
        loader: DataLoader containing evaluation data
        device: PyTorch device (CPU or CUDA)
        task: 'classification' or 'regression'

    Returns:
        Dictionary containing 'loss' and 'acc' metrics.
        For regression, 'acc' is R² score.
    """
    model.eval()
    total_loss = 0.0
    total = 0

    if task == "regression":
        crit: nn.Module = nn.MSELoss(reduction="sum")
        ss_res = 0.0
        ss_tot = 0.0
        y_sum = 0.0
        y_sq_sum = 0.0

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                pred = model(x).squeeze(-1)
                ss_res += ((pred - y) ** 2).sum().item()
                y_sum += y.sum().item()
                y_sq_sum += (y**2).sum().item()
                total += x.size(0)

        mean_y = y_sum / total if total > 0 else 0.0
        ss_tot = y_sq_sum - total * mean_y**2
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        return {
            "loss": ss_res / total if total > 0 else 0.0,
            "acc": r2,
        }
    else:
        crit = nn.CrossEntropyLoss()
        correct = 0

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
    num_workers: int | None = None,
    monitor_gpu: bool = True,
) -> dict[str, Any]:
    """
    Train one job and return comprehensive benchmark metrics.

    Args:
        job: JobSpec containing training configuration
        gpu_index: CUDA device index to use
        seed: Random seed for reproducibility
        num_workers: Number of DataLoader workers (None for auto-detect)
        monitor_gpu: Whether to run per-job GPU monitoring (True for sequential, False for parallel)

    Returns:
        Dictionary containing job_id, config, timing, throughput, GPU metrics, and validation results
    """

    Utils.set_seed(seed)
    device, device_type = Utils.get_device(gpu_index)

    if device.type == "cuda":
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True

    # num_workers priority: direct param > auto-detect
    if num_workers is None:
        num_workers = os.cpu_count() or 0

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
    model = Registries.get_model(
        job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
    ).to(device)

    # DataLoaders (pin_memory only when CUDA is actually available)
    use_pin = device.type == "cuda"
    w_init_fn = Utils.make_worker_init_fn(seed)
    mp_ctx = "fork" if num_workers > 0 else None
    train_loader = DataLoader(
        train_subset,
        batch_size=job.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=(num_workers > 0),
        worker_init_fn=w_init_fn,
        multiprocessing_context=mp_ctx,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=job.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=(num_workers > 0),
        worker_init_fn=w_init_fn,
        multiprocessing_context=mp_ctx,
    )

    # Optimizer and scaler
    opt_kwargs = dict(job.optimizer_kwargs)
    opt: optim.Optimizer
    match job.optimizer.lower():
        case "sgd":
            opt = optim.SGD(model.parameters(), lr=job.lr, **opt_kwargs)
        case "adam":
            opt = optim.Adam(model.parameters(), lr=job.lr, **opt_kwargs)
        case "adamw":
            opt = optim.AdamW(model.parameters(), lr=job.lr, **opt_kwargs)
        case _:
            raise ValueError(f"Unsupported optimizer: {job.optimizer}")

    scaler = (
        torch.amp.GradScaler("cuda") if (job.amp and device.type == "cuda") else None
    )
    crit: nn.Module = (
        nn.MSELoss() if job.task == "regression" else nn.CrossEntropyLoss()
    )

    # GPU Monitor (only in sequential mode; parallel uses group-level monitor)
    gpu_mon = None
    if monitor_gpu:
        gpu_mon = GPUMonitor(gpu_index=gpu_index)
        gpu_mon.start()

    # Training loop
    train_size = len(train_subset)
    t0 = time.time()

    for epoch in range(job.epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.amp.autocast(device_type):
                    out = model(x)
                    if job.task == "regression":
                        out = out.squeeze(-1)
                    loss = crit(out, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                out = model(x)
                if job.task == "regression":
                    out = out.squeeze(-1)
                loss = crit(out, y)
                loss.backward()
                opt.step()

        print(f"[{job.job_id}] epoch {epoch+1}/{job.epochs}", flush=True)

    total_time_s = time.time() - t0
    if gpu_mon is not None:
        gpu_mon.stop()

    # Final evaluation (after training completes)
    train_metrics = _evaluate(model, train_loader, device, task=job.task)
    val_metrics = _evaluate(model, val_loader, device, task=job.task)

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
    del train_loader, val_loader, model, opt, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result
