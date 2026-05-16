"""Core training logic for benchmark experiments."""

from __future__ import annotations

import math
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
from helpers.splitting import SplitSpec, Splitter
from helpers.utils import Utils

torch.set_float32_matmul_precision("high")  # TF32 matmul on Turing+ (T4, L4, ...)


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
    compile: bool = False


class TrainingManager:
    """Static utilities for single-job training and DataLoader construction."""

    @staticmethod
    def _evaluate(
        model: nn.Module,
        loader: DataLoader,
        device: torch.device,
        task: str = "classification",
    ) -> dict[str, float]:
        """Evaluate model on a data loader.

        Returns dict with 'loss' and 'acc'. For regression, 'acc' is R².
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
                    x, y = (
                        x.to(device, non_blocking=True),
                        y.to(device, non_blocking=True),
                    )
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
        elif task == "language_modeling":
            # Next-token-prediction: logits ``(B, S, V)``, targets ``(B, S)``.
            # Loss is mean CE over (B*S) tokens; "acc" is top-1 token accuracy
            # (a monotone proxy for inverse perplexity, kept on the same scale
            # as classification accuracy so reporting code stays uniform).
            crit = nn.CrossEntropyLoss()
            correct = 0

            with torch.no_grad():
                for x, y in loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    logits = model(x)  # (B, S, V)
                    b, s, v = logits.shape
                    flat_logits = logits.reshape(b * s, v)
                    flat_y = y.reshape(b * s)
                    loss = crit(flat_logits, flat_y)
                    n_tokens = b * s
                    total_loss += loss.item() * n_tokens
                    correct += (flat_logits.argmax(dim=1) == flat_y).sum().item()
                    total += n_tokens

            return {
                "loss": total_loss / total if total > 0 else 0.0,
                "acc": correct / total if total > 0 else 0.0,
            }
        else:
            crit = nn.CrossEntropyLoss()
            correct = 0

            with torch.no_grad():
                for x, y in loader:
                    x, y = (
                        x.to(device, non_blocking=True),
                        y.to(device, non_blocking=True),
                    )
                    logits = model(x)
                    loss = crit(logits, y)
                    total_loss += loss.item() * x.size(0)
                    correct += (logits.argmax(dim=1) == y).sum().item()
                    total += x.size(0)

            return {
                "loss": total_loss / total if total > 0 else 0.0,
                "acc": correct / total if total > 0 else 0.0,
            }

    @staticmethod
    def _make_optimizer_scaler_crit(
        job: JobSpec,
        model: nn.Module,
        device: torch.device,
    ) -> tuple[optim.Optimizer, torch.amp.GradScaler | None, nn.Module]:
        """Build optimizer, AMP scaler, and loss criterion from a JobSpec."""
        opt_kwargs = dict(job.optimizer_kwargs)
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
            torch.amp.GradScaler("cuda")
            if (job.amp and device.type == "cuda")
            else None
        )
        # Both classification and language_modeling use cross-entropy; the
        # language_modeling branch in ``_run_one_epoch`` reshapes logits/targets
        # before applying it, so the criterion itself is the same here.
        crit: nn.Module = (
            nn.MSELoss() if job.task == "regression" else nn.CrossEntropyLoss()
        )
        return opt, scaler, crit

    @staticmethod
    def _run_one_epoch(
        model: nn.Module,
        train_loader: DataLoader,
        opt: optim.Optimizer,
        scaler: torch.amp.GradScaler | None,
        crit: nn.Module,
        device: torch.device,
        device_type: str,
        job: JobSpec,
    ) -> None:
        """Run one training epoch (forward + backward + optimizer step)."""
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
                    elif job.task == "language_modeling":
                        # ``out`` (B, S, V), ``y`` (B, S) → flatten for CE.
                        b, s, v = out.shape
                        loss = crit(out.reshape(b * s, v), y.reshape(b * s))
                    else:
                        loss = crit(out, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                out = model(x)
                if job.task == "regression":
                    out = out.squeeze(-1)
                    loss = crit(out, y)
                elif job.task == "language_modeling":
                    b, s, v = out.shape
                    loss = crit(out.reshape(b * s, v), y.reshape(b * s))
                else:
                    loss = crit(out, y)
                loss.backward()
                opt.step()

    @staticmethod
    def _run_training_loop(
        job: JobSpec,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        device_type: str,
    ) -> tuple[float, dict, dict]:
        """Run the full epoch loop and return (total_time_s, train_metrics, val_metrics)."""
        opt, scaler, crit = TrainingManager._make_optimizer_scaler_crit(
            job, model, device
        )
        t0 = time.time()
        for epoch in range(job.epochs):
            TrainingManager._run_one_epoch(
                model, train_loader, opt, scaler, crit, device, device_type, job
            )
            print(f"[{job.job_id}] epoch {epoch + 1}/{job.epochs}", flush=True)
        total_time_s = time.time() - t0
        train_metrics = TrainingManager._evaluate(
            model, train_loader, device, task=job.task
        )
        val_metrics = TrainingManager._evaluate(
            model, val_loader, device, task=job.task
        )
        return total_time_s, train_metrics, val_metrics

    @staticmethod
    def job_to_ray_dict(job: JobSpec, seed: int, gpu_index: int) -> dict:
        """Serialize a JobSpec to a picklable dict for Ray tasks or Tune."""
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
            "optimizer": job.optimizer,
            "optimizer_kwargs": list(job.optimizer_kwargs),
            "task": job.task,
            "compile": job.compile,
            "seed": seed,
            "gpu_index": gpu_index,
        }

    @staticmethod
    def ray_dict_to_job(d: dict) -> tuple[JobSpec, int, int]:
        """Deserialize a dict back to a (JobSpec, seed, gpu_index) tuple."""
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
            optimizer=d.get("optimizer", "adamw"),
            optimizer_kwargs=tuple(tuple(p) for p in d.get("optimizer_kwargs", [])),
            task=d.get("task", "classification"),
            compile=d.get("compile", False),
        )
        return job, d["seed"], d["gpu_index"]

    @staticmethod
    def make_dataloaders(
        train_subset,
        val_subset,
        batch_size: int,
        num_workers: int,
        device: torch.device,
        seed: int,
        *,
        drop_last_train: bool = False,
    ) -> tuple[DataLoader, DataLoader]:
        """Create train and val DataLoaders with standard benchmark settings.

        ``drop_last_train`` is opt-in for callers that need static train-batch
        shapes (e.g. UnifiedNN with ``mode='reduce-overhead'`` for CUDA Graph
        capture).  Default preserves seq/MPS/Ray byte-identical behavior.
        """
        use_pin = device.type == "cuda"
        mp_ctx = "fork" if num_workers > 0 else None
        w_init_fn = Utils.make_worker_init_fn(seed)
        train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=(num_workers > 0),
            worker_init_fn=w_init_fn,
            multiprocessing_context=mp_ctx,
            drop_last=drop_last_train,
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin,
            persistent_workers=(num_workers > 0),
            worker_init_fn=w_init_fn,
            multiprocessing_context=mp_ctx,
        )
        return train_loader, val_loader

    @staticmethod
    def maybe_compile(
        model: nn.Module,
        job: JobSpec,
        device: torch.device,
        *,
        mode: str = "default",
    ) -> nn.Module:
        """Apply torch.compile if requested and device is CUDA, with logging.

        ``mode`` is forwarded to ``torch.compile``.  Default ``"default"``
        preserves seq/MPS/Ray behavior; UnifiedNN passes ``"reduce-overhead"``
        to enable CUDA Graphs (collapses K*M kernel launches into a single
        replay per step, eliminating per-launch CPU dispatch cost).
        """
        if not (job.compile and device.type == "cuda"):
            return model
        try:
            print(
                f"  [compile] torch.compile({job.model}, mode={mode}) [{job.job_id}]",
                flush=True,
            )
            model = torch.compile(model, mode=mode)
            print(f"  [compile] ok ({job.model}) [{job.job_id}]", flush=True)
        except Exception as exc:
            print(
                f"  [compile] failed ({job.model}) [{job.job_id}]: {exc}",
                flush=True,
            )
        return model

    @staticmethod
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

        # num_workers priority: direct param > auto-detect
        if num_workers is None:
            num_workers = os.cpu_count() or 0

        # Get dataset
        train_ds, _, n_classes, in_shape = Registries.get_dataset(job.dataset)

        # Apply split (CV / holdout / fixed)
        train_subset, val_subset = Splitter.make_split(train_ds, job.split)

        if train_subset is None:
            train_subset = train_ds
        if val_subset is None:
            # For "fixed" split, use train as val (just for sanity check)
            val_subset = train_subset

        # Create model
        model = Registries.get_model(
            job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
        ).to(device)
        model = TrainingManager.maybe_compile(model, job, device)

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset, val_subset, job.batch_size, num_workers, device, seed
        )

        # GPU Monitor (only in sequential mode; parallel uses group-level monitor)
        gpu_mon = None
        if monitor_gpu:
            gpu_mon = GPUMonitor(gpu_index=gpu_index)
            gpu_mon.start()

        train_size = len(train_subset)
        total_time_s, train_metrics, val_metrics = TrainingManager._run_training_loop(
            job, model, train_loader, val_loader, device, device_type
        )

        if gpu_mon is not None:
            gpu_mon.stop()

        # Compute benchmark metrics
        total_samples = train_size * job.epochs
        throughput_sps = total_samples / total_time_s if total_time_s > 0 else 0.0

        gpu_summary = gpu_mon.summary() if gpu_mon is not None else {}
        env_info = HardwareInfo.get_env_info(gpu_index=gpu_index)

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
            "compile": job.compile,
            "early_stopped": False,
            "epochs_run": job.epochs,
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
        del train_loader, val_loader, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        return result


# ── Ray actor ─────────────────────────────────────────────────────────────────


class TrainActor:
    """Pre-warmed Ray actor for ensemble/CV jobs.

    CUDA context, dataset, and DataLoader workers are initialised once in
    __init__ and reused across run() calls, eliminating per-job cold-start
    overhead (~200–700 ms on first CUDA init + dataset I/O).
    """

    def __init__(
        self,
        dataset_name: str | None,
        gpu_index: int,
        num_workers: int,
        eff_parallel: int,
        k_jobs: int = 1,
    ) -> None:
        # ── CUDA setup (once) ─────────────────────────────────────────
        self.device, self.device_type = Utils.get_device(gpu_index)
        if self.device.type == "cuda" and eff_parallel > 1:
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, 1.2 / eff_parallel), gpu_index
            )
        torch.backends.cudnn.benchmark = True

        # ── Datasets (lazy, keyed by name) ────────────────────────────
        # Homogeneous workloads pre-load the only dataset they will see;
        # heterogeneous (multi_model) workloads pass dataset_name=None and
        # let run() populate the cache on demand.
        self._datasets: dict[str, tuple[Any, int, tuple]] = {}
        if dataset_name is not None:
            train_ds, _, n_classes, in_shape = Registries.get_dataset(dataset_name)
            self._datasets[dataset_name] = (train_ds, n_classes, in_shape)

        # ── Reused params ─────────────────────────────────────────────
        self.num_workers = num_workers
        self.eff_parallel = eff_parallel
        self.gpu_index = gpu_index

        # ── DataLoader LRU cache ──────────────────────────────────────
        # Greedy scheduling means a fast actor may occasionally see more
        # distinct splits than ceil(K / P), causing an LRU eviction and
        # DataLoader re-creation (~50-100 ms).  This is acceptable: the
        # cap keeps persistent_workers processes bounded (2 * nw per entry).
        self._max_cached: int = math.ceil(k_jobs / eff_parallel)
        self._loader_cache: dict[tuple, tuple[DataLoader, DataLoader]] = {}
        self._loader_lru: list[tuple] = []  # oldest-first

    def _get_or_create_loaders(
        self,
        job: JobSpec,
        train_subset,
        val_subset,
        seed: int,
    ) -> tuple[DataLoader, DataLoader]:
        """Return cached (train, val) DataLoaders, creating them on miss.

        Uses an LRU eviction policy bounded by ``_max_cached`` entries so
        persistent-worker processes don't pile up across CV folds.
        """
        cache_key = (job.batch_size, id(train_subset), id(val_subset))

        if cache_key in self._loader_cache:
            self._loader_lru.remove(cache_key)
            self._loader_lru.append(cache_key)
            return self._loader_cache[cache_key]

        # Evict oldest entry when at capacity
        while len(self._loader_cache) >= self._max_cached:
            evict_key = self._loader_lru.pop(0)
            del self._loader_cache[evict_key]

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset,
            val_subset,
            job.batch_size,
            self.num_workers,
            self.device,
            seed,
        )
        self._loader_cache[cache_key] = (train_loader, val_loader)
        self._loader_lru.append(cache_key)
        return train_loader, val_loader

    def run(self, job_dict: dict) -> dict:
        job, seed, _ = TrainingManager.ray_dict_to_job(job_dict)
        Utils.set_seed(seed)

        if job.dataset not in self._datasets:
            ds, _, n_cls, ishape = Registries.get_dataset(job.dataset)
            self._datasets[job.dataset] = (ds, n_cls, ishape)
        train_ds, n_classes, in_shape = self._datasets[job.dataset]

        train_subset, val_subset = Splitter.make_split(train_ds, job.split)
        if train_subset is None:
            train_subset = train_ds
        if val_subset is None:
            val_subset = train_subset

        model = Registries.get_model(
            job.model,
            n_classes=n_classes,
            in_shape=in_shape,
            dataset=job.dataset,
        ).to(self.device)
        model = TrainingManager.maybe_compile(model, job, self.device)

        train_loader, val_loader = self._get_or_create_loaders(
            job, train_subset, val_subset, seed
        )

        train_size = len(train_subset)
        total_time_s, train_metrics, val_metrics = TrainingManager._run_training_loop(
            job, model, train_loader, val_loader, self.device, self.device_type
        )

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
            "total_samples": train_size * job.epochs,
            "throughput_sps": (train_size * job.epochs) / total_time_s,
            "gpu_util_mean": None,
            "gpu_util_max": None,
            "vram_peak_mb": None,
            "energy_j": None,
            "compile": job.compile,
            "early_stopped": False,
            "epochs_run": job.epochs,
            "final_train_loss": train_metrics["loss"],
            "final_train_acc": train_metrics["acc"],
            "final_val_loss": val_metrics["loss"],
            "final_val_acc": val_metrics["acc"],
            "gpu_samples": [],
            "env": HardwareInfo.get_env_info(gpu_index=self.gpu_index),
            "seed": seed,
        }

        # Free per-job objects; dataset and CUDA context stay alive in actor
        del model

        return result


# ── Ray Tune trainable ────────────────────────────────────────────────────────


class HpoTrainable:
    """Ray Tune trainable for HPO with per-epoch metric reporting.

    Implemented as a callable class following the project's class-based convention.
    Ray Tune accepts any callable as a trainable, so this is passed directly to
    ``tune.with_resources(HpoTrainable(), ...)``.

    Expected config keys:
        job_dict:     serialized JobSpec (from job_to_ray_dict)
        num_workers:  DataLoader worker count
        eff_parallel: concurrency level (used for CUDA memory fraction)
    """

    def __call__(self, config: dict) -> None:
        import ray.train

        job, seed, gpu_index = TrainingManager.ray_dict_to_job(config["job_dict"])
        num_workers: int = config["num_workers"]
        eff_parallel: int = config["eff_parallel"]

        Utils.set_seed(seed)
        device, device_type = Utils.get_device(gpu_index)

        # Memory fraction must be set before any other CUDA call in this process
        if device.type == "cuda" and eff_parallel > 1:
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, 1.2 / eff_parallel), gpu_index
            )
            torch.cuda.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True

        train_ds, _, n_classes, in_shape = Registries.get_dataset(job.dataset)
        train_subset, val_subset = Splitter.make_split(train_ds, job.split)
        if train_subset is None:
            train_subset = train_ds
        if val_subset is None:
            val_subset = train_subset

        model = Registries.get_model(
            job.model, n_classes=n_classes, in_shape=in_shape, dataset=job.dataset
        ).to(device)
        model = TrainingManager.maybe_compile(model, job, device)

        train_loader, val_loader = TrainingManager.make_dataloaders(
            train_subset, val_subset, job.batch_size, num_workers, device, seed
        )

        opt, scaler, crit = TrainingManager._make_optimizer_scaler_crit(
            job, model, device
        )
        train_size = len(train_subset)
        t0 = time.time()
        for epoch in range(job.epochs):
            TrainingManager._run_one_epoch(
                model, train_loader, opt, scaler, crit, device, device_type, job
            )
            print(f"[{job.job_id}] epoch {epoch + 1}/{job.epochs}", flush=True)
            val_metrics = TrainingManager._evaluate(
                model, val_loader, device, task=job.task
            )
            elapsed = time.time() - t0
            ray.tune.report(
                {
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["acc"],
                    "epoch": epoch,
                    "total_time_s": elapsed,
                    "total_samples": train_size * (epoch + 1),
                }
            )
