"""Artifact management for benchmark results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from helpers.utils import Utils

# CSV column definitions aligned with benchmark methodology
INDIVIDUAL_COLUMNS = [
    "group_id",
    "job_id",
    "exp_id",
    "dataset",
    "model",
    "executor",
    "compile",
    "num_workers",
    "total_time_s",
    "total_samples",
    "throughput_sps",
    "gpu_util_mean",
    "gpu_util_max",
    "vram_peak_mb",
    "energy_j",
    "early_stopped",
    "epochs_run",
    "gpu_name",
]

GROUP_COLUMNS = [
    "group_id",
    "exp_id",
    "executor",
    "compile",
    "mode",
    "size",
    "K",
    "max_parallel",
    "num_workers",
    "scheduler",
    "T_group",
    "total_samples",
    "throughput_group",
    "energy_group",
    "gpu_util_mean",
    "gpu_util_max",
    "vram_peak_mb",
    "timestamp",
    "unn_features",
    # La GPU en la que corrió el grupo. Vivía sólo en el `env` de
    # group_summary.json, así que los CSV maestros no permitían separar las
    # campañas de T4 de las de L4 y `figs.plotter.filter_by_gpu` no tenía por
    # dónde filtrar: encontraba la columna ausente y devolvía el DataFrame
    # entero sin avisar.
    "gpu_name",
]


class ArtifactManager:
    """
    Handles saving artifacts for benchmark runs.
    """

    @staticmethod
    def save_run(
        run_dir: Path, result: dict[str, Any], num_workers: int | None = None
    ) -> None:
        """
        Save individual run artifacts including config, metrics, and GPU samples.

        Args:
            run_dir: Directory path where run artifacts will be saved
            result: Dictionary containing run results and configuration
            num_workers: Number of DataLoader workers used for this job
        """
        run_dir = Path(run_dir)
        Utils.safe_mkdir(run_dir)

        # Config
        config = result.get("config", {})
        config["job_id"] = result.get("job_id")
        config["exp_id"] = result.get("exp_id")
        config["seed"] = result.get("seed")
        with open(run_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        # Metrics (benchmark + validation)
        metrics = {
            # Job configuration
            "compile": result.get("compile", False),
            "num_workers": num_workers,
            # Benchmark metrics
            "total_time_s": result.get("total_time_s"),
            "total_samples": result.get("total_samples"),
            "throughput_sps": result.get("throughput_sps"),
            "gpu_util_mean": result.get("gpu_util_mean"),
            "gpu_util_max": result.get("gpu_util_max"),
            "vram_peak_mb": result.get("vram_peak_mb"),
            "energy_j": result.get("energy_j"),
            "early_stopped": result.get("early_stopped", False),
            "epochs_run": result.get("epochs_run"),
            # Validation metrics (for CV/HPO realism)
            "final_train_loss": result.get("final_train_loss"),
            "final_train_acc": result.get("final_train_acc"),
            "final_val_loss": result.get("final_val_loss"),
            "final_val_acc": result.get("final_val_acc"),
        }
        with open(run_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        # GPU samples time series
        gpu_samples = result.get("gpu_samples", [])
        if gpu_samples:
            with open(run_dir / "gpu_samples.csv", "w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["t", "gpu_util_pct", "vram_mb", "power_w"]
                )
                writer.writeheader()
                writer.writerows(gpu_samples)

    @staticmethod
    def save_group(
        group_dir: Path,
        group_id: str,
        group_metrics: dict[str, Any],
        individual_results: list[dict[str, Any]],
    ) -> None:
        """
        Save group-level summary including metrics and job IDs.

        Args:
            group_dir: Directory path where group summary will be saved
            group_id: Unique identifier for the group
            group_metrics: Dictionary containing group-level metrics
            individual_results: List of individual job results in the group
        """
        group_dir = Path(group_dir)
        Utils.safe_mkdir(group_dir)

        summary: dict[str, Any] = {
            "group_id": group_id,
            "exp_id": group_metrics.get("exp_id"),
            "executor": group_metrics.get("executor"),
            "mode": group_metrics.get("mode"),
            "size": group_metrics.get("size"),
            "K": group_metrics.get("K"),
            "max_parallel": group_metrics.get("max_parallel"),
            "scheduler": group_metrics.get("scheduler"),
            "T_group": group_metrics.get("T_group"),
            "total_samples": group_metrics.get("total_samples"),
            "throughput_group": group_metrics.get("throughput_group"),
            "energy_group": group_metrics.get("energy_group"),
            "timestamp": group_metrics.get("timestamp"),
            "job_ids": [r.get("job_id") for r in individual_results],
            "env": individual_results[0].get("env") if individual_results else {},
        }

        with open(group_dir / "group_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    @staticmethod
    def append_individual(
        result: dict[str, Any], group_id: str, executor: str, num_workers: int | None
    ) -> None:
        """
        Append a row to runs/master_individual.csv master tracking file.

        Args:
            result: Dictionary containing individual run results
            group_id: Unique identifier for the execution group
            executor: Name of the executor used for this run
            num_workers: Number of DataLoader workers used for this job
        """
        master_path = Path("runs") / "master_individual.csv"
        Utils.safe_mkdir(master_path.parent)

        config = result.get("config", {})
        row = {
            "group_id": group_id,
            "job_id": result.get("job_id"),
            "exp_id": result.get("exp_id"),
            "dataset": config.get("dataset"),
            "model": config.get("model"),
            "executor": executor,
            "compile": result.get("compile", False),
            "num_workers": num_workers,
            "total_time_s": result.get("total_time_s"),
            "total_samples": result.get("total_samples"),
            "throughput_sps": result.get("throughput_sps"),
            "gpu_util_mean": result.get("gpu_util_mean"),
            "gpu_util_max": result.get("gpu_util_max"),
            "vram_peak_mb": result.get("vram_peak_mb"),
            "energy_j": result.get("energy_j"),
            "early_stopped": result.get("early_stopped", False),
            "epochs_run": result.get("epochs_run"),
            "gpu_name": result.get("env", {}).get("gpu_name", ""),
        }

        file_exists = master_path.exists()
        with open(master_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDIVIDUAL_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def append_group(
        group_metrics: dict[str, Any],
        individual_results: list[dict[str, Any]] | None = None,
    ) -> None:
        """
        Append a row to runs/master_groups.csv master tracking file.

        Args:
            group_metrics: Dictionary containing group-level metrics
            individual_results: Per-job results, used only to read the ``env``
                of the run (the GPU name lives there, not in group_metrics)
        """
        master_path = Path("runs") / "master_groups.csv"
        Utils.safe_mkdir(master_path.parent)

        row = {
            "group_id": group_metrics.get("group_id"),
            "exp_id": group_metrics.get("exp_id"),
            "executor": group_metrics.get("executor"),
            "compile": group_metrics.get("compile", False),
            "mode": group_metrics.get("mode"),
            "size": group_metrics.get("size"),
            "K": group_metrics.get("K"),
            "max_parallel": group_metrics.get("max_parallel"),
            "num_workers": group_metrics.get("num_workers"),
            "scheduler": group_metrics.get("scheduler"),
            "T_group": group_metrics.get("T_group"),
            "total_samples": group_metrics.get("total_samples"),
            "throughput_group": group_metrics.get("throughput_group"),
            "energy_group": group_metrics.get("energy_group"),
            "gpu_util_mean": group_metrics.get("gpu_util_mean"),
            "gpu_util_max": group_metrics.get("gpu_util_max"),
            "vram_peak_mb": group_metrics.get("vram_peak_mb"),
            "timestamp": group_metrics.get("timestamp"),
            # Only populated for unifiednn runs; empty string for other executors
            # so the column stays human-readable in spreadsheets.
            "unn_features": group_metrics.get("unn_features", ""),
            "gpu_name": (
                individual_results[0].get("env", {}).get("gpu_name", "")
                if individual_results
                else ""
            ),
        }

        file_exists = master_path.exists()
        with open(master_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=GROUP_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
