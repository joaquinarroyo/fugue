"""Artifact management for benchmark results."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from helpers.utils import Utils

# CSV column definitions aligned with benchmark methodology
INDIVIDUAL_COLUMNS = [
    "group_id",
    "job_id",
    "exp_id",
    "dataset",
    "model",
    "executor",
    "total_time_s",
    "total_samples",
    "throughput_sps",
    "gpu_util_mean",
    "gpu_util_max",
    "vram_peak_mb",
    "energy_j",
]

GROUP_COLUMNS = [
    "group_id",
    "exp_id",
    "executor",
    "mode",
    "K",
    "max_parallel",
    "T_group",
    "total_samples",
    "throughput_group",
    "energy_group",
    "gpu_util_mean",
    "gpu_util_max",
    "vram_peak_mb",
    "timestamp",
]


class ArtifactManager:
    """Handles saving artifacts for benchmark runs."""

    @staticmethod
    def save_run(run_dir: Path, result: Dict[str, Any]) -> None:
        """
        Save individual run artifacts.

        Creates:
        - config.json: job configuration
        - metrics.json: benchmark metrics
        - gpu_samples.csv: GPU time series (optional, for detailed analysis)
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
            # Benchmark metrics
            "total_time_s": result.get("total_time_s"),
            "total_samples": result.get("total_samples"),
            "throughput_sps": result.get("throughput_sps"),
            "gpu_util_mean": result.get("gpu_util_mean"),
            "gpu_util_max": result.get("gpu_util_max"),
            "vram_peak_mb": result.get("vram_peak_mb"),
            "energy_j": result.get("energy_j"),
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
        group_metrics: Dict[str, Any],
        individual_results: List[Dict[str, Any]],
    ) -> None:
        """
        Save group-level summary.

        Creates group_summary.json with:
        - Group metrics (max_parallel, T_group, throughput_group, energy_group)
        - List of job_ids in the group
        - Execution metadata
        """
        group_dir = Path(group_dir)
        Utils.safe_mkdir(group_dir)

        summary = {
            "group_id": group_id,
            "exp_id": group_metrics.get("exp_id"),
            "executor": group_metrics.get("executor"),
            "mode": group_metrics.get("mode"),
            "K": group_metrics.get("K"),
            "max_parallel": group_metrics.get("max_parallel"),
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
    def append_individual(result: Dict[str, Any], group_id: str, executor: str) -> None:
        """Append a row to runs/master_individual.csv."""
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
            "total_time_s": result.get("total_time_s"),
            "total_samples": result.get("total_samples"),
            "throughput_sps": result.get("throughput_sps"),
            "gpu_util_mean": result.get("gpu_util_mean"),
            "gpu_util_max": result.get("gpu_util_max"),
            "vram_peak_mb": result.get("vram_peak_mb"),
            "energy_j": result.get("energy_j"),
        }

        file_exists = master_path.exists()
        with open(master_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=INDIVIDUAL_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    @staticmethod
    def append_group(group_metrics: Dict[str, Any]) -> None:
        """Append a row to runs/master_groups.csv."""
        master_path = Path("runs") / "master_groups.csv"
        Utils.safe_mkdir(master_path.parent)

        row = {
            "group_id": group_metrics.get("group_id"),
            "exp_id": group_metrics.get("exp_id"),
            "executor": group_metrics.get("executor"),
            "mode": group_metrics.get("mode"),
            "K": group_metrics.get("K"),
            "max_parallel": group_metrics.get("max_parallel"),
            "T_group": group_metrics.get("T_group"),
            "total_samples": group_metrics.get("total_samples"),
            "throughput_group": group_metrics.get("throughput_group"),
            "energy_group": group_metrics.get("energy_group"),
            "gpu_util_mean": group_metrics.get("gpu_util_mean"),
            "gpu_util_max": group_metrics.get("gpu_util_max"),
            "vram_peak_mb": group_metrics.get("vram_peak_mb"),
            "timestamp": group_metrics.get("timestamp"),
        }

        file_exists = master_path.exists()
        with open(master_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=GROUP_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
