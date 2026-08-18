"""Artifact management for benchmark results."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any

from helpers import paths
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
    # Validation metrics. These used to live ONLY in each job's metrics.json,
    # which made the master CSV insufficient on its own: when the August 2026
    # VM was torn down, the per-run directories went with it and the accuracy
    # of every job had to be recovered from dangling git blobs. Recording them
    # here makes the CSV self-sufficient and the JSON tree a pure archive.
    "final_train_loss",
    "final_train_acc",
    "final_val_loss",
    "final_val_acc",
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


def _sync_header(path: Path, columns: list[str]) -> list[str]:
    """Return the field order to append with, upgrading the file if needed.

    WHY THIS EXISTS.  ``csv.DictWriter`` writes values positionally against the
    ``fieldnames`` it is given.  Appending rows built from a newer, longer
    column list onto a CSV whose header is the older, shorter one produces rows
    with more fields than the header — every reader then mis-assigns the tail
    columns, silently, with no error anywhere.  A campaign's results would be
    corrupted by the mere act of adding a metric.

    Three cases:

    - No file yet: the caller writes the current schema.
    - Header already matches (any order): reuse the file's own order.
    - Header is an older subset: back the file up, rewrite it with the new
      columns (blank for the rows that predate them), then append normally.

    A header carrying columns this code does not know about is left alone and
    appended to as-is, so an externally extended CSV is never truncated.
    """
    if not path.exists():
        return list(columns)

    with path.open("r", newline="") as fh:
        existing = next(csv.reader(fh), [])

    if not existing:
        return list(columns)
    if set(existing) == set(columns):
        return existing
    if not set(existing).issubset(columns):
        # Unknown columns present — respect the file, drop what does not fit.
        return existing

    backup = path.with_suffix(path.suffix + ".pre-schema-upgrade.bak")
    shutil.copy2(path, backup)
    with path.open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
    print(
        f"[artifacts] {path.name}: schema upgraded "
        f"({len(existing)} -> {len(columns)} columns). Backup: {backup.name}"
    )
    return list(columns)


def _append_row(path: Path, columns: list[str], row: dict[str, Any]) -> None:
    """Append one row, creating the file with a header when it is new."""
    Utils.safe_mkdir(path.parent)
    fieldnames = _sync_header(path, columns)
    write_header = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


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
        master_path = paths.runs_dir() / "master_individual.csv"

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
            "final_train_loss": result.get("final_train_loss"),
            "final_train_acc": result.get("final_train_acc"),
            "final_val_loss": result.get("final_val_loss"),
            "final_val_acc": result.get("final_val_acc"),
        }

        _append_row(master_path, INDIVIDUAL_COLUMNS, row)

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
        master_path = paths.runs_dir() / "master_groups.csv"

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

        _append_row(master_path, GROUP_COLUMNS, row)
