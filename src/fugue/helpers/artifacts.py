"""Artifact management for benchmark results."""

from __future__ import annotations

import csv
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from fugue.helpers import paths
from fugue.helpers.utils import Utils

# CSV column definitions aligned with benchmark methodology
INDIVIDUAL_COLUMNS = [
    "group_id",
    "job_id",
    "exp_id",
    "dataset",
    "model",
    "executor",
    "compile",
    # The torch.compile mode, blank when nothing compiled. Until 2026-11 the
    # unified model compiled with reduce-overhead and the other three with
    # default, and no column said so: rows without it are that campaign.
    "compile_mode",
    # Whether the training loader dropped its short last batch. Rows without
    # it predate the 2026-12 rule: seq/MPS/Ray kept the tail, the unified
    # model dropped it where it stacks members' batches.
    "drop_last",
    "num_workers",
    # Which slice of the data this job trained on: the fold or trial index, and
    # how much of the training side it used (1.0 unless a learning curve asked
    # for less). Both used to survive only inside job_id, so telling one fold's
    # row from another's meant parsing a string.
    "split_id",
    "train_frac",
    "total_time_s",
    "total_samples",
    "throughput_sps",
    "gpu_util_mean",
    "gpu_util_max",
    "vram_peak_mb",
    # PyTorch's reserved peak after the first epoch, before evaluating, of the
    # process that trained the job (see TrainingManager.mark_warmup_done). No
    # CUDA context. A unified-model row carries its whole process, i.e. all K
    # models: do not add those rows up. Blank for one-epoch jobs and in rows
    # from before the column.
    "vram_steady_mb",
    "energy_j",
    "early_stopped",
    "epochs_run",
    "gpu_name",
    # Validation metrics. These used to live ONLY in each job's metrics.json,
    # which made the master CSV insufficient on its own: when the August 2026
    # VM was torn down, the per-run directories went with it and the accuracy
    # of every job had to be recovered from dangling git blobs.
    "final_train_loss",
    "final_train_acc",
    "final_val_loss",
    "final_val_acc",
    # The job's own hyperparameters, previously only in its config.json. They
    # are constant per experiment except under HPO, where each trial sweeps its
    # own — which is exactly the case where you need them to read the results.
    "seed",
    "batch_size",
    "epochs",
    "lr",
    "amp",
]

#: What every group row has, whatever ran it. The columns an executor records
#: for itself — Ray's scheduler, the unified model's feature signature — are
#: spliced in from the registry below rather than written out here: a column
#: only one executor can produce does not belong in a list everybody reads.
_SHARED_GROUP_COLUMNS = [
    "group_id",
    "exp_id",
    "executor",
    "compile",
    "compile_mode",  # see INDIVIDUAL_COLUMNS
    # What the run asked for (resume compares it); the individual rows say
    # what each job ran, which differs only where the unified model stacks.
    "drop_last",
    # What else tells two runs of one cell apart, for resume: the base seed
    # (each job adds its index to it), the split's, and a hash of the
    # experiment's definition (see helpers.experiments.config_id).
    "seed",
    "split_seed",
    "config_id",
    "mode",
    "size",
    "K",
    "max_parallel",
    "num_workers",
    "T_group",
    "total_samples",
    "throughput_group",
    "energy_group",
    "gpu_util_mean",
    "gpu_util_max",
    "vram_peak_mb",
    # Summed over concurrent processes (MPS, Ray), the largest job's elsewhere.
    "vram_steady_mb",
    "timestamp",
    # The GPU the group ran on. It lived only in group_summary.json's `env`,
    # so the master CSVs could not separate a T4 campaign from an L4 one, and
    # an analysis filtering by card found the column missing and kept every
    # row without a word.
    "gpu_name",
    # Execution environment, previously only inside group_summary.json. It is
    # the provenance the thesis cites (which CUDA stack, which driver), so it
    # belongs with the numbers it qualifies rather than in a sidecar file that
    # can be separated from them. Denormalised on purpose: one read, no join,
    # and `groupby("torch_version")` works straight off the results file.
    "torch_version",
    "cuda_version",
    "nv_driver_version",
    # Which compute mode the GPU was in decides whether several processes could
    # hold a context at once. An `mp` group whose clients never reached the MPS
    # server is indistinguishable from one that did unless this is written down.
    "gpu_compute_mode",
    "gpu_vram_total_mb",
    "cpu_model",
    "cpu_cores",
]


def _individual_columns() -> list[str]:
    """The per-job schema: the shared columns, with whatever the registered
    workloads and executors declare about a single job spliced after its
    identity and before its measurements."""
    from fugue.core.executors import recorded_job_columns as executor_job_columns
    from fugue.core.workloads import recorded_job_columns as workload_job_columns

    declared = workload_job_columns()
    declared += [c for c in executor_job_columns() if c not in declared]
    cut = INDIVIDUAL_COLUMNS.index("total_time_s")
    return INDIVIDUAL_COLUMNS[:cut] + declared + INDIVIDUAL_COLUMNS[cut:]


def _group_columns() -> list[str]:
    """The group schema: the shared columns, with each executor's own after
    the layout it chose and before the measurements it produced."""
    from fugue.core.executors import recorded_columns

    cut = _SHARED_GROUP_COLUMNS.index("T_group")
    return (
        _SHARED_GROUP_COLUMNS[:cut] + recorded_columns() + _SHARED_GROUP_COLUMNS[cut:]
    )


#: The schema as it stands at import. Writers call ``_group_columns()``
#: again rather than using this, because a plugin that imports this module
#: before it registers its executor would otherwise freeze the schema without
#: its column — and the value would be dropped on the way out, silently.
GROUP_COLUMNS = _group_columns()


#: Columns that changed name, old to new. A file written before a rename keeps
#: the old header, which is not a subset of the current schema — so without
#: this the "unknown columns, respect the file" branch wins and every new row
#: loses the renamed value twice over: written under a name the file does not
#: have, dropped on the way out, and blank in the column every reader reads.
#: The campaign in this repo was migrated by hand; this is for every other runs
#: directory, on a VM or in somebody else's work.
_RENAMED_COLUMNS = {"unn_features": "features"}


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
    - Header has every current column (any order): reuse the file's own order.
    - Header lacks one, or carries one that was since renamed: back the file
      up and rewrite it with the current columns, blank for the rows that
      predate them, then append normally.

    Columns this code does not know about (a plugin's that is not loaded now)
    are kept, after the known ones, so an extended CSV is never truncated.
    """
    if not path.exists():
        return list(columns)

    with path.open("r", newline="") as fh:
        existing = next(csv.reader(fh), [])

    if not existing:
        return list(columns)

    renamed = {old: new for old, new in _RENAMED_COLUMNS.items() if old in existing}
    if not renamed and set(columns) <= set(existing):
        return existing

    target = list(columns)
    target += [c for c in (renamed.get(c, c) for c in existing) if c not in target]
    # Dated, so a second upgrade does not overwrite the first one's backup.
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = path.with_suffix(f"{path.suffix}.pre-schema-upgrade-{stamp}.bak")
    shutil.copy2(path, backup)
    with path.open("r", newline="") as fh:
        rows = list(csv.DictReader(fh))
    # Written aside and renamed over the original, which is atomic: a run killed
    # half way leaves the old file whole instead of a truncated one.
    partial = path.with_suffix(path.suffix + ".partial")
    with partial.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=target)
        writer.writeheader()
        for row in rows:
            carried = {renamed.get(k, k): v for k, v in row.items()}
            writer.writerow({col: carried.get(col, "") for col in target})
    os.replace(partial, path)
    note = (
        f" ({', '.join(f'{o} -> {n}' for o, n in renamed.items())})" if renamed else ""
    )
    print(
        f"[artifacts] {path.name}: schema upgraded "
        f"({len(existing)} -> {len(target)} columns){note}. Backup: {backup.name}"
    )
    return target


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

    LAYOUT.  Everything a run produces lands in the two master CSVs.  The only
    thing written outside them is the GPU sampling time series, because it is
    the one artifact with more than one row per job.

        <runs>/master_groups.csv
        <runs>/master_individual.csv
        <runs>/samples/<group_id>__<job_id>.csv        (only when sampled)

    Runs used to also write a ``<exp>/<timestamp>/<job>/`` tree holding a
    ``config.json`` and ``metrics.json`` per job plus a ``group_summary.json``
    per group — 4573 files for the 504-run campaign.  Every field in them is
    now a column: ``metrics.json`` was fully redundant, ``group_summary.json``
    was redundant except its ``env``, and ``config.json`` held hyperparameters
    that are reconstructible from ``experiments.json`` and the job id.  The
    tree cost a lot and, when the campaign VM was deleted, still lost the
    accuracies it was the sole holder of.
    """

    @staticmethod
    def save_gpu_samples(result: dict[str, Any], group_id: str) -> None:
        """Persist the GPU sampling time series of one job, when there is one.

        The only per-job artifact that is not a single row, so the only one
        that cannot live in the master CSVs.
        """
        gpu_samples = result.get("gpu_samples", [])
        if not gpu_samples:
            return
        out_dir = paths.runs_dir() / "samples"
        Utils.safe_mkdir(out_dir)
        job_id = result.get("job_id", "unknown")
        with open(out_dir / f"{group_id}__{job_id}.csv", "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["t", "gpu_util_pct", "vram_mb", "power_w"]
            )
            writer.writeheader()
            writer.writerows(gpu_samples)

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
            "compile_mode": result.get("compile_mode", ""),
            "drop_last": result.get("drop_last", ""),
            "num_workers": num_workers,
            "split_id": result.get("split_id"),
            "train_frac": result.get("train_frac"),
            "total_time_s": result.get("total_time_s"),
            "total_samples": result.get("total_samples"),
            "throughput_sps": result.get("throughput_sps"),
            "gpu_util_mean": result.get("gpu_util_mean"),
            "gpu_util_max": result.get("gpu_util_max"),
            "vram_peak_mb": result.get("vram_peak_mb"),
            "vram_steady_mb": result.get("vram_steady_mb"),
            "energy_j": result.get("energy_j"),
            "early_stopped": result.get("early_stopped", False),
            "epochs_run": result.get("epochs_run"),
            "gpu_name": result.get("env", {}).get("gpu_name", ""),
            "final_train_loss": result.get("final_train_loss"),
            "final_train_acc": result.get("final_train_acc"),
            "final_val_loss": result.get("final_val_loss"),
            "final_val_acc": result.get("final_val_acc"),
            "seed": result.get("seed"),
            "batch_size": config.get("batch_size"),
            "epochs": config.get("epochs"),
            "lr": config.get("lr"),
            "amp": config.get("amp"),
        }

        # What the workload attached to this job, plus anything the executor
        # measured per job. Two sources because they know different things: the
        # workload knows which point of a sweep this job is, the executor knows
        # what its own machinery did with it. Read from ``extra`` first and from
        # the result itself second, so an executor can record without going
        # through the JobSpec it was handed.
        columns = _individual_columns()
        extra = result.get("extra") or {}
        for column in columns:
            if column in INDIVIDUAL_COLUMNS:
                continue
            value = result.get(column, extra.get(column))
            # Not `or ""`: a recorded 0 or False is a measurement, not a blank.
            row[column] = "" if value is None else value

        _append_row(master_path, columns, row)
        ArtifactManager.save_gpu_samples(result, group_id)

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
        columns = _group_columns()

        row = {
            "group_id": group_metrics.get("group_id"),
            "exp_id": group_metrics.get("exp_id"),
            "executor": group_metrics.get("executor"),
            "compile": group_metrics.get("compile", False),
            "compile_mode": group_metrics.get("compile_mode", ""),
            "drop_last": group_metrics.get("drop_last", ""),
            "seed": group_metrics.get("seed"),
            "split_seed": group_metrics.get("split_seed"),
            "config_id": group_metrics.get("config_id"),
            "mode": group_metrics.get("mode"),
            "size": group_metrics.get("size"),
            "K": group_metrics.get("K"),
            "max_parallel": group_metrics.get("max_parallel"),
            "num_workers": group_metrics.get("num_workers"),
            "T_group": group_metrics.get("T_group"),
            "total_samples": group_metrics.get("total_samples"),
            "throughput_group": group_metrics.get("throughput_group"),
            "energy_group": group_metrics.get("energy_group"),
            "gpu_util_mean": group_metrics.get("gpu_util_mean"),
            "gpu_util_max": group_metrics.get("gpu_util_max"),
            "vram_peak_mb": group_metrics.get("vram_peak_mb"),
            "vram_steady_mb": group_metrics.get("vram_steady_mb"),
            "timestamp": group_metrics.get("timestamp"),
        }
        # Whatever the executor that ran this declared it records. An empty
        # string for the executors that record nothing, so the column stays
        # readable in a spreadsheet. Naming those columns here meant the writer
        # knew which executor produces which — and a column somebody else's
        # executor records had nowhere to land.
        from fugue.core.executors import recorded_columns

        for column in recorded_columns():
            value = group_metrics.get(column)
            # `or ""` would turn a recorded 0 or False into a blank cell, and
            # the measurement would be gone with nothing to show for it.
            row[column] = "" if value is None else value
        env = individual_results[0].get("env", {}) if individual_results else {}
        for field in (
            "gpu_name",
            "torch_version",
            "cuda_version",
            "nv_driver_version",
            "gpu_compute_mode",
            "gpu_vram_total_mb",
            "cpu_model",
            "cpu_cores",
        ):
            row[field] = env.get(field, "")

        _append_row(master_path, columns, row)
