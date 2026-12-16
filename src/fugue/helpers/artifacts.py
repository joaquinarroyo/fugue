"""Artifact management for benchmark results."""

from __future__ import annotations

import csv
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from fugue.helpers import paths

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
    # process that trained the job (see training.callbacks.mark_warmup_done). No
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

#: What the run's environment contributes to each group row, read from the
#: ``env`` its jobs captured (``HardwareInfo.get_env_info``). One tuple for the
#: schema and the writer: two lists used to say it, and ``determinism`` was in
#: the env and in neither, so ``--deterministic`` never reached the CSV.
#:
#: The GPU, so a T4 campaign can be told from an L4 one; the CUDA stack and
#: driver the thesis cites as provenance; the compute mode, without which an
#: ``mp`` group whose clients never reached the MPS server looks like one that
#: did; and which cudnn mode ran. Denormalised on purpose: one read, no join.
ENV_COLUMNS: tuple[str, ...] = (
    "gpu_name",
    "torch_version",
    "cuda_version",
    "nv_driver_version",
    "gpu_compute_mode",
    "gpu_vram_total_mb",
    "cpu_model",
    "cpu_cores",
    "determinism",
)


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
    # With a process per job (MPS, Ray), the sum of the `max_parallel` largest
    # jobs' values; with one process for all of them (seq, unified model), the
    # largest. Plus, once, any process the group brought onto the device that
    # no job owns, such as the MPS server (see _group_steady_vram).
    "vram_steady_mb",
    "timestamp",
    *ENV_COLUMNS,
]


def _individual_columns() -> list[str]:
    """The per-job schema: the shared columns, with whatever the registered
    workloads and executors declare about a single job spliced after its
    identity and before its measurements."""
    from fugue.core.workloads import recorded_job_columns as workload_job_columns
    from fugue.helpers.registry import ordered_union
    from fugue.strategies import recorded_job_columns as executor_job_columns

    declared = ordered_union([workload_job_columns(), executor_job_columns()])
    cut = INDIVIDUAL_COLUMNS.index("total_time_s")
    return INDIVIDUAL_COLUMNS[:cut] + declared + INDIVIDUAL_COLUMNS[cut:]


def reserved_group_columns() -> set[str]:
    """Every group column the tool fills itself, whatever the experiment says."""
    from fugue.strategies import recorded_columns

    return set(_SHARED_GROUP_COLUMNS) | set(recorded_columns())


def _group_columns(experiment: tuple[str, ...] = ()) -> list[str]:
    """The group schema: the shared columns, with the fields the experiment
    asks to record after its identity (see ``helpers.experiments.
    recorded_fields``), and each strategy's own after the layout it chose and
    before the measurements it produced."""
    from fugue.strategies import recorded_columns

    shared = list(_SHARED_GROUP_COLUMNS)
    at = shared.index("mode") + 1
    shared[at:at] = [c for c in experiment if c not in shared]
    cut = shared.index("T_group")
    return shared[:cut] + recorded_columns() + shared[cut:]


#: The schema as it stands at import. Writers call ``_group_columns()``
#: again rather than using this, because a plugin that imports this module
#: before it registers its executor would otherwise freeze the schema without
#: its column — and the value would be dropped on the way out, silently.
GROUP_COLUMNS = _group_columns()


def _refuse_old_header(path: Path, existing: list[str]) -> None:
    """Raise if ``existing`` is a header this tool will not append to.

    ``unn_features`` was renamed to ``features`` before the redesign, and the
    migration that copied it over is gone: appending would rewrite the file
    with ``features`` blank.
    """
    if "unn_features" in existing and "features" not in existing:
        raise ValueError(
            f"{path} has the old 'unn_features' column: rename it to "
            "'features' in the header before appending to it"
        )


def refuse_old_results(runs: Path | None = None) -> None:
    """Raise if the group CSV under ``runs`` cannot be appended to.

    Checked before training, by the runner and by ``fugue validate``: found
    when the row is written, it cost the whole cell — trained, its per-job
    rows already appended, and no group row.
    """
    path = (runs or paths.runs_dir()) / "master_groups.csv"
    if not path.exists():
        return
    with path.open("r", newline="") as fh:
        _refuse_old_header(path, next(csv.reader(fh), []))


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
    - Header lacks one: back the file up and rewrite it with the current
      columns, blank for the rows that predate them, then append normally.

    Columns this code does not know about (a plugin's that is not loaded now)
    are kept, after the known ones, so an extended CSV is never truncated.
    """
    if not path.exists():
        return list(columns)

    with path.open("r", newline="") as fh:
        existing = next(csv.reader(fh), [])

    if not existing:
        return list(columns)

    _refuse_old_header(path, existing)

    if set(columns) <= set(existing):
        return existing

    target = list(columns)
    target += [c for c in existing if c not in target]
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
            writer.writerow({col: row.get(col, "") for col in target})
    os.replace(partial, path)
    print(
        f"[artifacts] {path.name}: schema upgraded "
        f"({len(existing)} -> {len(target)} columns). Backup: {backup.name}"
    )
    return target


def _append_row(path: Path, columns: list[str], row: dict[str, Any]) -> None:
    """Append one row, creating the file with a header when it is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _sync_header(path, columns)
    write_header = not path.exists()
    with path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_gpu_samples(result: dict[str, Any], group_id: str) -> None:
    """Persist the GPU sampling time series of one job, when there is one.

    The only per-job artifact that is not a single row, so the only one that
    cannot live in the master CSVs.
    """
    gpu_samples = result.get("gpu_samples", [])
    if not gpu_samples:
        return
    out_dir = paths.runs_dir() / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    job_id = result.get("job_id", "unknown")
    with open(out_dir / f"{group_id}__{job_id}.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["t", "gpu_util_pct", "vram_mb", "power_w"]
        )
        writer.writeheader()
        writer.writerows(gpu_samples)


#: Per-job columns read from the job's ``config`` rather than from the result.
_FROM_CONFIG = ("dataset", "model", "batch_size", "epochs", "lr", "amp")

#: What a column says when the run did not set it, where blank would misread.
_GROUP_DEFAULTS: dict[str, Any] = {
    "compile": False,
    "compile_mode": "",
    "drop_last": "",
}
_JOB_DEFAULTS: dict[str, Any] = {**_GROUP_DEFAULTS, "early_stopped": False}


@dataclass
class RunRecord:
    """One run, as it lands in the two master CSVs.

    Built from what ran: the group row the dispatcher aggregated
    (:meth:`Dispatcher.aggregate`), the result each job returned, and what only
    the runner knows (which experiment, which seeds, when). The rows come out
    of here and nowhere else; the runner no longer writes its context into the
    dispatcher's dict for a writer to read back out.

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

    #: The group row as the dispatcher aggregated it.
    group: dict[str, Any]
    #: One result per job, as the trainers returned them.
    jobs: list[dict[str, Any]] = field(default_factory=list)
    exp_id: str | None = None
    mode: str | None = None
    #: Fields the experiment asks to be copied to its group row, column to
    #: value (``helpers.experiments.recorded_fields``).
    record: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    split_seed: int | None = None
    config_id: str | None = None
    timestamp: str | None = None

    @property
    def group_id(self) -> str:
        return str(self.group.get("group_id"))

    def _context(self) -> dict[str, Any]:
        """What the runner adds to the group row; unset fields add nothing."""
        context = {
            "exp_id": self.exp_id,
            "mode": self.mode,
            "seed": self.seed,
            "split_seed": self.split_seed,
            "config_id": self.config_id,
            "timestamp": self.timestamp,
        }
        return {k: v for k, v in context.items() if v is not None}

    def group_row(self) -> dict[str, Any]:
        """The ``master_groups.csv`` row. The environment comes from the first
        job's ``env``: the GPU name and the CUDA stack live there."""
        row = {**_GROUP_DEFAULTS, **self.group, **self.record, **self._context()}
        env = self.jobs[0].get("env", {}) if self.jobs else {}
        for column in ENV_COLUMNS:
            row[column] = env.get(column, "")
        return row

    def job_row(
        self, result: dict[str, Any], columns: list[str] | None = None
    ) -> dict[str, Any]:
        """The ``master_individual.csv`` row of one job, against ``columns``
        (the per-job schema, worked out here when not given).

        The columns a workload or a strategy declares for a single job are read
        from the result first and from its ``extra`` second: the workload knows
        which point of a sweep the job is, the strategy what its own machinery
        did with it.
        """
        config = result.get("config", {})
        row = {
            **_JOB_DEFAULTS,
            **result,
            **{c: config.get(c) for c in _FROM_CONFIG},
            "group_id": self.group.get("group_id"),
            "executor": self.group.get("executor"),
            "num_workers": self.group.get("num_workers"),
            "gpu_name": result.get("env", {}).get("gpu_name", ""),
        }
        extra = result.get("extra") or {}
        shared = set(INDIVIDUAL_COLUMNS)
        for column in columns or _individual_columns():
            if column not in shared and column not in result:
                row[column] = extra.get(column)
        return row

    def write_jobs(self) -> None:
        path = paths.runs_dir() / "master_individual.csv"
        columns = _individual_columns()
        for result in self.jobs:
            _append_row(path, columns, self.job_row(result, columns))
            save_gpu_samples(result, self.group_id)

    def write_group(self) -> None:
        _append_row(
            paths.runs_dir() / "master_groups.csv",
            _group_columns(tuple(self.record)),
            self.group_row(),
        )
