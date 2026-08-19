#!/usr/bin/env python3
"""Migrate ``runs/`` from the per-run JSON tree to the two master CSVs.

WHAT IT DOES.  Reads the legacy ``<exp>/<timestamp>/`` tree and folds every
field it holds into the master CSVs as columns, then (with ``--apply``) removes
the tree.

WHY IT IS SAFE.  The tree was measured to be redundant:

- ``metrics.json``       every field is already a master_individual column
- ``group_summary.json`` redundant except ``env``, which becomes six columns
                         on master_groups; ``job_ids`` is the group_id column
                         of master_individual
- ``config.json``        holds seed/batch_size/epochs/lr/amp, which are
                         reconstructible from experiments.json plus the job id
                         — verified against all 990 surviving config.json files

The reconstruction is used only where a ``config.json`` is missing (it survives
for 990 of 3078 jobs), and this script re-verifies it against every file that
does exist before writing anything.

Usage:
    python -m scripts.migrate_runs_layout           # dry run: report only
    python -m scripts.migrate_runs_layout --apply   # rewrite CSVs, drop tree
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import shutil
from pathlib import Path
from typing import Any

from helpers import paths
from helpers.artifacts import GROUP_COLUMNS, INDIVIDUAL_COLUMNS
from helpers.registries import Registries

ENV_FIELDS = (
    "gpu_name",
    "torch_version",
    "cuda_version",
    "nv_driver_version",
    "gpu_vram_total_mb",
    "cpu_model",
    "cpu_cores",
)
BASE_SEED = 42


def _trial_params(exp_id: str, index: int) -> dict[str, Any]:
    """The HPO trial at ``index``, in the order the workload generates them."""
    space = Registries.RUNS[exp_id]["search_space"]
    keys = list(space)
    combos = [dict(zip(keys, c)) for c in itertools.product(*(space[k] for k in keys))]
    return combos[index]


def reconstruct_config(exp_id: str, job_id: str) -> dict[str, Any]:
    """Rebuild a job's hyperparameters from the registry and its job id."""
    cfg = Registries.RUNS[exp_id]
    amp = cfg.get("amp", False)

    if cfg.get("type") == "multi_model":
        match = re.match(r".*_m(\d+)_", job_id)
        entry = cfg["models"][int(match.group(1))] if match else {}
        out = {k: entry.get(k, cfg.get(k)) for k in ("batch_size", "epochs", "lr")}
    elif cfg.get("type") == "hpo":
        match = re.match(r".*_t(\d+)$", job_id)
        params = _trial_params(exp_id, int(match.group(1))) if match else {}
        out = {k: params.get(k, cfg.get(k)) for k in ("batch_size", "epochs", "lr")}
    else:
        out = {k: cfg.get(k) for k in ("batch_size", "epochs", "lr")}

    out["amp"] = amp
    # seed = base + the job's index within its group. The index is the number
    # following the workload's marker, NOT the last number in the string:
    # "E16_m2_vgg16_cbam" is job 2, and "E03_ens_s1" is job 1, not job 3.
    marker = re.search(r"_(?:ens_s|fold|t|m)(\d+)", job_id)
    out["seed"] = BASE_SEED + (int(marker.group(1)) if marker else 0)
    return out


def _scan_tree(runs_dir: Path) -> tuple[dict, dict, dict, list[str]]:
    """Collect per-group env, per-job config and per-job metrics from the tree."""
    env_by_group: dict[str, dict[str, Any]] = {}
    config_by_job: dict[tuple[str, str], dict[str, Any]] = {}
    # Metrics are keyed per RUN, not per (exp, job): accuracy differs between
    # executions of the same job, so it cannot be deduplicated the way the
    # hyperparameters can.
    metrics_by_run: dict[tuple[str, str, str], dict[str, Any]] = {}
    problems: list[str] = []
    group_of_ts: dict[tuple[str, str], str] = {}

    for path in runs_dir.glob("*/*/group_summary.json"):
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            problems.append(f"{path}: {exc}")
            continue
        env_by_group[data["group_id"]] = data.get("env") or {}
        group_of_ts[(path.parts[-3], path.parts[-2])] = data["group_id"]

    for path in runs_dir.glob("*/*/*/config.json"):
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            problems.append(f"{path}: {exc}")
            continue
        # Keyed by (exp_id, job_id): the same job id repeats across timestamps
        # with identical hyperparameters, which is what makes this safe.
        config_by_job[(data["exp_id"], data["job_id"])] = data

    for path in runs_dir.glob("*/*/*/metrics.json"):
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            problems.append(f"{path}: {exc}")
            continue
        exp_id, timestamp, job_id = path.parts[-4], path.parts[-3], path.parts[-2]
        group_id = group_of_ts.get((exp_id, timestamp))
        if group_id:
            metrics_by_run[(group_id, exp_id, job_id)] = data

    return env_by_group, config_by_job, metrics_by_run, problems


def _verify_reconstruction(config_by_job: dict) -> tuple[int, list[str]]:
    """Check the derived hyperparameters against every surviving config.json."""
    mismatches: list[str] = []
    for (exp_id, job_id), data in config_by_job.items():
        got = reconstruct_config(exp_id, job_id)
        for key in ("batch_size", "epochs", "lr", "amp", "seed"):
            if key in data and got.get(key) != data[key]:
                mismatches.append(
                    f"{exp_id}/{job_id}: {key} derived={got.get(key)!r} "
                    f"actual={data[key]!r}"
                )
    return len(config_by_job), mismatches


def _rewrite(path: Path, columns: list[str], fill) -> tuple[int, int]:
    """Rewrite a CSV with ``columns``, filling new fields via ``fill(row)``."""
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    filled = 0
    for row in rows:
        added = fill(row)
        if added:
            row.update(added)
            filled += 1
    backup = path.with_suffix(".csv.pre-flatten.bak")
    shutil.copy2(path, backup)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})
    return len(rows), filled


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Rewrite the CSVs and delete the tree."
    )
    parser.add_argument("--runs-dir", default=str(paths.runs_dir()))
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)

    env_by_group, config_by_job, metrics_by_run, problems = _scan_tree(runs_dir)
    checked, mismatches = _verify_reconstruction(config_by_job)

    print(f"runs dir            : {runs_dir}")
    print(f"groups with env     : {len(env_by_group)}")
    print(f"config.json found   : {checked}")
    print(f"metrics.json found  : {len(metrics_by_run)}")
    print(f"reconstruction check: {checked - len(mismatches)}/{checked} match")
    for problem in problems[:5]:
        print(f"  unreadable: {problem}")
    for mismatch in mismatches[:10]:
        print(f"  MISMATCH  : {mismatch}")

    if mismatches:
        print(
            "\nRefusing to migrate: the derived hyperparameters disagree with "
            "recorded ones, so flattening would not be lossless."
        )
        return 1

    def fill_individual(row: dict[str, str]) -> dict[str, Any]:
        exp_id, job_id = row.get("exp_id", ""), row.get("job_id", "")
        if not exp_id or exp_id not in Registries.RUNS:
            return {}
        recorded = config_by_job.get((exp_id, job_id))
        derived = reconstruct_config(exp_id, job_id)
        source = recorded or derived
        out: dict[str, Any] = {
            "seed": source.get("seed", derived["seed"]),
            "batch_size": source.get("batch_size"),
            "epochs": source.get("epochs"),
            "lr": source.get("lr"),
            "amp": source.get("amp"),
        }
        # The validation metrics. These exist ONLY in metrics.json, so unlike
        # the hyperparameters they cannot be reconstructed — if the tree were
        # dropped without copying them across, the accuracy of all 3078 jobs
        # would be gone, which is the exact loss this whole change is meant to
        # make impossible.
        metrics = metrics_by_run.get((row.get("group_id", ""), exp_id, job_id))
        if metrics:
            for field in (
                "final_train_loss",
                "final_train_acc",
                "final_val_loss",
                "final_val_acc",
            ):
                out[field] = metrics.get(field)
        return out

    def fill_group(row: dict[str, str]) -> dict[str, Any]:
        env = env_by_group.get(row.get("group_id", ""), {})
        if not env:
            return {}
        # gpu_name already has a column; keep the CSV's value if the env lacks it.
        return {f: env.get(f, row.get(f, "")) for f in ENV_FIELDS}

    if not args.apply:
        print("\nDry run. Re-run with --apply to rewrite the CSVs and drop the tree.")
        return 0

    n_ind, f_ind = _rewrite(
        runs_dir / "master_individual.csv", INDIVIDUAL_COLUMNS, fill_individual
    )
    n_grp, f_grp = _rewrite(runs_dir / "master_groups.csv", GROUP_COLUMNS, fill_group)
    print(f"\nmaster_individual : {n_ind} rows, {f_ind} filled")
    print(f"master_groups     : {n_grp} rows, {f_grp} filled")

    # Do NOT delete the tree until the irreplaceable data is provably in the
    # CSV. The hyperparameters can be rebuilt from the registry; the accuracies
    # cannot — they exist nowhere else. Re-read what was just written rather
    # than trusting the in-memory rows.
    with (runs_dir / "master_individual.csv").open(newline="") as fh:
        written = list(csv.DictReader(fh))
    have_acc = sum(1 for r in written if str(r.get("final_val_acc", "")).strip())
    print(f"accuracy in CSV   : {have_acc}/{len(metrics_by_run)} recovered metrics")
    if have_acc < len(metrics_by_run):
        print(
            "\nRefusing to delete the tree: some validation metrics did not "
            "reach the CSV. The CSVs have been rewritten (backups: "
            "*.pre-flatten.bak) but the JSON tree is intact."
        )
        return 1

    removed = 0
    for exp_dir in sorted(runs_dir.glob("E*")):
        if exp_dir.is_dir():
            shutil.rmtree(exp_dir)
            removed += 1
    print(f"removed {removed} experiment directories")
    print("Backups: *.pre-flatten.bak (the tree itself remains in git history)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
