# Tesina — Claude Code Project Guide

## What this project does

Benchmarks GPU concurrency strategies for neural network training on a **single NVIDIA T4 GPU (15 GB VRAM)**.
Three executors (sequential, MPS multiprocessing, Ray) run the same workloads (ensemble, CV, HPO) across 15 experiments (E01–E15).
Results accumulate in `runs/master_groups.csv` and `runs/master_individual.csv`.

## Key commands

```bash
# Activate environment
source venv/bin/activate

# Run a single experiment (example: E01 with MPS)
python -m experiments.cli --exp E01 --executor mp

# Run all experiments (sequential baseline)
bash scripts/run_baseline.sh

# Run all experiments (MPS parallel)
bash scripts/run_parallel.sh

# Run all experiments (Ray)
bash scripts/run_ray.sh

# Generate all plots
python -m plots.plotter

# Sanity check (fast, one small experiment)
bash scripts/run_sanity_check.sh

# Run GPU saturation sweep (T4 only — measures throughput vs N concurrent jobs)
python scripts/run_saturation_sweep.py [--models mlp resnet18] [--epochs 3] [--max-n 20]

# Generate saturation analysis plots (after sweep)
python -m plots.saturation
bash scripts/run_saturation.sh  # convenience: sweep + plots in one command
```

## Architecture

Strategy pattern throughout `experiments/`:

```
ExperimentRunner (cli.py)
  ├── WorkloadStrategy    → EnsembleWorkload | CVWorkload | HPOWorkload
  └── ExecutionStrategy   → SequentialExecutor | MPSExecutor | RayExecutor
```

Key files:
```
registry/experiments.json    # E01–E15 definitions (dataset, model, type, size, ...)
registry/ram_profiles.json   # Empirical VRAM/RAM per (model, dataset) at max batch size

experiments/cli.py           # ExperimentRunner + CLI entry point
experiments/executors.py     # SequentialExecutor, MPSExecutor, RayExecutor
experiments/workloads.py     # EnsembleWorkload, CVWorkload, HPOWorkload

helpers/training.py          # JobSpec (frozen dataclass) + train_one()
helpers/hardware.py          # GPUMonitor, estimate_max_parallel(), optimize_cluster_layout(), compute_theoretical_limits()
helpers/artifacts.py         # ArtifactManager: CSV/JSON persistence
helpers/registries.py        # ModelSpec, model/dataset registry
helpers/mps.py               # MPSManager: start/stop CUDA MPS daemon
helpers/splitting.py         # SplitSpec + make_split()

plots/plotter.py             # All visualizations — reads master CSVs
plots/saturation.py          # Saturation analysis plots — reads saturation_sweep.csv

scripts/run_saturation_sweep.py  # Empirical saturation sweep via MPS
scripts/run_saturation.sh        # Convenience: sweep + generate saturation plots
```

## Code conventions

- **Language**: English only — code, comments, identifiers, string values, log messages
- **Formatter**: Black + isort (run before committing)
- **Type hints**: required on all new functions; use `from __future__ import annotations`
- **Dataclasses**: `@dataclass(frozen=True)` for value objects (`JobSpec`, `SplitSpec`, `ModelSpec`)
- **New executors/workloads**: implement the ABC, register in `cli.py`
- **No over-engineering**: avoid helpers or abstractions used in only one place

## Concurrency estimation

`optimize_cluster_layout()` in `helpers/hardware.py` jointly optimises `(jobs, num_workers)`:
iterates over all feasible DataLoader worker counts, calls `estimate_max_parallel()` at each,
selects the config that maximises parallel jobs then DataLoader workers.
MPSExecutor uses one pass; RayExecutor uses two passes (head overhead → worker overhead).

`compute_theoretical_limits()` computes four independent ceilings and returns the binding constraint:
`N_max_vram` (VRAM), `N_max_bw` (memory bandwidth), `N_max_compute` (SM utilization), `N_max_cpu` (CPU/RAM).
Takes single-job `sm_util_single_pct` and `mem_bw_util_single_pct` from `GPUMonitor.summary()`.

## CSV schema

**master_groups.csv**: `group_id, exp_id, executor, mode, size, K, max_parallel, T_group, total_samples, throughput_group, energy_group, gpu_util_mean, gpu_util_max, vram_peak_mb, timestamp`

**master_individual.csv**: `group_id, job_id, exp_id, dataset, model, executor, total_time_s, total_samples, throughput_sps, gpu_util_mean, gpu_util_max, vram_peak_mb, energy_j`

> `gpu_util_mean` is NaN in master_groups for `seq` — use per-job individual rows instead.

## Experiment size classification

| Size | Models | VRAM/job |
|------|--------|----------|
| `small` | MLP, SimpleCNN, MobileNetV3Small | < ~500 MB |
| `medium` | ResNet18 | ~2 GB |
| `large` | ResNet50 | ~5 GB |

## Commit convention

Conventional Commits — `feat`, `fix`, `refactor`, `add`, `docs`, `test`, `chore`, `perf`.
`add:` is used for non-code additions (results, plots, papers).

## Available skills

Use `/skill-name` or describe the task — Claude will invoke the right skill automatically:

| Skill | Triggers on |
|-------|-------------|
| `tesina-context` | Questions about project structure or design |
| `run-experiment` | Running, monitoring, or debugging experiments |
| `edit-experiment` | Adding or modifying experiments/registry |
| `analyze-results` | Reading CSVs, generating plots, computing metrics |
| `python-refactor` | Restructuring code, applying patterns |
| `git-commit` | Committing changes |
| `thesis-writing` | Drafting thesis sections |
| `research` | Finding papers, related work, state of the art, literature review |
