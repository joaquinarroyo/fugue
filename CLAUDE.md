# Tesina — Claude Code Project Guide

## What this project does

Benchmarks GPU concurrency strategies for neural network training on a single NVIDIA GPU.
Executors (sequential, MPS multiprocessing, Ray, UnifiedNN) run the same workloads (ensemble, CV, HPO, multi_model) across 17 experiments (E01–E17).
Results accumulate in `runs/master_groups.csv` and `runs/master_individual.csv`.

## Execution environment

**All experiments and pytest runs happen on a remote GCP VM with a real GPU** — typically a **T4 (16 GB)** for E01–E16, or an **L4 (24 GB)** when reproducing the UnifiedNN paper workloads (E16–E17). The L4 shares the Ada Lovelace architecture and 24 GB VRAM with the RTX 4090 used in Taki et al. 2024, making it the closest reproduction target available on GCP.

**If you are running on a machine without an NVIDIA GPU (e.g. local macOS dev box):**
- ❌ **Do NOT run experiments** (`python -m experiments.cli ...`, `scripts/run_*.sh`) — they require CUDA and will fail or fall back to CPU producing meaningless wall-clock data.
- ❌ **Do NOT run `pytest tests/`** — most tests import `torch` and depend on real GPU profiling paths. CI runs them on Linux + CPU torch wheels; that's the supported test environment.
- ❌ **Do NOT run `python -m registry.profile_resources`** — the profiler reads from NVML and runs real training loops.
- ✅ **Do** run `ruff check .`, `ruff format .`, `mypy` — these are pure static analysis and work anywhere.
- ✅ **Do** edit code, write docs, and reason about behavior — but defer actual execution to the user (who has a GCP VM ready) or to CI.

If unsure whether a command needs GPU, ask the user before running it.

## Key commands

```bash
# Activate environment
source venv/bin/activate

# Quality gates — run before committing (also enforced in CI)
pre-commit run --all-files       # ruff lint+format + mypy
ruff check .                     # lint only
ruff format .                    # auto-format
mypy                             # type check (paths from pyproject.toml)
pytest tests/                    # unit tests

# Compile LaTeX tables (tectonic is installed at /opt/homebrew/bin/tectonic)
cd docs/tex && tectonic tabla_seq_vs_mps_vs_ray.tex

# Run a single experiment (example: E01 with MPS, optional torch.compile)
python -m experiments.cli --exp E01 --exec mp --compile

# Run an HPO experiment with a Ray Tune scheduler
python -m experiments.cli --exp E12 --exec ray --scheduler asha

# Run all experiments (sequential baseline)
bash scripts/run_baseline.sh

# Run all experiments (MPS parallel)
bash scripts/run_parallel.sh

# Run all experiments (Ray)
bash scripts/run_ray.sh

# Run HPO experiments only with Ray, sweeping schedulers/compile modes
bash scripts/run_hpo_ray.sh

# Run all experiments (UnifiedNN — single-process / shared CUDA context)
bash scripts/run_unifiednn.sh

# Generate all plots + tables (4 comparisons, structured output)
python -m figs.gen_all_plots
python -m figs.gen_all_plots --lang en   # English labels (default: es)

# Generate plots only (manual, flexible)
python -m figs.plotter
```

## Architecture

Strategy pattern throughout `experiments/`:

```
ExperimentRunner (cli.py)
  ├── WorkloadStrategy    → EnsembleWorkload | CVWorkload | HPOWorkload
  └── ExecutionStrategy   → SequentialExecutor | MPSExecutor | RayExecutor | UnifiedNNExecutor
```

Key files:
```
registry/experiments.json    # E01–E15 definitions (dataset, model, type, size, ...)
registry/ram_profiles.json   # Empirical VRAM/RAM per (model, dataset) at max batch size

experiments/cli.py           # ExperimentRunner + CLI entry point (--compile, --scheduler)
experiments/executors.py     # SequentialExecutor, MPSExecutor, RayExecutor, UnifiedNNExecutor
experiments/workloads.py     # EnsembleWorkload, CVWorkload, HPOWorkload
experiments/unifiednn.py     # UnifiedNN backend: MultiModel + UnifiedTrainer{Ensemble,Homogeneous,PerModel}

helpers/training.py          # JobSpec (frozen dataclass) + train_one()
helpers/hardware.py          # GPUMonitor, estimate_max_parallel(), optimize_cluster_layout()
helpers/artifacts.py         # ArtifactManager: CSV/JSON persistence
helpers/registries.py        # ModelSpec, model/dataset registry
helpers/mps.py               # MPSManager: start/stop CUDA MPS daemon
helpers/splitting.py         # SplitSpec + make_split()
helpers/utils.py             # Shared utilities

registry/profile_resources.py  # Empirical VRAM/RAM profiler — writes ram_profiles.json
registry/sim_layouts.py        # Simulate cluster layout impact of profile changes

figs/plotter.py              # Plot functions — reads master CSVs
figs/gen_tables.py           # LaTeX table generators (4 tables, dynamic columns)
figs/gen_all_plots.py        # Master script: plots + tables → figs/{timestamp}/{approach}/
figs/i18n.py                 # String registry: pt(key) for plots, tt(key) for LaTeX; set_lang("es"|"en")
```

## Code conventions

- **Language**: English only — code, comments, identifiers, string values, log messages
- **Formatter / linter**: `ruff` (lint + format, replaces black + isort). Config in `pyproject.toml`.
- **Type checker**: `mypy` over `helpers/`, `experiments/`, `figs/`, `registry/`, `scripts/`, `tests/`. Heavy ML deps ignored via overrides.
- **Type hints**: required on all new functions; use `from __future__ import annotations`
- **Dataclasses**: `@dataclass(frozen=True)` for value objects (`JobSpec`, `SplitSpec`, `ModelSpec`)
- **New executors/workloads**: implement the ABC, register in `cli.py`
- **No over-engineering**: avoid helpers or abstractions used in only one place

## Dependencies

All Python deps live in `pyproject.toml` under `[project].dependencies` (single list — no dev/runtime split).
Install with `setup.sh` (handles APT packages + the cu126 torch index URL that PEP 621 cannot express).
The `requirements/` directory was removed.

## CI

`.github/workflows/ci.yml` runs three parallel jobs on push to `main` and on every PR:
- **ruff** — `ruff check` + `ruff format --check`
- **typecheck** — `mypy` (cached)
- **tests** — `pytest tests/` (CPU torch wheels)

Path filters skip CI on docs-only changes (`docs/`, `*.md`, `*.pdf`, `*.png`, `*.tex`, `figs/2026-*`, `runs/`).
Concurrency cancels in-flight runs when a new commit lands on the same ref.

## Concurrency estimation

`optimize_cluster_layout()` in `helpers/hardware.py` jointly optimises `(jobs, num_workers)`:
iterates over all feasible DataLoader worker counts, calls `estimate_max_parallel()` at each,
selects the config that maximises parallel jobs then DataLoader workers.
MPSExecutor uses one pass; RayExecutor uses two passes (head overhead → worker overhead).

## CSV schema

**master_groups.csv**: `group_id, exp_id, executor, compile, mode, size, K, max_parallel, num_workers, scheduler, T_group, total_samples, throughput_group, energy_group, gpu_util_mean, gpu_util_max, vram_peak_mb, timestamp`

**master_individual.csv**: `group_id, job_id, exp_id, dataset, model, executor, compile, num_workers, total_time_s, total_samples, throughput_sps, gpu_util_mean, gpu_util_max, vram_peak_mb, energy_j, early_stopped, epochs_run`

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

**Never add `Co-Authored-By: Claude` (or any Claude/Anthropic trailer) to commits.**

## Available skills

Use `/skill-name` or describe the task — Claude will invoke the right skill automatically:

| Skill | Triggers on |
|-------|-------------|
| `run-experiment` | Running, monitoring, or debugging experiments |
| `edit-experiment` | Adding or modifying experiments/registry |
| `analyze-results` | Reading CSVs, generating plots, computing metrics |
| `python-refactor` | Restructuring code, applying patterns |
| `git-commit` | Committing changes |
| `update-docs` | Auto-updating CHANGELOG, CLAUDE.md, README before a commit |
| `research` | Finding papers, related work, state of the art, literature review |
| `profile-ram` | Re-profiling, reading `ram_profiles.json`, simulating layout impact with `sim_layouts.py` |
| `latex-tables` | Formatting/improving LaTeX tables (booktabs, academic style) |
| `data-visualization` | Choosing chart types, building publication-quality figures with matplotlib/seaborn/plotly |
| `pandas-pro` | DataFrame manipulation, joins, groupby, time series, performance |
| `pytorch-patterns` | PyTorch best practices for training pipelines, model architectures, data loading |
