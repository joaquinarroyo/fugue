---
name: run-experiment
description: How to run, monitor, and troubleshoot experiments in the Tesina GPU benchmark project. Use this skill when the user wants to execute an experiment, run a sanity check, use a specific executor (seq, mp, ray), check what a script does, understand what files get generated after a run, or debug a failed experiment.
---

# Running Experiments

## Quick Reference

```bash
# Activate environment first
source venv/bin/activate

# Sanity check (fast, 1 epoch)
./scripts/run_sanity_check.sh

# Sequential baseline (all experiments)
./scripts/run_baseline.sh

# Specific experiments with MPS (e.g., E01 and E03)
./scripts/run_parallel.sh 1 3

# Ray executor
./scripts/run_ray.sh 1
```

## CLI Interface

The underlying entry point is `experiments/cli.py`:

```bash
python -m experiments.cli --exp E01 --exec seq
python -m experiments.cli --exp E01 --exec mp
python -m experiments.cli --exp E01 --exec ray
```

Flags:
- `--exp` — experiment ID (E01–E15)
- `--exec` — executor: `seq`, `mp`, `ray`
- `--seed` — random seed (default: 42)
- `--gpu` — GPU index (default: 0)
- `--split-seed` — seed for data splitting (default: 0)
- `--compile` — apply `torch.compile` to models
- `--scheduler` — Ray Tune trial scheduler for HPO+ray runs: `fifo` (default), `asha`, `median`, `hyperband`
- `--no-save-results` — run without writing to disk

## Shell Scripts

| Script | Executor | Usage |
|--------|----------|-------|
| `run_baseline.sh` | `seq` | `./scripts/run_baseline.sh [start] [end]` — runs E{start}–E{end} |
| `run_parallel.sh` | `mp` | `./scripts/run_parallel.sh [start] [end]` |
| `run_ray.sh` | `ray` | `./scripts/run_ray.sh [start] [end]` |
| `run_sanity_check.sh` | `seq` | Quick 1-epoch validation, no args |

If no args given to baseline/parallel/ray scripts, they run all E01–E15.

## What Gets Generated

Each run creates a timestamped folder under `runs/E{ID}/`:

```
runs/
  E01/
    20240315_143022_123456/       # group_id (timestamp)
      group_summary.json          # group-level metadata + job_ids
      E01_ens_s0/                 # job folder
        config.json               # JobSpec params
        metrics.json              # timing, throughput, accuracy, GPU stats
        gpu_samples.csv           # GPU util time series (seq only)
      E01_ens_s1/
      E01_ens_s2/
  master_individual.csv           # Appended: one row per job
  master_groups.csv               # Appended: one row per group run
```

## GPU Monitoring During Runs

```bash
# Real-time GPU view
nvtop

# Or nvidia-smi polling
watch -n 1 nvidia-smi

# Detailed stats
nvidia-smi dmon -s u
```

## CUDA MPS (for `mp` executor)

The `mp` executor automatically manages the MPS daemon via `helpers/mps.py`. If a run fails mid-way, the daemon may still be running:

```bash
# Check
pgrep -a nvidia-cuda-mps

# Kill manually if stuck
nvidia-cuda-mps-control -d quit
```

## Common Issues

**VRAM OOM**: Reduce `batch_size` in `registry/experiments.json` for the experiment, or check `registry/ram_profiles.json` — the empirical profile may be outdated.

**Ray actor timeout**: Ray executor is still in active development. Check logs in `runs/E{ID}/` for stack traces.

**Results not appearing in master CSV**: `ArtifactManager` in `helpers/artifacts.py` appends rows after each group completes. If the run was interrupted, the row won't be there — rerun the experiment.

**Stale master CSV**: Delete or back up `runs/master_individual.csv` and `runs/master_groups.csv` to start fresh, then rerun all experiments.

## Checking Results After a Run

```bash
# Quick look at latest group results
tail -5 runs/master_groups.csv

# Latest individual job results
tail -20 runs/master_individual.csv

# Generate comparison plots
python -m plots.plotter
```
