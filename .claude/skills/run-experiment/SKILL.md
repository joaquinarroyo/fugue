---
name: run-experiment
description: How to run, monitor, and troubleshoot experiments in the Tesina GPU benchmark project. Use this skill when the user wants to execute an experiment, run a sanity check, use a specific executor (seq, mp, ray), check what a script does, understand what files get generated after a run, or debug a failed experiment.
---

# Running Experiments

## Quick Reference

```bash
# Activate environment first
source venv/bin/activate

# Everything resolves before burning GPU
fugue validate

# Sequential baseline (all experiments)
fugue campaign baseline

# Specific experiments with MPS (e.g., E01 and E03)
fugue campaign parallel 1 3

# Ray executor
fugue campaign ray 1
```

## CLI Interface

Every command is a sub-command of `fugue` (see `core/commands.py`):

```bash
fugue run --exp E01 --exec seq
fugue run --exp E01 --exec mp
fugue run --exp E01 --exec ray
fugue run --exp E01 --exec unified_model
```

Flags:
- `--exp` — experiment ID (E01–E17)
- `--exec` — executor: `seq`, `mp`, `ray`, `unified_model`
- `--seed` — random seed (default: 42)
- `--gpu` — GPU index (default: 0)
- `--split-seed` — seed for data splitting (default: 0)
- `--compile` — apply `torch.compile` to models
- `--scheduler` — Ray Tune trial scheduler for HPO+ray runs: `fifo` (default), `asha`, `median`, `hyperband`
- `--no-save-results` — run without writing to disk

## Campaigns

`fugue campaign <name>` runs a whole family of experiments through the bash
script of the same name in `scripts/`.

| Campaign | Executor | Usage |
|----------|----------|-------|
| `baseline` | `seq` | `fugue campaign baseline [selection] [--compile]` |
| `parallel` | `mp` | `fugue campaign parallel [selection] [--compile]` |
| `ray` | `ray` | `fugue campaign ray [selection] [--compile]` |
| `hpo-ray` | `ray` | `fugue campaign hpo-ray [--schedulers …] [--compile-modes …]` |
| `unified-model` | `unified_model` | `fugue campaign unified-model [selection]` |
| `ablation` | `unified_model` | `fugue campaign ablation [A,B,C,D,E,F]` |

Selection is `8:` (E08 onwards), `8:10` (inclusive range) or `1,4,5` (a list);
with no selection they run all of E01–E15.

## What Gets Generated

A run appends rows. It does not create directories.

```
runs/
  master_groups.csv               # + one row per group run
  master_individual.csv           # + one row per job
  samples/                        # only when GPU sampling produced a series
    <group_id>__<job_id>.csv
```

Every field lives in those two files: timings, throughput, energy, the execution
environment (`gpu_name`, `torch_version`, `cuda_version`, …), each job's
validation metrics and its hyperparameters. Syncing the two CSVs preserves the
run completely.

There used to be a `runs/<exp>/<timestamp>/<job>/` tree with a `config.json` and
`metrics.json` per job — 4573 files for the 504-run campaign, all of it
redundant except the environment. It is also how the accuracies were nearly
lost: when the campaign VM was deleted, only the CSVs had been pushed.

The root is overridable with `$FUGUE_RUNS_DIR`.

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
fugue plotter
```
