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
fugue run --exp all --exec seq

# Specific experiments with MPS (e.g., E01 and E03)
fugue run --exp E01 E03 --exec mp

# Ray executor, one experiment
fugue run --exp E01 --exec ray
```

## CLI Interface

Every command is a sub-command of `fugue` (see `src/fugue/core/commands.py`):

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

There are no campaign scripts: `fugue run` takes several of everything and runs
the product as a matrix, one subprocess per cell (cold inductor cache, clean
CUDA context — the same reason the bash scripts looped over process launches).

| Want | Command |
|------|---------|
| Sequential baseline | `fugue run --exp all --exec seq` |
| MPS over a range | `fugue run --exp E08:E10 --exec mp` |
| Every executor at once | `fugue run --exp E01 --exec seq mp ray unified_model` |
| HPO scheduler sweep | `fugue run --exp E12:E15 --exec ray --scheduler fifo asha --compile both` |
| Unified-model ablation | `fugue run --exp all --exec unified_model --features vf:0,s:0,fl:0 vf:1,s:0,fl:0 vf:1,s:1,fl:0 vf:1,s:1,fl:1 --passes 3 --resume` and, compiled, `fugue run --exp all --exec unified_model --compile --features vf:1,s:0,fl:0 vf:1,s:0,fl:1 --passes 3 --resume` |

Selection accepts ids (`E01 E03`), inclusive ranges (`E08:E10`, `E08:`, `:E05`),
lists (`1,4,5`) and `all`.

| Flag | What it does |
|------|--------------|
| `--passes N` | Repeat the whole matrix N times |
| `--resume` | Skip cells already recorded in `master_groups.csv` (counted per pass) |
| `--since TS` | With `--resume`, only rows at or after `TS` count as done |
| `--retries N` | Attempts per cell before moving on |
| `--features K:0\|1,...` | A strategy's own switches (e.g. the unified model's `vf`, `s`, `fl`), in the format of the `features` column; several values run one cell each |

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

The `mp` executor automatically manages the MPS daemon via `src/fugue/strategies/mps.py`. If a run fails mid-way, the daemon may still be running:

```bash
# Check
pgrep -a nvidia-cuda-mps

# Kill manually if stuck
nvidia-cuda-mps-control -d quit
```

## Common Issues

**VRAM OOM**: Reduce `batch_size` for the experiment (in `src/fugue/helpers/experiments.py` if it ships, or your own `registry/experiments.json`), or check the measured profile in `registry/ram_profiles.json` — the empirical profile may be outdated.

**Ray actor timeout**: Ray executor is still in active development. There is no `runs/E{ID}/` tree to look in — a run only ever appends rows. The stack trace goes to the console output of the run itself (`log_to_driver=True`, and Tune runs with `log_to_file=False` under `/tmp/ray_tune/`), so capture it when launching: `fugue run ... 2>&1 | tee /tmp/E01_ray.log`. A group that dies never appends its row to `master_groups.csv`.

**Results not appearing in master CSV**: `ArtifactManager` in `src/fugue/helpers/artifacts.py` appends rows after each group completes. If the run was interrupted, the row won't be there — rerun the experiment.

**Stale master CSV**: Delete or back up `runs/master_individual.csv` and `runs/master_groups.csv` to start fresh, then rerun all experiments.

## Checking Results After a Run

```bash
# Quick look at latest group results
tail -5 runs/master_groups.csv

# Latest individual job results
tail -20 runs/master_individual.csv
```

The figures are drawn in the thesis repository (`gen preview`), from these CSVs and `registry/ram_profiles.json`.
