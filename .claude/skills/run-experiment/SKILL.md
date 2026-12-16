---
name: run-experiment
description: How to run, monitor, and troubleshoot experiments with fugue. Use this skill when the user wants to execute an experiment, run a sanity check, use a specific strategy (seq, mp, ray, unified_model), check what a script does, understand what files get generated after a run, or debug a failed experiment.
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

# Specific experiments with MPS
fugue run --exp demo-ensemble demo-cv --exec mp

# Ray, one experiment
fugue run --exp demo-ensemble --exec ray

# The thesis's E01–E17 need its plugin (thesis repo: pip install -e '../thesis[fugue]',
# or FUGUE_PLUGINS=fugue_thesis.plugin with the thesis repo on the path)
fugue run --exp E01:E15 --exec seq
```

## CLI Interface

Every command is a sub-command of `fugue` (see `src/fugue/core/commands.py`):

```bash
fugue run --exp demo-ensemble --exec seq
fugue run --exp demo-ensemble --exec mp
fugue run --exp demo-ensemble --exec ray
fugue run --exp demo-ensemble --exec unified_model
```

Flags:
- `--exp` — experiment ids as `fugue list` shows them
- `--exec` — strategy: `seq`, `mp`, `ray`, `unified_model` (or a plugin's)
- `--features` — a strategy's switches, e.g. `--features vf:1,s:0,fl:1` (unified model)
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
| MPS over a range | `fugue run --exp demo-ensemble:demo-cv --exec mp` |
| Every strategy at once | `fugue run --exp demo-ensemble --exec seq mp ray unified_model` |
| HPO scheduler sweep | `fugue run --exp demo-hpo --exec ray --scheduler fifo asha --compile both` |
| Unified-model ablation | `fugue run --exp all --exec unified_model --features vf:0,s:0,fl:0 vf:1,s:0,fl:0 vf:1,s:1,fl:0 vf:1,s:1,fl:1 --passes 3 --resume` and, compiled, `fugue run --exp all --exec unified_model --compile --features vf:1,s:0,fl:0 vf:1,s:0,fl:1 --passes 3 --resume` |

Selection accepts ids exactly as `fugue list` shows them (`demo-ensemble demo-cv`),
inclusive ranges in that order (`a:b`, `a:`, `:b`), comma lists and `all`.
`validate_inputs()` rejects an unknown id, a `--features` key no selected
strategy declares, or `--scheduler` without a strategy that takes one — all
errors at once, before anything runs.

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

**VRAM OOM**: Reduce `batch_size` for the experiment (in the plugin that registers it, or your own `registry/experiments.json`), or check the measured profile in `registry/ram_profiles.json` — the empirical profile may be outdated.

**Ray actor timeout**: There is no `runs/E{ID}/` tree to look in — a run only ever appends rows. The stack trace goes to the console output of the run itself (`log_to_driver=True`, and Tune runs with `log_to_file=False` under `/tmp/ray_tune/`), so capture it when launching: `fugue run ... 2>&1 | tee /tmp/ray_run.log`. A group that dies never appends its row to `master_groups.csv`.

**Results not appearing in master CSV**: `RunRecord` in `src/fugue/helpers/artifacts.py` appends rows after each group completes. If the run was interrupted, the row won't be there — rerun the experiment.

**Stale master CSV**: Delete or back up `runs/master_individual.csv` and `runs/master_groups.csv` to start fresh, then rerun all experiments.

## Checking Results After a Run

```bash
# Quick look at latest group results
tail -5 runs/master_groups.csv

# Latest individual job results
tail -20 runs/master_individual.csv
```

The figures are drawn in the thesis repository (`gen preview`), from its own copy of the campaign's CSVs (`data/`).
