---
name: fugue-results
description: Read and analyse fugue's result CSVs (master_groups.csv, master_individual.csv) — speedup over the sequential baseline, throughput, energy efficiency, GPU utilisation, VRAM, accuracy per job, ablations over `features`. Use when the user asks what a fugue run measured, which strategy won, how to compare executors, or what a column means.
---

# Reading fugue results

A run appends rows; there is no per-run directory.

| File | One row per | Use |
|---|---|---|
| `runs/master_groups.csv` | group (an experiment under one strategy) | wall-clock, throughput, energy, VRAM, environment |
| `runs/master_individual.csv` | training job | per-job time, metrics, hyperparameters |
| `runs/samples/` | optional | GPU time series per job |

`runs/` is `$FUGUE_RUNS_DIR`, else the repo's `runs/` in a clone, else `./runs`
where `fugue run` was launched. Join the two files on `group_id`.

Full column list and meanings: [references/columns.md](references/columns.md).
Read it before naming a column you have not seen in the file.

## Comparing strategies

```python
import pandas as pd

g = pd.read_csv("runs/master_groups.csv")
ind = pd.read_csv("runs/master_individual.csv")

# One GPU at a time: wall-clock is not comparable across cards.
g = g[g.gpu_name == g.gpu_name.iloc[-1]]

# Speedup over the sequential baseline, per experiment and compile setting.
keys = ["exp_id", "compile"]
base = g[g.executor == "seq"].groupby(keys).T_group.median().rename("T_seq")
g = g.join(base, on=keys)
g["speedup"] = g.T_seq / g.T_group

# Energy efficiency.
g["samples_per_joule"] = g.total_samples / g.energy_group

# seq has no group-level utilisation: average its jobs.
seq_util = ind[ind.executor == "seq"].groupby("group_id").gpu_util_mean.mean()

print(g.groupby(["exp_id", "executor", "compile"])[["T_group", "speedup", "samples_per_joule"]].median())
```

With `--passes N` there are N rows per cell: report the median and the spread,
not one row.

## Reading the numbers

- **speedup > 1**: the strategy beat running the jobs one after another.
- **`max_parallel` < `K`**: jobs ran in waves; the estimate (or
  `--max-parallel`) capped concurrency. Check VRAM and RAM.
- **`vram_peak_mb` close to the card's `gpu_vram_total_mb`**: saturation; more
  concurrency would OOM.
- **Accuracy**: `final_val_acc` per job in `master_individual.csv`. A strategy
  changes speed, not what is learned; a large gap between strategies for the
  same experiment and seed means something is wrong. For exact comparisons run
  with `--deterministic` (recorded in `determinism`).
- **`early_stopped`** (Ray Tune with `asha`, `median`, `hyperband`): fewer
  epochs trained, so compare throughput, not only `T_group`.

## Ablations over `features`

A strategy's switches are recorded in `features` (e.g. `vf:1,s:0,fl:1` for
`unified_model`: vmap forward, CUDA streams, fused loss). Filter on the exact
string plus `compile`: streams are always off when compiled, so a compiled row
reads `s:0` whatever was asked.

```python
um = g[(g.executor == "unified_model") & g.features.notna()]
um.groupby(["exp_id", "compile", "features"]).T_group.median().unstack("features")
```
