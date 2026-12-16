---
name: analyze-results
description: How to analyze and interpret fugue's result CSVs (the thesis campaign's included). Use this skill when reading master CSVs, computing speedup or energy efficiency, comparing executors, filtering by GPU or experiment type, or understanding what the metrics mean. The thesis's figures and tables are generated in the thesis repository, not here.
---

# Analyzing Results

## Data Sources

A run appends to two master CSV files under `runs/` (`$FUGUE_RUNS_DIR`). The
thesis campaign's copies are versioned in the thesis repo, under `data/`, which
is where to read them; this repo versions no results.

| File | Granularity | Key use |
|------|------------|---------|
| `runs/master_groups.csv` | One row per executor run of an experiment | Wall-clock time, group throughput, energy, GPU utilization |
| `runs/master_individual.csv` | One row per training job | Per-job throughput, per-job GPU stats, energy |

Those two files are the whole of `runs/` — there is no per-run directory tree any
more. Every field a run produces is a column, including the execution environment
(`gpu_name`, `torch_version`, `cuda_version`, …) and each job's validation metrics
and hyperparameters. The only thing written outside them is `runs/samples/`, the
optional GPU time series, which is the one artifact with more than one row per job.

## Column Reference

### master_groups.csv

| Column | Description |
|--------|-------------|
| `group_id` | Unique run ID (executor prefix + hash) |
| `exp_id` | Experiment id (the thesis's E01–E17, a demo, or `adhoc`) |
| `executor` | Strategy slug: `seq`, `mp`, `ray`, `unified_model` |
| `compile` | Whether `torch.compile` was used (`True`/`False`) |
| `mode` | Workload type: `ensemble`, `cv`, `hpo`, `multi_model` |
| `size` | Not a tool column: the thesis's experiments record it (`small`, `medium`, `large`, `mixed`) through their `record` field |
| `K` | Total number of jobs in the group |
| `max_parallel` | Concurrency actually used |
| `num_workers` | DataLoader workers per job |
| `scheduler` | Ray Tune trial scheduler (`asha`, `fifo`, …); empty otherwise |
| `T_group` | Wall-clock time for the whole group (seconds) |
| `total_samples` | Total training samples processed |
| `throughput_group` | `total_samples / T_group` (samples/sec) |
| `energy_group` | Total energy consumed (Joules) |
| `gpu_util_mean` | Mean GPU utilization % — **NaN for `seq`** (see note below) |
| `gpu_util_max` | Peak GPU utilization % |
| `vram_peak_mb` | Peak VRAM usage (MB) |
| `timestamp` | ISO datetime of the run |
| `features` | Unified-model ablation config flags (e.g. `vf:1,s:1,fl:0`); legacy rows may include a trailing `,br:0`/`,br:1` token, to strip before matching a rung; empty for non-ablation rows |
| `gpu_name` | GPU the group ran on (e.g. `"Tesla T4"`, `"NVIDIA L4"`) |
| `torch_version`, `cuda_version`, `nv_driver_version` | Stack the run used — the provenance the thesis cites |
| `gpu_vram_total_mb`, `cpu_model`, `cpu_cores` | Rest of the execution environment |
| `determinism` | `cudnn_benchmark` or `deterministic` (`--deterministic`); blank in rows from before the column |

> **`seq` GPU util quirk**: Sequential executor monitors per-job (stored in `master_individual.csv`), not at group level. Average its individual rows per group to compare it with the others.

> **Ablation rows**: Identified by non-empty `features`. E01 and E06 have both original T4 rows (empty `features`) and L4 ablation rows (with `features`). Filter by `gpu_name` to separate them.

## Figures and tables

They are generated in the thesis repository (`../thesis`, package `gen/`) from
these same CSVs, and that repository does not import fugue: what it needs
beyond the CSVs is written down there. This repository only measures and
writes the results.

## Ablation Config Reference

The 6 unified-model ablation configurations (identified by `features` + `compile`),
run as explicit `--features` values (the switches are declared in `src/fugue/strategies/catalog.py`).
Layout is a tree: A → B, then two mutually exclusive branches.
Streams and compile are mutually exclusive (compile auto-disables streams).
C vs C+FL and D vs D+FL each isolate the contribution of fused_loss within their branch.

| Config label | compile | features | Branch |
|---|---|---|---|
| A (Baseline)    | False | `vf:0,s:0,fl:0` | root |
| B (+Vmap)       | False | `vf:1,s:0,fl:0` | root |
| C (+Streams)    | False | `vf:1,s:1,fl:0` | streams |
| C+FL (+Streams+FL) | False | `vf:1,s:1,fl:1` | streams (terminal) |
| D (+Compile)    | True  | `vf:1,s:0,fl:0` | compile |
| D+FL (+Compile+FL) | True | `vf:1,s:0,fl:1` | compile (terminal) |

## GPU Filtering

`gpu_name` is a column of `master_groups.csv`. Mixing GPUs in one comparison
makes wall-clock incomparable: E01–E15 ran on the T4, the ablation and E16–E17 on
the L4.

```python
groups = pd.read_csv("runs/master_groups.csv")
t4_only = groups[groups["gpu_name"] == "Tesla T4"]
l4_only = groups[groups["gpu_name"] == "NVIDIA L4"]
```

Ablation rows are always identified by non-empty `features`:
```python
ablation = groups[groups["features"].notna() & (groups["features"] != "")]
```

## Key Derived Metrics

```python
import pandas as pd
groups = pd.read_csv("runs/master_groups.csv")

# Speedup: seq vs mp for each experiment
seq = groups[groups.executor == "seq"][["exp_id", "T_group"]].rename(columns={"T_group": "T_seq"})
mp  = groups[groups.executor == "mp"][["exp_id", "T_group"]].rename(columns={"T_group": "T_mp"})
speedup = seq.merge(mp, on="exp_id")
speedup["speedup"] = speedup.T_seq / speedup.T_mp

# Energy efficiency
groups["efficiency"] = groups.total_samples / groups.energy_group

# GPU util for seq (from individual CSV)
indiv = pd.read_csv("runs/master_individual.csv")
seq_util = (indiv[indiv.executor == "seq"]
            .groupby("exp_id")["gpu_util_mean"].mean())
```

## Interpreting Results

- **Speedup > 1**: concurrent executor is faster than sequential
- **GPU util increase**: concurrency keeps the GPU busier
- **High VRAM peak**: approaching saturation; `max_parallel` may have been constrained
- **max_parallel < K**: jobs were batched — not all ran simultaneously
- **features empty**: not an ablation run (original T4 baseline)
- **Ablation +Streams large gain on E17**: inter-bucket CUDA stream parallelism effective for heterogeneous NLP+CV workloads
- **Ablation +Vmap large gain on E06**: the batched forward collapses K=15 tiny models into one set of kernels, so launch overhead stops dominating
- **Ablation +FL rungs**: `fused_loss` (C+FL, D+FL) lands inside run-to-run noise of C and D — there is no separate "fused optimizer" feature; the bucket-wide fused/foreach optimizer is always on in the unified model
