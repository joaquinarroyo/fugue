---
name: analyze-results
description: How to analyze, interpret, and visualize experiment results in the Tesina GPU benchmark project. Use this skill when reading master CSVs, generating plots, computing speedup or energy efficiency, comparing executors, filtering by experiment size or type, or understanding what the metrics mean.
---

# Analyzing Results

## Data Sources

All results accumulate in two master CSV files under `runs/`:

| File | Granularity | Key use |
|------|------------|---------|
| `runs/master_groups.csv` | One row per executor run of an experiment | Wall-clock time, group throughput, energy, GPU utilization |
| `runs/master_individual.csv` | One row per training job | Per-job throughput, per-job GPU stats, energy |

## Column Reference

### master_groups.csv

| Column | Description |
|--------|-------------|
| `group_id` | Timestamp-based unique run ID |
| `exp_id` | Experiment (E01–E15) |
| `executor` | `seq`, `mp`, `ray` |
| `mode` | Workload type: `ensemble`, `cv`, `hpo` |
| `size` | `small`, `medium`, `large` |
| `K` | Total number of jobs in the group |
| `max_parallel` | Concurrency actually used (from `estimate_max_parallel()`) |
| `T_group` | Wall-clock time for the whole group (seconds) |
| `total_samples` | Total training samples processed |
| `throughput_group` | `total_samples / T_group` (samples/sec) |
| `energy_group` | Total energy consumed (Joules) |
| `gpu_util_mean` | Mean GPU utilization % — **NaN for `seq`** (see note below) |
| `gpu_util_max` | Peak GPU utilization % |
| `vram_peak_mb` | Peak VRAM usage (MB) |
| `timestamp` | ISO datetime of the run |

> **`seq` GPU util quirk**: Sequential executor monitors per-job (stored in `master_individual.csv`), not at group level. `plotter.py` handles this by averaging individual rows when `executor == "seq"`.

### master_individual.csv

| Column | Description |
|--------|-------------|
| `group_id` | Links back to master_groups row |
| `job_id` | Unique job identifier |
| `exp_id` | Experiment ID |
| `dataset`, `model` | Job configuration |
| `executor` | Which executor ran this job |
| `total_time_s` | Wall-clock time for this single job |
| `total_samples` | Samples processed by this job |
| `throughput_sps` | `total_samples / total_time_s` |
| `gpu_util_mean`, `gpu_util_max` | Per-job GPU stats (populated for `seq`; NaN for `mp`/`ray`) |
| `vram_peak_mb` | Peak VRAM for this job |
| `energy_j` | Energy consumed by this job (Joules) |

## Key Derived Metrics

**Speedup** (not stored, must be computed):
```python
speedup = T_group_seq / T_group_executor
```
Filter to same `exp_id`, compare `seq` vs `mp` or `ray`.

**Energy efficiency**:
```python
efficiency = total_samples / energy_group   # samples per Joule
```

**GPU utilization for seq** (workaround):
```python
seq_util = individual_df[individual_df.executor == "seq"].groupby("group_id")["gpu_util_mean"].mean()
```

## Generating Plots

```bash
source venv/bin/activate
python -m plots.plotter
```

Plots are saved to `runs/plots/` (or current directory — check `plotter.py` for output path).

### Available Plots

| File | What it shows |
|------|--------------|
| `scatter_util_vs_time.png` | GPU util (x) vs T_group (y); ideal = bottom-right; color=executor, marker=size |
| `wallclock.png` | T_group by experiment and executor |
| `speedup.png` | Speedup over sequential baseline |
| `energy.png` | Total energy (J) by group |
| `energy_efficiency.png` | Samples/J by executor |
| `gpu_util.png` | Mean GPU utilization by executor |
| `vram_peak.png` | Peak VRAM by experiment |
| `accuracy_strip.png` | Validation accuracy distribution across jobs |

## Quick Pandas Analysis

```python
import pandas as pd

groups = pd.read_csv("runs/master_groups.csv")
indiv  = pd.read_csv("runs/master_individual.csv")

# Speedup: seq vs mp for each experiment
seq = groups[groups.executor == "seq"][["exp_id", "T_group"]].rename(columns={"T_group": "T_seq"})
mp  = groups[groups.executor == "mp"][["exp_id", "T_group"]].rename(columns={"T_group": "T_mp"})
speedup = seq.merge(mp, on="exp_id")
speedup["speedup"] = speedup.T_seq / speedup.T_mp
print(speedup)

# Filter by size
large_exps = groups[groups["size"] == "large"]

# Energy efficiency
groups["efficiency"] = groups.total_samples / groups.energy_group
```

## Interpreting Results

- **Speedup > 1**: concurrent executor is faster than sequential for the same experiment
- **GPU util increase**: concurrency is keeping the GPU busier
- **High VRAM peak**: approaching saturation; max_parallel may have been constrained by VRAM
- **max_parallel < K**: jobs were batched — not all ran simultaneously
- **Energy increase with speedup**: expected; higher power draw may still be worth it if throughput increases proportionally
