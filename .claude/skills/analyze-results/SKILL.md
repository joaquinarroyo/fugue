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
| `compile` | Whether `torch.compile` was used (`True`/`False`) |
| `mode` | Workload type: `ensemble`, `cv`, `hpo` |
| `size` | `small`, `medium`, `large` |
| `K` | Total number of jobs in the group |
| `max_parallel` | Concurrency actually used (from `estimate_max_parallel()`) |
| `num_workers` | DataLoader workers per job |
| `scheduler` | Ray Tune trial scheduler for HPO+ray runs (`asha`, `fifo`, …); empty otherwise |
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
| `compile` | Whether `torch.compile` was used (`True`/`False`) |
| `num_workers` | DataLoader workers used for this job |
| `total_time_s` | Wall-clock time for this single job |
| `total_samples` | Samples processed by this job |
| `throughput_sps` | `total_samples / total_time_s` |
| `gpu_util_mean`, `gpu_util_max` | Per-job GPU stats (populated for `seq`; NaN for `mp`/`ray`) |
| `vram_peak_mb` | Peak VRAM for this job |
| `energy_j` | Energy consumed by this job (Joules) |
| `early_stopped` | Whether the trial was pruned by a Tune scheduler (`True`/`False`) |
| `epochs_run` | Epochs actually completed (< configured epochs if early_stopped) |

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

## Generating Plots and Tables

### Master script (recommended)

Generates all 4 comparison sets (plots + PDF tables) into `figs/{timestamp}/`:

```bash
source venv/bin/activate
python -m figs.gen_all_plots          # all 4 comparisons
python -m figs.gen_all_plots --comparison base     # comparisons 1 + 2 only
python -m figs.gen_all_plots --comparison hpo      # comparisons 3 + 4 only
python -m figs.gen_all_plots --comparison 1 3      # specific comparisons
```

Output structure:
```
figs/{timestamp}/
    base_nocompile/   → *.png + table.pdf  (seq/mps/ray, ensemble+CV, no compile)
    base_compile/     → *.png + table.pdf  (seq/mps/ray, ensemble+CV, compiled)
    hpo_nocompile/    → *.png + table.pdf  (MPS + Ray schedulers, HPO, no compile)
    hpo_compile/      → *.png + table.pdf  (MPS + Ray schedulers, HPO, compiled)
```

The 4 comparisons:
1. seq vs mps vs ray — no compile — ensemble + CV (E01–E11)
2. seq vs mps vs ray — compiled — ensemble + CV (E01–E11)
3. seq vs MPS + Ray schedulers — no compile — HPO (E12–E15)
4. seq vs MPS + Ray schedulers — compiled — HPO (E12–E15)

> `seq` is always the no-compile baseline, even in compiled comparisons (seq was never re-run with `torch.compile`).

### Tables only

```bash
python -m figs.gen_tables                    # all 4 tables
python -m figs.gen_tables --table base       # base_nocompile + base_compile
python -m figs.gen_tables --table hpo        # hpo_nocompile + hpo_compile
python -m figs.gen_tables --table base_nocompile
```

Output: `figs/tables/{timestamp}/tabla_*.pdf`

### Manual plotter (flexible)

```bash
python -m figs.plotter
```

Supports extra CLI arguments for subset analysis:

**`--filter KEY=VALUE [...]`** — pre-filter rows before plotting:
```bash
python -m figs.plotter --filter scheduler=asha
python -m figs.plotter --filter compile=False
```

**`--group-by COL [COL ...]`** — split bars by any combination of columns (default: `executor`):
```bash
python -m figs.plotter -e ray --group-by executor scheduler
python -m figs.plotter --group-by executor compile
```

**Typical use cases:**

| Goal | Command |
|------|---------|
| Ray HPO: asha vs fifo | `python -m figs.plotter -e ray --group-by executor scheduler` |
| Effect of torch.compile | `python -m figs.plotter --group-by executor compile` |
| HPO-only subset, all executors | `python -m figs.plotter --filter mode=hpo` |
| Ray large experiments only | `python -m figs.plotter -e ray --filter size=large` |

### Available Plots

| File | What it shows |
|------|--------------|
| `scatter_util_vs_time.png` | GPU util (x) vs T_group (y); ideal = bottom-right; color=executor, marker=size |
| `wallclock.png` | T_group by experiment and executor |
| `throughput.png` | Group throughput (samples/s) by experiment and executor |
| `speedup.png` | Speedup over sequential baseline |
| `energy.png` | Total energy (J) by group |
| `energy_efficiency.png` | Samples/J by executor |
| `gpu_util.png` | Mean GPU utilization by executor |
| `vram_peak.png` | Peak VRAM by experiment |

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

---

## LaTeX Tables

Tables are generated programmatically from `figs/gen_tables.py`. There are 4 tables (one per comparison). The generator builds dynamic column specs and headers based on the executor list, so adding a new executor (e.g. UnifiedNN) only requires updating the extension constants at the top of `figs/gen_tables.py`:

```python
BASE_PARALLEL: list[tuple[str, str]] = [
    ("mp",  "MPS"),
    ("ray", "Ray"),
    # ("unifiednn", "UnifiedNN"),  ← uncomment to add
]
```

### Compiling to PDF

The LaTeX compiler on this machine is **`tectonic`** (at `/opt/homebrew/bin/tectonic`). `pdflatex` is not installed. The generator calls tectonic automatically and deletes the `.tex` file, leaving only `table.pdf`.

To compile manually:
```bash
cd figs/tables/<timestamp>
/opt/homebrew/bin/tectonic tabla_base_nocompile.tex
```
