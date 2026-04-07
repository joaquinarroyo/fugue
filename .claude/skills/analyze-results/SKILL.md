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

## Generating Plots

```bash
source venv/bin/activate
python -m plots.plotter
```

Plots are saved under `plots/` in a timestamped subfolder.

### Filtering and Grouping

The plotter supports two extra CLI arguments for subset analysis:

**`--filter KEY=VALUE [...]`** — pre-filter rows before plotting:
```bash
# Only show HPO experiments (those with an asha scheduler)
python -m plots.plotter --filter scheduler=asha

# Only runs without torch.compile
python -m plots.plotter --filter compile=False
```
Filters that reference columns absent from `master_individual.csv` (e.g. `scheduler`) are silently skipped for the individual CSV.

**`--group-by COL [COL ...]`** — split bars by any combination of columns (default: `executor`):
```bash
# Compare Ray+asha vs Ray+fifo side-by-side (once fifo runs exist)
python -m plots.plotter -e ray --group-by executor scheduler

# Compare compiled vs non-compiled runs within each executor
python -m plots.plotter --group-by executor compile
```

When `--group-by` includes columns beyond `executor`:
- Series labels show only the distinguishing value: `"Ray (asha)"` not `"Ray (scheduler=asha)"`.
- X-axis is trimmed to only the experiments where the extra columns have non-null data (e.g. E12–E15 for `scheduler`).
- Legend series are recomputed from the visible data, so no ghost entries appear.
- Colors: single `executor` group-by uses the fixed `EXECUTOR_COLORS` palette; compound group-by cycles through `tab10`.

**Typical use cases:**

| Goal | Command |
|------|---------|
| Ray HPO: asha vs fifo | `python -m plots.plotter -e ray --group-by executor scheduler` |
| Effect of torch.compile | `python -m plots.plotter --group-by executor compile` |
| HPO-only subset, all executors | `python -m plots.plotter --filter mode=hpo` |
| Ray large experiments only | `python -m plots.plotter -e ray --filter size=large` |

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

---

## LaTeX Tables

Comparison tables for the thesis live in `docs/tex/`. Two templates exist:

| File | Content |
|------|---------|
| `docs/tex/tabla_seq_vs_mps.tex` | Two-executor comparison: seq vs MPS |
| `docs/tex/tabla_seq_vs_mps_vs_ray.tex` | Full three-executor comparison: seq, MPS, Ray |

### Structure and conventions

- Standalone `article` document, landscape A4, compiled independently.
- Packages used: `booktabs`, `multirow`, `xcolor`, `colortbl`, `array`, `caption`, `amsmath`, `makecell`.
- Custom column types: `C{<width>}` (centered fixed-width) and `L{<width>}` (left-aligned fixed-width).
- Row highlighting: `\rowcolor{toprow}` (green, `RGB{198,224,180}`) for experiments where parallel executors recover underutilized GPU; `\rowcolor{negrow}` (red, `RGB{255,235,235}`) for negative energy savings.
- Experiments are grouped by sequential GPU utilization range, with `\multicolumn` section headers.
- Footnotes go in a `\noindent{\scriptsize ...}` block below the table.

### When to create a new table

Create a new `.tex` file in `docs/tex/` when:
- Adding a new executor (new column group needed)
- Isolating a specific workload type (e.g., HPO-only table)
- A thesis section needs a focused subset of experiments

Prefer editing an existing table if only data values changed.

### Compiling to PDF

The available LaTeX compiler on this machine is **`tectonic`** (at `/opt/homebrew/bin/tectonic`). `pdflatex` is not installed. Tectonic auto-downloads missing packages and handles reruns automatically — no need to clean aux files.

```bash
cd docs/tex
tectonic tabla_seq_vs_mps_vs_ray.tex
```

Output: `tabla_seq_vs_mps_vs_ray.pdf` in the same directory.

Prerequisites: a TeX distribution with `pdflatex` (e.g., TeX Live, MacTeX).
On the server: `sudo apt install texlive-latex-recommended texlive-latex-extra`.

### Quick data → table workflow

1. Query `master_groups.csv` with pandas to get the numbers.
2. Average across the three runs per `(exp_id, executor)`:
   ```python
   agg = groups.groupby(["exp_id", "executor"]).agg(
       T_group=("T_group", "mean"),
       gpu_util_mean=("gpu_util_mean", "mean"),
       energy_group=("energy_group", "mean"),
   ).reset_index()
   ```
3. Compute speedup and energy savings:
   ```python
   seq = agg[agg.executor == "seq"].set_index("exp_id")
   for ex in ["mp", "ray"]:
       par = agg[agg.executor == ex].set_index("exp_id")
       par["speedup"] = seq["T_group"] / par["T_group"]
       par["energy_saving"] = 1 - par["energy_group"] / seq["energy_group"]
   ```
4. Paste the resulting numbers directly into the `.tex` table rows.
5. Compile with `pdflatex` and verify the PDF.
