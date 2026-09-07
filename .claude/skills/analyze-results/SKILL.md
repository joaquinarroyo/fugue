---
name: analyze-results
description: How to analyze, interpret, and visualize experiment results in the Tesina GPU benchmark project. Use this skill when reading master CSVs, generating plots and tables, computing speedup or energy efficiency, comparing executors, filtering by GPU or experiment type, or understanding what the metrics mean.
---

# Analyzing Results

## Data Sources

All results accumulate in two master CSV files under `runs/`:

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
| `exp_id` | Experiment (E01–E17) |
| `executor` | `seq`, `mp`, `ray`, `unified_model` |
| `compile` | Whether `torch.compile` was used (`True`/`False`) |
| `mode` | Workload type: `ensemble`, `cv`, `hpo`, `multi_model` |
| `size` | `small`, `medium`, `large`, `mixed` |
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
| `features` | Unified-model ablation config flags (e.g. `vf:1,s:1,fl:0`); legacy rows may include a trailing `,br:0`/`,br:1` token, stripped automatically by `figs.gen_features.load_sweep`; empty for non-ablation rows |
| `gpu_name` | GPU the group ran on (e.g. `"Tesla T4"`, `"NVIDIA L4"`) |
| `torch_version`, `cuda_version`, `nv_driver_version` | Stack the run used — the provenance the thesis cites |
| `gpu_vram_total_mb`, `cpu_model`, `cpu_cores` | Rest of the execution environment |

> **`seq` GPU util quirk**: Sequential executor monitors per-job (stored in `master_individual.csv`), not at group level. `plotter.py` handles this automatically by averaging individual rows.

> **Ablation rows**: Identified by non-empty `features`. E01 and E06 have both original T4 rows (empty `features`) and L4 ablation rows (with `features`). Filter by `gpu_name` to separate them.

## Generating Plots and Tables

### Master orchestrator (recommended)

Renders the requested comparisons + their tables into `figs/{timestamp}/`:

```bash
source venv/bin/activate

# The default, `--comparison all`: every registered comparison whose rows are
# in the results. A campaign with no sweep grows no ablation figures; nobody
# has to name one.
fugue plots \
  --base-gpu "Tesla T4" \
  --hpo-gpu "Tesla T4" \
  --ablation-gpu "NVIDIA L4"

# Narrowed to a few of them:
fugue plots \
  --comparison base hpo ablation quality \
  --base-gpu "Tesla T4" \
  --hpo-gpu "Tesla T4" \
  --ablation-gpu "NVIDIA L4"

# Subset
fugue plots --comparison base
fugue plots --comparison hpo
fugue plots --comparison ablation --ablation-gpu "NVIDIA L4"
fugue plots --comparison quality

# Per-group executor filter
fugue plots --base-executors seq mp ray

# English labels
fugue plots --lang en --no-summary
```

**Per-group CLI flags:**

| Flag | Description |
|------|-------------|
| `--comparison base hpo quality ablation tradeoffs interaction all` | Which groups to generate (default: `all`). It narrows; it is not how a comparison is opted into — one with no rows in the results is skipped either way. One comparison exists per declared sweep, so `ablation` is the name of the unified model's sweep, not a hardcoded slug |
| `--base-gpu GPU_NAME` | Filter base runs by GPU name |
| `--hpo-gpu GPU_NAME` | Filter HPO runs by GPU name |
| `--quality-gpu GPU_NAME` | Filter quality runs by GPU name |
| `--ablation-gpu GPU_NAME` | Filter ablation runs by GPU name |
| `--base-executors EXEC [...]` | Executors for base comparisons |
| `--hpo-executors EXEC [...]` | Executors for HPO comparisons (`quality` and `ablation` have no executor flag) |
| `--out-dir PATH` | Where the timestamped render directory is created (default: `figs/`) |
| `--runs-dir PATH` | Directory with the master CSVs (default: `runs/`) |
| `--lang es\|en` | Output language (default: es) |
| `--no-summary` | Skip printing summary table to console |

Output structure:
```
figs/{timestamp}/
    base_nocompile/      → 8 plots (E01–E11, sin compile)
    base_compile/        → 8 plots (E01–E11, con compile)
    hpo_nocompile/       → 8 plots (E12–E15, sin compile)
    hpo_compile/         → 8 plots (E12–E15, con compile)
    ablation/            → ablation_throughput.png, ablation_speedup.png
    quality_accuracy.png → Δ accuracy vs. seq (written at the root, no subfolder)
    quality_loss.png     → the same for loss, as a relative change
    table_base.{tex,pdf} → merged sin/con compile, ensemble+CV
    table_hpo.{tex,pdf}  → merged sin/con compile, HPO
    table_ablation.{tex,pdf} → ablation T/U/Spd by config and experiment
```

### One comparison at a time

There is no per-comparison command. `figs/` holds libraries that `fugue plots`
drives — `gen_comparison.py` (base and hpo), `gen_quality.py`,
`gen_features.py` (a figure per declared feature sweep), plus `comparisons.py`
(the registry of what can be drawn),
`gen_tables.py`, `plotter.py` and `i18n.py`. Pick the comparison through
`fugue plots` instead.

```bash
# Base comparisons only (E01–E11)
fugue plots --comparison base --base-gpu "Tesla T4"

# HPO only (E12–E15)
fugue plots --comparison hpo --hpo-gpu "Tesla T4"

# Ablation only (E16, E17, E15, E12, E06, E01 with features set)
fugue plots --comparison ablation --ablation-gpu "NVIDIA L4"
fugue plots --comparison ablation --lang en
```

### Manual plotter (flexible, any subset)

```bash
fugue plotter
fugue plotter --executors seq mp --experiments E01 E02 E03
fugue plotter -e ray --group-by executor scheduler
fugue plotter --filter compile=False
fugue plotter --filter scheduler=asha --group-by executor scheduler
```

## Output: Plots

Each comparison generates 9 plots. The GPU is not printed on them — every figure in a
render comes from one card, named in the caption and in the tables, so a footer on each
panel would repeat it nine times per folder:

| File | What it shows |
|------|--------------|
| `wallclock.png` | T_group by experiment and executor |
| `throughput.png` | Group throughput (samples/s) |
| `speedup.png` | Speedup over sequential baseline |
| `energy.png` | Total energy (J) |
| `energy_efficiency.png` | Samples/J |
| `gpu_util.png` | Mean GPU utilization % |
| `vram_peak.png` | Peak VRAM (MB) |
| `scatter_util_vs_time.png` | GPU util (x) vs time relative to each experiment's own baseline (y); the good corner is bottom-left — occupancy is not a goal, it is what the time cost in device time |

Ablation-specific plots:

| File | What it shows |
|------|--------------|
| `ablation_throughput.png` | Standing bars: throughput per config × experiment (3×2 grid: row1=Heterogéneos, row2=Homogéneos estructurales, row3=Homogéneos puros) |
| `ablation_speedup.png` | Line chart: speedup vs Baseline config per experiment |

## Output: Tables

### table_base.pdf / table_hpo.pdf

One row per executor per experiment, sin/con compile side-by-side. Columns: Exp. | Modelo | Dataset | Tipo | N | Ejecutor | Tiempo (s) | U (%) | Spd.

### table_ablation.pdf

Rows = experiments (E16, E17, E15, E12, E06, E01) with config sub-rows (Baseline → +Compile).
Columns: Exp. | Modelo | Dataset | N | Tipo | Configuración | Tiempo (s) | U (%) | Spd.
Groups: Heterogéneos (E16, E17) / Homogéneos estructurales (E15, E12) / Homogéneos puros (E06, E01).
Best config per experiment highlighted in green.
Spd = T_Baseline / T_config (within the unified model only).

## Ablation Config Reference

The 6 unified-model ablation configurations (identified by `features` + `compile`),
declared as the `ABLATION` ladder in `src/fugue/core/executors/unified_features.py`.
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

`gpu_name` is a column of `master_groups.csv`. Each comparison has its own
`--<name>-gpu` flag (`--base-gpu`, `--hpo-gpu`, `--quality-gpu`, `--ablation-gpu`),
defaulting to `auto`, which picks the GPU most of that comparison's rows ran on — mixing
GPUs in one figure makes wall-clock incomparable. Pass `""` to disable filtering
or an exact name to pin one. To filter in code:

```python
from figs.plotter import load_data, filter_by_gpu
groups, individual = load_data(Path("runs"))

t4_only = filter_by_gpu(groups, "Tesla T4")
l4_only = filter_by_gpu(groups, "NVIDIA L4")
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

## i18n

All user-visible strings (plot labels, table headers, captions, legend lines) are in `src/fugue/figs/i18n.py`. Use `set_lang("en")` before generating for English output. Keys accessed via `pt(key)` (plots) and `tt(key)` (LaTeX tables).
