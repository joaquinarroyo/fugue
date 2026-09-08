---
name: data-visualization
description: Generate plots and tables from benchmark results. Use when the user wants to visualize experiment data, regenerate figures, choose which comparison to run, or understand what each plot shows.
user-invocable: false
---

# Data Visualization — CLI Guide

All visualization is driven by two entry points in `figs/`.

---

## Generate everything

```bash
fugue plots
fugue plots --lang en   # English labels (default: es)
```

Output lands in `figs/<timestamp>/`, one subdirectory per comparison rendered.

By default that is every registered comparison whose rows are in the results,
over whatever experiments the CSVs contain: a campaign with no sweep grows no
ablation figures and one with no scheduled workloads grows no HPO ones. There is
one comparison per feature sweep any executor declares, named after the sweep.

---

## Comparisons

| Name | Subfolder | Experiments | Compile |
|---|---|---|---|
| `base` | `base_nocompile` | E01–E11 | No |
| `base` | `base_compile`   | E01–E11 | Yes |
| `hpo`  | `hpo_nocompile`  | E12–E15 | No |
| `hpo`  | `hpo_compile`    | E12–E15 | Yes |

Each name renders both of its subfolders — the split by `compile` is not
selectable. Run a subset:

```bash
fugue plots --comparison base
fugue plots --comparison hpo
fugue plots --comparison base hpo
```

---

## Useful flags

| Flag | Effect |
|---|---|
| `--lang es\|en` | Output language for all labels, titles, axis names (default: `es`) |
| `--comparison NAME…` | Which comparisons to render: `base`, `hpo`, `quality`, `interaction`, `tradeoffs`, one per declared sweep (`ablation`), or `all` (the default). It narrows what is drawn; one without rows is skipped either way |
| `--experiments E01 E02` | Restrict every comparison to these experiments (default: all present in the data) |
| `--base-executors seq mp ray unified_model` | Override which executors appear in `base` (default: all registered) |
| `--hpo-executors seq mp ray unified_model` | Same for `hpo`. `quality` and `ablation` have no executor flag — their series are not executors |
| `--<name>-gpu GPU_NAME` | Per-comparison GPU filter: `auto` (default, the card most of that comparison's rows ran on), `''` for none, or an exact name |
| `--runs-dir PATH` | Path to master CSVs (default: `runs/`) |
| `--out-dir PATH` | Where the timestamped render directory is created (default: `figs/`, `$FUGUE_FIGS_DIR`) |
| `--no-summary` | Skip printing the terminal summary table |

---

## Plots generated per comparison

Each subfolder gets these PNGs:

| File | What it shows | Scale |
|---|---|---|
| `wallclock.png` | Total wall-clock time per group | Linear, one panel per experiment |
| `throughput.png` | Samples/s per group | Linear, one panel per experiment |
| `energy.png` | Energy consumption (J) | Linear, one panel per experiment |
| `energy_efficiency.png` | Samples per joule | Linear, one panel per experiment |
| `speedup.png` | Speedup vs sequential baseline | Linear |
| `gpu_util.png` | Mean GPU utilization (%) | Linear |
| `vram_peak.png` | Peak VRAM (MB) | Linear, one panel per experiment |
| `scatter_util_vs_time.png` | GPU util vs time relative to the baseline — the good corner is bottom-left | Log on time |
| `energy_vs_vram.png` | Peak VRAM vs energy, both relative to the baseline — the good corner is bottom-left | Log on both |

Plus, at the root of the render directory (not inside the subfolders), one
merged table per comparison — `table_base.{tex,pdf}` and `table_hpo.{tex,pdf}`,
sin/con compile side by side. The `.tex` is the booktabs fragment the thesis
`\input{}`s (T, U%, Spd columns with winner highlighting); the `.pdf` is a
standalone preview, rendered only if `tectonic` is installed.

---

## Sequential baseline in compiled comparisons

In the `_compile` subfolders, the seq baseline automatically uses
`seq + compile=True` rows when available, and falls back to `seq + compile=False`
for experiments where compiled seq hasn't been run yet.

---

## Internationalisation

`--lang` controls all user-visible strings: axis labels, titles, plot annotations,
table captions, column headers, size group labels, and legend entries.
The default is Spanish (`es`). Pass `--lang en` for English.

Adding a new string: edit `src/fugue/figs/i18n.py` — add the key to both `_PLOT` (for plots,
used via `pt("key")`) and `_TABLE` (for LaTeX, used via `tt("key")`).

---

## Quick manual plot (flexible)

```bash
fugue plotter
```

Reads the master CSVs directly. Useful for quick one-off checks without the full
4-comparison structure. The input root is overridable — `--runs-dir` /
`$FUGUE_RUNS_DIR` — so the data can live anywhere. The output does not: it always
lands in `figs/<timestamp>` **relative to the current directory**, so run it from
the repo root. `--output-tag TAG` appends a suffix to that directory name.
(`--out-dir` and `$FUGUE_FIGS_DIR` belong to `fugue plots`, not here.)
