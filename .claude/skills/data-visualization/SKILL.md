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

By default that is the two generic ones — non-HPO and HPO — over whatever
experiments the CSVs contain. `ablation` and `quality` answer questions specific
to this thesis and only run when named: `fugue plots --comparison ablation`.

---

## Comparisons

| ID | Alias | Subfolder | Experiments | Compile |
|---|---|---|---|---|
| 1 | `base` | `base_nocompile` | E01–E11 | No |
| 2 | `base` | `base_compile`   | E01–E11 | Yes |
| 3 | `hpo`  | `hpo_nocompile`  | E12–E15 | No |
| 4 | `hpo`  | `hpo_compile`    | E12–E15 | Yes |

Run a subset:

```bash
fugue plots --comparison 1 2
fugue plots --comparison base
fugue plots --comparison hpo
```

---

## Useful flags

| Flag | Effect |
|---|---|
| `--lang es\|en` | Output language for all labels, titles, axis names (default: `es`) |
| `--comparison N…` | Which comparisons to render: `base`, `hpo`, `all` (= base + hpo), plus the opt-in `ablation` and `quality` |
| `--experiments E01 E02` | Restrict every comparison to these experiments (default: all present in the data) |
| `--executors seq mp ray unified_model` | Override which executors appear (default: all four) |
| `--runs-dir PATH` | Path to master CSVs (default: `runs/`) |
| `--no-summary` | Skip printing the terminal summary table |

---

## Plots generated per comparison

Each subfolder gets these PNGs:

| File | What it shows | Scale |
|---|---|---|
| `wallclock.png` | Total wall-clock time per group | Log |
| `throughput.png` | Samples/s per group | Log |
| `energy.png` | Energy consumption (J) | Log |
| `energy_efficiency.png` | Samples per joule | Log |
| `speedup.png` | Speedup vs sequential baseline | Linear |
| `gpu_util.png` | Mean GPU utilization (%) | Linear |
| `vram_peak.png` | Peak VRAM (MB) | Log |
| `scatter_util_vs_time.png` | GPU util vs wall-clock — best/worst executor per experiment | Linear |

Plus a compiled `table.pdf` (LaTeX booktabs table with T, U%, Spd columns and winner highlighting).

---

## Sequential baseline in compiled comparisons

For comparisons 2 and 4 (`compile=True`), the seq baseline automatically uses
`seq + compile=True` rows when available, and falls back to `seq + compile=False`
for experiments where compiled seq hasn't been run yet.

---

## Internationalisation

`--lang` controls all user-visible strings: axis labels, titles, plot annotations,
table captions, column headers, size group labels, and legend entries.
The default is Spanish (`es`). Pass `--lang en` for English.

Adding a new string: edit `figs/i18n.py` — add the key to both `_PLOT` (for plots,
used via `pt("key")`) and `_TABLE` (for LaTeX, used via `tt("key")`).

---

## Quick manual plot (flexible)

```bash
fugue plotter
```

Reads the master CSVs directly. Useful for quick one-off checks without the full
4-comparison structure. Both the input and the output roots are overridable —
`--runs-dir` / `$FUGUE_RUNS_DIR` and `--out-dir` / `$FUGUE_FIGS_DIR` — so this
works from any directory, not just the repo root.
