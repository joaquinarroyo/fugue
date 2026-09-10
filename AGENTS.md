# fugue — project guide for agents

Agent-neutral file. `CLAUDE.md` points here; there is no second copy to keep in
sync.

## What this project does

Benchmarks GPU concurrency strategies for neural network training on a single NVIDIA GPU.
Executors (sequential, MPS multiprocessing, Ray, unified model) run the same workloads (ensemble, CV, HPO, multi_model) across 17 experiments (E01–E17).
Results accumulate in `runs/master_groups.csv` and `runs/master_individual.csv`.

## Current stage (as of 2026-08): results analysis + thesis writing

The benchmark campaigns are essentially complete. The active work is **analysing the
accumulated results and writing the thesis document**, not launching new experiments.
The document lives in a separate repo (`../thesis`); this one holds only the tool.
Orient help accordingly:

- **Reach for** the ★ skills in the *Available skills* table below: `analyze-results`,
  `data-visualization`, `latex-tables`. The ones that work on the document itself
  (`research`, `pdf-annotations`) moved with it to the `thesis` repo. The generic
  scientific-writing toolkit (`scientific-writing`, `peer-review`, `statistical-*`,
  `uncertainty-and-units`, `scientific-visualization`, `experimental-design`) lives at
  user level, not in this repo — it is reusable anywhere and carries no project content.
- **Experiments are paused and GPU-only** — they run on the GCP VM (T4/L4), never on this
  macOS box (see below). Treat `run-experiment` / `edit-experiment` / `profile-ram` as
  secondary.
- **Open threads live in auto-memory** (theoretical-limit analysis, version-confound
  rerun, conclusions chapter, D vs D+FL ablation). Check `MEMORY.md` before asking.

## Execution environment

**All experiments and pytest runs happen on a remote GCP VM with a real GPU** — typically a **T4 (16 GB)** for E01–E16, or an **L4 (24 GB)** when reproducing the UnifiedNN paper workloads (E16–E17). The L4 shares the Ada Lovelace architecture and 24 GB VRAM with the RTX 4090 used in Taki et al. 2024, making it the closest reproduction target available on GCP.

**If you are running on a machine without an NVIDIA GPU (e.g. local macOS dev box):**
- ❌ **Do NOT run experiments** (`fugue run ...`) — they require CUDA and will fail or fall back to CPU producing meaningless wall-clock data.
- ❌ **Do NOT run `pytest tests/`** — most tests import `torch` and depend on real GPU profiling paths. CI runs them on Linux + CPU torch wheels; that's the supported test environment.
- ❌ **Do NOT run `fugue profile`** — the profiler reads from NVML and runs real training loops.
- ✅ **Do** run `ruff check .`, `ruff format .`, `mypy` — these are pure static analysis and work anywhere.
- ✅ **Do** edit code, write docs, and reason about behavior — but defer actual execution to the user (who has a GCP VM ready) or to CI.

If unsure whether a command needs GPU, ask the user before running it.

## Key commands

```bash
# Activate environment
source venv/bin/activate

# Quality gates — run before committing (also enforced in CI)
pre-commit run --all-files       # ruff lint+format + mypy
ruff check .                     # lint only
ruff format .                    # auto-format
mypy                             # type check (paths from pyproject.toml)
pytest tests/                    # unit tests
pytest tests/ -n auto            # in parallel: much of the suite waits on subprocesses
pytest tests/ --cov              # + coverage (floor: 40%, see pyproject)

# Compile the thesis (separate repo; tectonic is at /opt/homebrew/bin/tectonic)
# Figures and tables are generated here into figs/<timestamp>/ and copied BY HAND
# into the document repo: images to figs/, table_*.tex to paper/src/.
cd ../thesis/paper && tectonic main.tex            # -> ../thesis/paper/main.pdf

# `fugue` is the only entry point (after `pip install -e .`); every runnable
# piece is a sub-command of it, listed by `fugue --help`. See src/fugue/core/commands.py.
fugue list                       # experiments
fugue validate                   # check every experiment resolves, before burning GPU
fugue profile --filter <m>__<d>  # measure a (model, dataset) RAM/VRAM profile
fugue simulate --against new.json  # what those profiles would do to the layout
fugue prefetch                   # download datasets before measuring
fugue plots                      # all figures + tables
fugue tables                     # LaTeX tables only

# Run a single experiment (example: E01 with MPS, optional torch.compile)
fugue run --exp E01 --exec mp --compile

# Run an HPO experiment with a Ray Tune scheduler
fugue run --exp E12 --exec ray --scheduler asha

# A matrix of runs: the product of the selectors, one subprocess per cell
fugue run --exp E01:E15 --exec seq                    # sequential baseline, all of them
fugue run --exp E01:E15 --exec mp ray                 # MPS and Ray
fugue run --exp E12:E15 --exec ray --scheduler fifo asha --compile both
fugue run --exp all --exec unified_model --sweep ablation --passes 3 --resume

# Selection: ids (E01 E03), inclusive ranges (E08:E10, E08:, :E05), lists (1,4,5), all.
# --resume skips cells already in master_groups.csv (--since ignores older campaigns),
# --retries re-runs a failing cell, and a watchdog kills one that stops using CPU *and* GPU.

# Smoke-test every executor without downloading anything (synthetic plugin)
FUGUE_PLUGINS=tests/smoke_plugin.py fugue run \
    --model smoke_net --dataset smoke_clf --k 4 --epochs 1 \
    --exec seq mp ray unified_model --no-save-results

# Render figures + tables from whatever the CSVs contain: every comparison
# whose rows are present, one per declared feature sweep included
fugue plots
fugue plots --lang en   # English labels (default: es)

# Generate plots only (manual, flexible)
fugue plotter
```

## Architecture

Strategy pattern throughout `src/fugue/core/`:

```
ExperimentRunner (cli.py)
  ├── WorkloadStrategy    → EnsembleWorkload | CVWorkload | HPOWorkload | MultiModelWorkload
  └── ExecutionStrategy   → SequentialExecutor | MPSExecutor | RayExecutor | UnifiedModelExecutor
```

Both strategies come from a registry keyed by slug, not from a `match` in the
runner: `@register_executor("mine", label=…)` and `@register_workload("type")`
are all a plugin needs, and `--exec` / experiment `type` values are read back
out of those registries. An executor's slug is also its value in the `executor`
column of the results, so renaming one orphans the runs recorded under it.

Same shape for the smaller domains: `src/fugue/helpers/tasks.py` (loss + output shaping +
metric, with a `vectorised` flag the unified model checks before batching) and
`src/fugue/helpers/optimizers.py` (per-job builder plus the stacked one, registered
together so an optimizer cannot exist for three executors and be missing in the
fourth). A workload declares the config keys it needs (`required_keys`) and how
to validate its own shape, which is what `fugue validate` asks.

**A registry is a table of names, and reading it must not import torch.** Every
one of them — executors, workloads, tasks, optimizers — names its built-ins by
import path and resolves one when somebody asks for it, so `--exec`, `--type`
and `--task` can print their choices for the price of a dict. That is what
makes `fugue run --help` answer in 0.04 s instead of 1.5 s (measured on the
macOS dev box; the runner is slower and the ratio holds), and it is guarded by
`tests/test_torch_free_paths.py`: adding a `import torch` at the top of a
registry turns the suite red rather than quietly making every CLI invocation a
second slower. The implementations live next door — `src/fugue/helpers/task_kernels.py`,
`src/fugue/helpers/optimizer_builders.py` — where torch is already paid for.

Key files, relative to `src/fugue/` — except `registry/`, which is a data
directory at the repo root:
```
helpers/experiments.py       # The built-in catalogue: E01–E17 (E16–E17 = UnifiedNN paper workloads)
registry/                    # Yours, not the tool's: experiments.json you write, ram_profiles.json `fugue profile` measures

core/commands.py             # `fugue` dispatcher: the sub-command table, the only entry point
core/parser.py               # `fugue run`'s command line, and its entry point. Torch-free: `--help` costs nothing
core/cli.py                  # ExperimentRunner + what `fugue run` does once the argv is accepted
core/campaign.py             # Matrix behind a multi-cell `fugue run`: expand, resume, retries, watchdog
core/executors/registry.py   # Executor specs by slug: class, label, colour, capabilities
core/executors/              # One file per executor: seq.py, mps.py (+MPSManager), ray.py (+TrainActor, HpoTrainable), unified.py (MultiModel + UnifiedTrainer)
core/workloads.py            # Workload registry + EnsembleWorkload, CVWorkload, HPOWorkload, MultiModelWorkload

helpers/training.py          # JobSpec (frozen dataclass) + TrainingManager.train_one()
helpers/tasks.py             # Task registry: three names by import path, resolved on use. Torch-free
helpers/task_kernels.py      # What those names resolve to: loss, output shaping, "acc", and the K-sub-model kernels
helpers/optimizers.py        # Optimizer registry, same shape and same reason. Torch-free
helpers/optimizer_builders.py # Per-job build + the stacked build the unified model needs
helpers/stacked_optim.py     # StackedSGD/StackedAdam: optimizers over stacked params, per-sub-model hyperparameters
helpers/hardware.py          # GPUMonitor, estimate_max_parallel(), optimize_cluster_layout(), gpu_compute_mode()
helpers/prefetch.py          # Downloads the datasets ahead of a run, so a campaign does not stall on the network

core/executors/base.py       # ExecutionStrategy ABC. resolve_layout(): profile -> layout. finish(): what an executor returns, given only what it alone knows
examples/plugin.py           # A whole plugin — model, dataset, workload, executor — registered from outside. tests/test_example_plugin.py runs it on CPU
core/executors/features.py   # FeatureSet: how an executor publishes its own CLI flags and ablation ladder
core/executors/unified_features.py # The unified model's three extensions and the six ablation rungs
helpers/artifacts.py         # ArtifactManager: CSV/JSON persistence (+ CSV schema migration)
helpers/registries.py        # ModelSpec + Registries (experiments, profiles, lookups)
helpers/extensions.py        # @register_model / @register_dataset + external plugin loading
helpers/models.py            # Architectures + their registrations
helpers/datasets.py          # Dataset loaders + their registrations (offline-aware)
helpers/paths.py             # data/runs dirs + offline flag, all env-overridable
helpers/gpu.py               # gpu_key_from_name(): the slug that namespaces ram_profiles.json, torch-free so figs can use it
helpers/splitting.py         # SplitSpec + make_split()
helpers/utils.py             # Shared utilities

profiling/profile_resources.py # Empirical VRAM/RAM profiler — writes ram_profiles.json
profiling/sim_layouts.py       # `fugue simulate`: runs the real estimator over two profile sets and diffs the layouts

figs/plotter.py              # Plot functions — reads master CSVs
figs/gen_tables.py           # LaTeX table generators (dynamic columns)
figs/comparisons.py          # What `fugue plots` can draw: each declares its rows and its flags, and one is registered per declared sweep
figs/gen_comparison.py       # The generic comparison: executors over a set of runs, with and without compile
figs/interaction.py          # `--comparison interaction`: the compile effect against how long there is to amortise it, and each strategy's break-even
figs/gen_quality.py          # Accuracy/loss parity, drawn when the results carry it
figs/gen_features.py         # A figure per declared feature sweep: the ladder read as the tree it is, one comparison per sweep
figs/gen_all_plots.py        # Master script: walks the registry → figs/{timestamp}/{comparison}/
figs/i18n.py                 # String registry: pt(key) for plots, tt(key) for LaTeX; set_lang("es"|"en")
figs/sizes.py                # What a size class costs per job, read from ram_profiles.json instead of written into the labels
figs/tradeoffs.py            # `--comparison tradeoffs`: power vs time with energy isocurves, the VRAM law in K, and the cumulative profile
```

## Figure size

Every figure is drawn at `FIG_WIDTH_IN` (6.3 in), the text width of the
document that embeds them, so LaTeX includes them at natural size and 8.5 pt
in the figure is 8.5 pt on the page.

Height is one number too — see *Figure height* below. It used to be a ceiling
of **2.5 in** for anything the document stacks as a compile/no-compile pair,
on the grounds that a taller pair cannot share a page with text. Measured on
the compiled PDF, a pair at 3.3 in each does share one: the pair takes the top
of the page and five or six lines of text follow it, which is what pages 63,
68 and 69 look like today. What that ceiling was really protecting against is
white space, and white space is measured on the PDF rather than predicted from
the inches. The method — rasterise the PDF, measure the longest run of white
rows — is written down in the thesis repo, under "Figuras en la página".

## Bar grammar

One rule, and no clause that starts with "unless":

> Bars stand up, on one shared axis. The category goes on the horizontal axis,
> the series in the key above, and the value is read off the vertical axis.

Every metric is drawn that way — wall-clock, throughput, energy, efficiency,
VRAM, speedup, utilisation, the quality deltas and the ablation ladder — by
`_bar_plot` and its wrapper `_metric_figure`. Five of them used to be small
multiples, a panel per experiment with an axis of its own, which is a second
chart language for the same data; the ablation used to lie down, which was a
third.

Two things follow from the shared axis:

- **The axis goes logarithmic when the campaign does not fit on a linear one**
  (`LOG_SPREAD`, 20x between the largest and smallest bar). Throughput across
  E01–E11 spans 866x: linear, nine of the eleven experiments are a hairline
  under E05 and E06. The threshold is asked of the data, so the HPO figures —
  which span under 15x — stay linear. What log costs is that a bar's *length*
  stops being its value, since the frame has no zero; what it buys is that the
  comparison the figure exists for, which strategy wins *this* workload, is
  visible in every group.
- **Every bar carries its own value**, abbreviated to three significant
  figures — `1.67k`, `455k`, `1.2M`. How large it is set is measured, not
  chosen: `fit_bar_labels` draws the numbers at 7 pt, asks the rendered boxes
  whether any two overlap, and steps down to 5 pt while they do. Two labels
  side by side at very different heights do not collide, which on a
  logarithmic axis is most of them, so the question is the boxes and not the
  bar pitch.
- **The groups wrap when the numbers do not fit.** Eleven experiments by four
  strategies is forty-four labels along 5.8 in, and at any readable size they
  overlap; the figure is drawn again with the groups over two rows, and again
  over three, until they fit. The rows share one axis — the scale is what
  makes them comparable — and the figure is taller by 0.9 in per extra row.
  That is why `speedup` is one row and `vram_peak` is two: `1.51` is narrower
  than `3.87k`.
The rule lives next to the drawing, at the top of `src/fugue/figs/plotter.py`.

## Compilation is a factor, and it is drawn inside the panel

The campaign is **4 executors × 2 compile configurations × 15 experiments**, one
crossed design and not two studies. The bar figures draw it that way: eight
series in one panel, each strategy in its colour twice — dark without
compilation, pale with it (`shades_of`).

They used to be drawn once per configuration into `<slug>_nocompile/` and
`<slug>_compile/`, and the document stacked the two as (a) and (b). Two things
were wrong with that. Each panel asked its own numbers for a scale, so the HPO
speedup pair reached 3.58 in (a) and 2.93 in (b) and two bars of equal height
were two different numbers — which Wilke, *Fundamentals of Data Visualization*,
ch. 21, names outright. And even sized alike, the comparison the chapter is
about happened between two panels. The closest related work does not do it that
way: HFTA's Fig. 4 facets by workload × GPU and puts precision in the line
style.

Three things follow, and none of them is optional:

- **The reference is the run that did not compile**, fixed for every ratio on
  the figure (`MetricInput.reference`). Matched by configuration, both baseline
  bars are 1 by construction and the factor is the one thing the reference
  cannot show.
- **An executor that schedules trials draws one series**, on the scheduler that
  ran each experiment fastest *without* compilation, kept for both bars
  (`_best_scheduler(chosen_from=…)`). Four schedulers by two configurations is
  fourteen key entries; the merged table still reports every one.
- **`base` is drawn per size class.** Eight bars a group over eleven
  experiments leaves an eighth of an inch each, under what a value label needs.
  Four experiments wrapped two to a row is what fits, and the size class is the
  cut because it is the one the scatters facet by.

The key names the two factors separately — four colours, two shades
(`crossed_keys`) — because eight compound names take three lines above a 3.3 in
figure.

What stays a directory per configuration is the two **scatters**: both of their
axes are already spent on metrics, so a third variable has nowhere to go but a
second panel. `tradeoffs` is the same case and sizes its pair over both slices
through `scale_df`.

This is also why the metrics are a table (`METRICS`) of aggregation plus drawing
options rather than seven functions that do both: the driver hands all of them
one `MetricInput` instead of calling seven signatures twice each.

## Figure height

`FIG_HEIGHT_IN` (3.3 in) is to the vertical what `FIG_WIDTH_IN` is to the
horizontal: one number for the whole package. Every figure is drawn at 6.3 x
3.3 in, so two of them read side by side in the document are two readings of
the same picture. The scatters were 2.45 and the trade-off panels 2.5 and 3.0,
and those were the figures that read worst — a group of seven bars in 2.2 in is
a comb.

That holds for a chart that wraps its groups over two or three rows (see *Bar
grammar*): it wraps to buy width for the numbers and pays for it in row height,
not in inches. Growing instead was tried twice and the compiled document
answered both times — at 4.2 in a compile/no-compile pair stops sharing a page
with text, which cost two pages and three half-empty ones; at 3.5 in the
speedup pair cost one more. At the house height nothing moves, because nothing
is a different size than it was.

The ablation grid is the exception in kind rather than in principle: it is a
grid of six panels, each row drawn to the house height.

## Key order

Every key reads in the same order, whatever the figure iterated over to build
it: the reference first, then the strategies in the order the executor
registry declares them, then what is not a strategy — size classes, the
reference laws, the isocurves — in the order the figure appended it.

`keys_above()` sorts what it is handed rather than trusting the caller
(`key_rank`), and the bar drawers order their series by the same rank, so the
bars and the names of the bars cannot disagree. Before that, the scatters
sorted their key alphabetically and the trade-offs followed the rows, which
put *MPS, Ray, Baseline, Modelo Unificado* on one figure and another order on
the one beside it.

## Configuration (environment)

Nothing below is required; each has a working default. They exist so a clone
runs somewhere other than the original GCP VM without editing code.

| Variable | Default | Purpose |
|---|---|---|
| `FUGUE_DATA_DIR` | `<repo>/data` | Reuse datasets already on disk |
| `FUGUE_RUNS_DIR` | `<repo>/runs` | Where results and master CSVs are written |
| `FUGUE_REGISTRY_DIR` | `<repo>/registry` | Where what *you* define and measure is stored — starts empty, never searched past |
| `FUGUE_EXPERIMENTS_DIR` | `$FUGUE_REGISTRY_DIR` | Just `experiments.json`. Set it to define experiments of your own without giving up the measured profiles |
| `FUGUE_PROFILES_DIR` | `$FUGUE_REGISTRY_DIR` | Just `ram_profiles.json`. The other half of the split: measurements belong to a card, experiments to you |
| `FUGUE_FIGS_DIR` | `<repo>/figs` | Root for each render's timestamped output directory |
| `FUGUE_OFFLINE` | unset | Truthy: never download; loaders fail naming the path expected |
| `FUGUE_PLUGINS` | unset | Comma-separated modules or `.py` files registering extra models/datasets |

## Extending: models and datasets

Both are name → factory tables (`src/fugue/helpers/extensions.py`). Built-ins register
themselves in `src/fugue/helpers/models.py` and `src/fugue/helpers/datasets.py`; external code uses
the same decorators and never imports the core.

```python
# my_lab/extras.py
from helpers.extensions import DatasetBundle, register_model, register_dataset

@register_model("my_net")
def build(n_classes, in_shape): ...          # -> nn.Module

@register_dataset("my_data")
def load(root, download): ...                 # -> DatasetBundle(train, test, n_classes, in_shape)
```

```bash
FUGUE_PLUGINS=my_lab.extras fugue validate
```

Installed packages can declare a `fugue.plugins` entry point instead.
A new (model, dataset) pair needs a profile before it can be scheduled:
`fugue profile --filter my_net__my_data`.

Always run `fugue validate` after adding an experiment, in `src/fugue/helpers/experiments.py` or your own `registry/experiments.json`: it
checks every experiment's model, dataset and profile without touching the GPU.

## Code conventions

- **Language**: English only — code, comments, identifiers, string values, log messages
- **Formatter / linter**: `ruff` (lint + format, replaces black + isort). Config in `pyproject.toml`.
- **Type checker**: `mypy` over `src/fugue/helpers/`, `src/fugue/core/`, `figs/`, `src/fugue/profiling/`, `tests/`. Heavy ML deps ignored via overrides.
- **Type hints**: required on all new functions; use `from __future__ import annotations`
- **Dataclasses**: `@dataclass(frozen=True)` for value objects (`JobSpec`, `SplitSpec`, `ModelSpec`)
- **New executors/workloads**: implement the ABC and register it with `@register_executor("slug", …)` / `@register_workload("slug")`. The runner reads them back out of the registry; nothing is edited in `cli.py`.
- **No over-engineering**: avoid helpers or abstractions used in only one place

## Dependencies

All Python deps live in `pyproject.toml` under `[project].dependencies` (single list — no dev/runtime split).
Install with `setup.sh` (handles APT packages + the torch index URL that PEP 621 cannot express: it picks cu118 through cu130 from the installed driver).
The `requirements/` directory was removed.

`uv.lock` is **not** versioned. Any `uv run` writes one, and nothing here
installs from it: `setup.sh` and every CI job pick the torch wheel per
platform, which no lock can do from the driver. What a user installs comes
from the ranges in `[project].dependencies`.

## CI

`.github/workflows/ci.yml` runs four parallel jobs on push to `main` and on every PR:
- **ruff** — `ruff check` + `ruff format --check`
- **typecheck** — `mypy` against CPU torch and the installed package (cached)
- **tests** — `pytest tests/` (CPU torch wheels, the full dependency set)
- **package** — build the wheel, `twine check`, install it clean, run `fugue --help`

One deliberate asymmetry between jobs, and one property that used to be one:

- **typecheck installs torch; it used to not.** Without torch, every
  `Tensor | Module` union collapses to `Any` and the gate passes while
  checking nothing — it was hiding 38 real errors.
- **the cheap paths must not import `ray`, `sklearn`, `transformers` or
  `datasets`.** This was enforced by installing tests `--no-deps`, so that
  their absence asserted it. That is an install strategy standing in for a
  test, and it retires itself the moment somebody resolves the full pyproject
  — which happened. `tests/test_heavy_deps_stay_lazy.py` asserts it directly
  now, the same way `test_torch_free_paths.py` does for torch, so the tests job
  installs everything and the check survives it.

Path filters skip CI on docs-only changes (`*.md`, `*.pdf`, `*.png`, `*.tex`, `figs/2026-*`, `runs/`).
Concurrency cancels in-flight runs when a new commit lands on the same ref.

### What the minutes go to

Metered on a private repository, so measured rather than assumed. A run of the
tests job spent 83 s installing and 88 s testing, and `--durations=25` said 70
of those 88 seconds sat in 25 tests — every one of them a test that spawns a
fresh interpreter to prove what an import does *not* pull in. Three things
follow, and each is aimed at one of those numbers:

- **The environment is cached, not just the wheels.** `cache: pip` saves the
  download and unpacks it again on every run. The `actions/cache` entry over
  `pythonLocation` keeps the installed site-packages, keyed on `pyproject.toml`
  so a change to the pins misses and rebuilds.
- **The suite runs on two workers** (`-n auto`; a hosted runner has two vCPUs).
  A test blocked on a subprocess is not using its core, which is what the
  second worker fills — the reason parallelism pays here despite the core
  count.
- **A hung test costs a test.** `timeout = 300` in `[tool.pytest.ini_options]`;
  the job's own `timeout-minutes` is the backstop behind it, not the guard. A
  deadlock used to cost the full 30 minutes.

Together, on a warm cache: the tests job goes from 3 m 01 s to 1 m 45 s, mypy
from 1 m 03 s to 56 s. The first run after a `pyproject.toml` change still
pays about 70 s to write the new cache, which is the trade.

What was considered and not done: marking the subprocess tests `slow` and
running them only on `main`. They are the gate for a property `AGENTS.md`
calls load-bearing — that the cheap paths import neither torch nor the heavy
dependencies — and a gate that does not block a merge is not one.

## Releasing

The version lives in **one** place, `fugue.__version__`; `pyproject.toml` reads
it (`dynamic = ["version"]`). Never write it in both.

The distribution is **`fugue-bench`** on PyPI — `fugue` there is an unrelated
distributed-computing project. The import name and the CLI stay `fugue`, so
only the install line differs.

```bash
# 1. bump __version__ in src/fugue/__init__.py, commit
# 2. tag it — the workflow refuses a tag that disagrees with __version__
git tag v0.1.0 && git push origin v0.1.0
```

`.github/workflows/release.yml` takes it from there: gates, tag-matches-version,
build, `twine check`, then publish. Nothing is uploaded if any of those is red,
because a release cannot be un-published.

Its gates install the **full** dependency set, unlike ci.yml: that job's minimal
set exists to prove a property, this one is the last look before an upload that
cannot be undone.

**One-time setup on PyPI**, before the first tag. There is no API token to
create or store — PyPI verifies an OIDC token GitHub mints for this repository:

1. PyPI → *Your projects* → *Publishing* → add a **pending publisher**
   (`fugue-bench` does not exist yet; a pending publisher creates it on first
   use and becomes a normal one).
2. Owner `joaquinarroyo`, repository `fugue`, workflow `release.yml`,
   environment `pypi`.
3. GitHub → *Settings* → *Environments* → create `pypi`. Add yourself as a
   required reviewer if a publish should wait for a human.

The repository being private changes none of this. Private repositories mint
OIDC tokens the same way and PyPI does not read repository visibility; what
private costs is Actions minutes, which are metered rather than free.

Versioning is SemVer, and 0.x means the minor is where breaking changes go.
Say so in the release notes rather than leaving somebody to find out from a
traceback.

## Concurrency estimation

`optimize_cluster_layout()` in `src/fugue/helpers/hardware.py` jointly optimises `(jobs, num_workers)`:
iterates over all feasible DataLoader worker counts, calls `estimate_max_parallel()` at each,
selects the config that maximises parallel jobs then DataLoader workers.
MPSExecutor uses one pass; RayExecutor uses two passes (head overhead → worker overhead).

Profiles are optional. With no profile for a (model, dataset) pair there is no
memory figure to divide by, so `ExecutionStrategy.resolve_layout()` warns and
runs every job at once — `--max-parallel N` / `--num-workers N` override the
layout in that case and in every other. An unprofiled GPU keeps its own key and
resolves to an empty profile dict; it never borrows another card's numbers.

## `runs/` layout and CSV schema

A result is a **row**, not a directory. `runs/` holds the two master CSVs plus an
optional `samples/` dir for GPU time series — the one artifact with more than one row
per job. The old `<exp>/<timestamp>/<job>/` tree is gone; every field it carried is a
column now. Root overridable with `$FUGUE_RUNS_DIR`.

**master_groups.csv** (28): `group_id, exp_id, executor, compile, mode, size, K, max_parallel, num_workers, scheduler, head_overhead_mb, features, T_group, total_samples, throughput_group, energy_group, gpu_util_mean, gpu_util_max, vram_peak_mb, timestamp, gpu_name, torch_version, cuda_version, nv_driver_version, gpu_compute_mode, gpu_vram_total_mb, cpu_model, cpu_cores`

**master_individual.csv** (29): `group_id, job_id, exp_id, dataset, model, executor, compile, num_workers, split_id, train_frac, total_time_s, total_samples, throughput_sps, gpu_util_mean, gpu_util_max, vram_peak_mb, energy_j, early_stopped, epochs_run, gpu_name, final_train_loss, final_train_acc, final_val_loss, final_val_acc, seed, batch_size, epochs, lr, amp`

> `gpu_util_mean` is NaN in master_groups for `seq` — use per-job individual rows instead.
>
> Adding a column is safe: `ArtifactManager` migrates an older header before appending
> (with a `.bak`), because `DictWriter` would otherwise shift every trailing value.

## Experiment size classification

| Size | Models |
|------|--------|
| `small` | MLP, SimpleCNN, MobileNetV3Small |
| `medium` | ResNet18 |
| `large` | ResNet50 |

What each class costs per job is **not** written here: `src/fugue/figs/sizes.py` reads it
from `registry/ram_profiles.json` for the card the runs are from, and prints it
into the legends and the table headers. A figure in this file would be a second
copy to keep in sync, which is the drift it was written to remove — the column
that used to be here said `~2 GB` for a class the profiles measure at ~208 MB.

## Commit convention

Conventional Commits — `feat`, `fix`, `refactor`, `add`, `docs`, `test`, `chore`, `perf`.
`add:` is used for non-code additions (results, plots, papers).

**Never add agent trailers to commits** — `Co-Authored-By: Claude`, `Generated
with …`, session links, or any other agent's equivalent. The message explains
the change; who typed it is not part of the record.

## Available skills

Use `/skill-name` or describe the task — the agent will invoke the right skill automatically:

> ★ = most relevant to the current stage (results analysis + thesis writing).

Everything listed here lives in `.claude/skills/` because it encodes something about
*this* repo — its paths, its CSV schema, its conventions. Generic tooling was moved to
user level so it is not vendored per project.

| Skill | Triggers on |
|-------|-------------|
| `analyze-results` ★ | Reading the master CSVs, generating plots, computing metrics |
| `data-visualization` ★ | Which comparison to run; regenerating figures via `figs/` |
| `latex-tables` ★ | Formatting/improving LaTeX tables (booktabs, academic style) |
| `git-commit` | Committing changes (Conventional Commits) |
| `update-docs` | Auto-updating AGENTS.md and README before a commit |
| `python-refactor` | Restructuring code, applying patterns |
| `pytorch-patterns` | PyTorch practices for training pipelines, plus this project's benchmark-reproducibility controls |
| `run-experiment` | Running/monitoring/debugging experiments (GPU-only — on the VM) |
| `edit-experiment` | Adding or modifying experiments/registry |
| `profile-ram` | Re-profiling `ram_profiles.json`, simulating layout with `fugue simulate` |
| `vm-bootstrap` | Bringing the GCP GPU VM up from scratch, and operating it during a campaign |
