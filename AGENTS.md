# fugue — project guide for agents

Agent-neutral file. `CLAUDE.md` points here; there is no second copy to keep in
sync.

## What this project does

Benchmarks GPU concurrency strategies for neural network training on a single NVIDIA GPU.
Strategies (sequential, MPS multiprocessing, Ray, unified model) run the same workloads (ensemble, CV, HPO, multi_model). The tool ships three demo experiments; the thesis's 17 (E01–E17) come from its plugin, `fugue_thesis`, in the thesis repo.
Results accumulate in `runs/master_groups.csv` and `runs/master_individual.csv` (not versioned; the thesis's campaign is in the thesis repo's `data/`).

## Where the thesis work lives

This repo is the tool. The thesis that uses it — the document, its figures and
tables (`gen/`), the campaign's CSVs (`data/`), and the plugin that registers
E01–E17 with their models and datasets (`fugue_thesis/`) — is the separate
`../thesis` repo, with its own `AGENTS.md`. The dependency runs one way:
thesis → fugue. Nothing here names the thesis's experiments, models or datasets.

Experiments are GPU-only and run on the GCP VM (T4/L4), never on this macOS box
(see below).

## Execution environment

**All experiments and pytest runs happen on a remote GCP VM with a real GPU** — the thesis used a **T4 (16 GB)** and an **L4 (24 GB)**; or in CI, on Linux with CPU torch wheels.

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

# `fugue` is the only entry point (after `pip install -e .`); every runnable
# piece is a sub-command of it, listed by `fugue --help`. See src/fugue/core/commands.py.
fugue list                       # experiments
fugue validate                   # check every experiment resolves, before burning GPU
fugue profile --filter <m>__<d>  # measure a (model, dataset) RAM/VRAM profile
fugue simulate --against new.json  # what those profiles would do to the layout
fugue simulate --card nvidia-t4  # another card's profiles; needed where there is no GPU
fugue prefetch                   # download datasets before measuring

# Run a single experiment (example: demo-ensemble with MPS, optional torch.compile)
fugue run --exp demo-ensemble --exec mp --compile
fugue run --exp demo-ensemble --exec mp --compile --compile-mode reduce-overhead   # mode: default unless told

# Run an HPO experiment with a Ray Tune scheduler
fugue run --exp demo-hpo --exec ray --scheduler asha

# A matrix of runs: the product of the selectors, one subprocess per cell
fugue run --exp all --exec seq                        # sequential baseline, all of them
fugue run --exp demo-ensemble:demo-cv --exec mp ray   # MPS and Ray
fugue run --exp demo-hpo --exec ray --scheduler fifo asha --compile both
fugue run --exp all --exec unified_model --features vf:0,s:0,fl:0 vf:1,s:0,fl:0 vf:1,s:1,fl:0 vf:1,s:1,fl:1 --passes 3 --resume
fugue run --exp all --exec unified_model --compile --features vf:1,s:0,fl:0 vf:1,s:0,fl:1 --passes 3 --resume   # the compiled ablation branch

# Selection: ids as `fugue list` shows them, inclusive ranges in that order (a:b, a:, :b),
# comma lists, all. The thesis's E01–E17 come from its plugin (thesis repo, fugue_thesis).
# --resume skips cells already in master_groups.csv (--since ignores older campaigns),
# --retries re-runs a failing cell, and a watchdog kills one that stops using CPU *and* GPU.

# Smoke-test every strategy without downloading anything (synthetic plugin)
FUGUE_PLUGINS=tests/smoke_plugin.py fugue run \
    --model smoke_net --dataset smoke_clf --k 4 --epochs 1 \
    --exec seq mp ray unified_model --no-save-results
```

## Architecture

```
fugue run ─► core/parser.py   OPTIONS → argparse; validate_inputs() reports every error at once
          ─► core/campaign.py one subprocess per cell (RunOptions); resume, retries, watchdog
          ─► core/cli.py      ExperimentRunner: workload → jobs, strategy → Dispatcher
                 ├── WorkloadStrategy  ensemble | cv | hpo | multi_model   (core/workloads.py)
                 └── Strategy (strategies/catalog.py)
                        ├── Dispatcher  parent process: plan() a Layout, dispatch(), aggregate()
                        └── Trainer     training process: the common steps, overridden per strategy
```

**A strategy is a declaration plus two roles.** `src/fugue/strategies/catalog.py` holds one
`Strategy` subclass per strategy, registered with `@register_strategy` in
`STRATEGIES`: its `slug` (the `executor` column and `--exec` value — a data key,
renaming one orphans its rows), `label`, `baseline`, `process_per_job`,
`features` (its `--features` switches, as `Flag`s), `records` (its own CSV
columns), `teardown` / `measure` hooks, and its `dispatcher` and `trainer` by
import path. The catalog is torch-free. Each strategy then lives in one file
with the same layout — 1. Dispatcher, 2. Trainer, 3. transport to another
process, 4. its own pieces in step order: `sequential.py`, `mps.py`, `ray.py`,
`unified_model.py`.

**The Trainer is the common path** (`src/fugue/training/trainer.py`, Template Method):
`load_data`, `build_models`, `compile`, `build_loaders`, `build_optimizer`,
`train_epoch`, `evaluate`, each with the default every strategy shares. A
trainer overrides a step only with its reason in `reasons`;
`Strategy.load_trainer()` refuses one that does not (or that explains a step it
does not override). seq and MPS override nothing, Ray only `load_data`, the
unified model its stacked steps. Measurement runs in callbacks outside the
clock (`src/fugue/training/callbacks.py`), and every training process starts through
`src/fugue/training/worker.py`: `bootstrap()` then `run_unit(slug, unit, opts)` — a child
gets the slug, not the class, and finds the trainer in the catalog.

**Options are declared once** (`src/fugue/core/options.py`): each `OptionSpec` yields its
parser flag, its place in a cell's argv, and whether `--resume` compares it.
`--features vf:1,s:0,fl:1` is generic, in the CSV column's own format, and
multi-valued as a matrix axis; code reads `opts.enabled("vf")`, which raises on
a key no strategy declares. `validate_inputs()` checks every input against the
catalog and `OPTIONS` (slugs, features per strategy, scheduler, ids, ranges) and
reports all errors together; `fugue validate` runs the same function.

**Layouts are planned, not guessed** (`src/fugue/helpers/layout.py`, torch-free):
`Dispatcher.plan(jobs, budget) -> Layout`, where `Budget` is the hardware plus
the profiles. The budget is a parameter, so `fugue simulate` asks every
`STRATEGIES.where(parallel=True)` about another card or profile file without
naming any of them.

**Every registry is a `Registry[T]`** (`src/fugue/helpers/registry.py`): strategies,
workloads, tasks, optimizers, splits, models, datasets, template rules. Names
are lower-cased, a name registered twice raises (built-ins included), built-ins
are named by import path and resolved on first use, and plugins are loaded
inside the first lookup. **Reading a registry must not import torch**: that is
what makes `fugue run --help` answer in 0.04 s instead of 1.5 s (macOS dev box),
and `tests/test_torch_free_paths.py` guards it.

**Rows are built from what ran** (`src/fugue/helpers/artifacts.py`): `RunRecord` turns the
jobs' results and the dispatcher's `aggregate()` into the two CSV rows; the
schema is the shared columns plus what the registered strategies and workloads
declare.

Key files, relative to `src/fugue/` — except `registry/`, which is a data
directory at the repo root:
```
api.py                       # What a plugin imports: every register_* and the classes to subclass. Torch-free to import
registry/                    # Yours, not the tool's: experiments.json you write, ram_profiles.json `fugue profile` measures. Neither is versioned; created on first write

core/commands.py             # `fugue` dispatcher: the sub-command table, the only entry point
core/parser.py               # `fugue run`'s command line. Torch-free: `--help` costs nothing
core/options.py              # OPTIONS, RunOptions, Flag/Features, validate_inputs()
core/cli.py                  # ExperimentRunner + what `fugue run` does once the argv is accepted
core/campaign.py             # The matrix behind `fugue run`: expand, resume, retries, watchdog
core/workloads.py            # Workload registry + EnsembleWorkload, CVWorkload, HPOWorkload, MultiModelWorkload

strategies/catalog.py        # Strategy declarations + STRATEGIES; load_trainer(), build_dispatcher(), release_gpu(). Torch-free
strategies/base.py           # Dispatcher: budget(), plan(), dispatch(), finish() → aggregate()
strategies/sequential.py     # The baseline: one job after another, in this process
strategies/mps.py            # MPS clients, one process per job (+ MPSManager, the daemon and its teardown)
strategies/ray.py            # Ray actors and Ray Tune trials (+ the head-node measure hook)
strategies/unified_model.py  # K models stacked into one: bucketing, build_bucket_model, TEMPLATE_RULES, vmap kernels

training/trainer.py          # JobSpec, Unit, Trainer: the common path, its steps overridable per strategy
training/callbacks.py        # The measurement window (clock, steady VRAM) + GPU monitor, Tune reporting
training/worker.py           # bootstrap() + run_unit(): the one way into a training process

helpers/registry.py          # Registry[T], resolve(), plugin loading ($FUGUE_PLUGINS, fugue.plugins entry points)
helpers/registries.py        # MODELS / DATASETS (+ Download declarations) and Registries: experiments, profiles. Torch-free
helpers/experiments.py       # The demo experiments (demo-ensemble, demo-cv, demo-hpo) + register_experiment
helpers/models.py            # The standard models: mlp, simplecnn, resnet18, resnet50
helpers/datasets.py          # The standard datasets: mnist, cifar10, cifar100 (offline-aware, mirrors + MD5)
helpers/layout.py            # HardwareBudget, ProfileBudget, Budget, Layout + the concurrency estimator. Torch-free
helpers/hardware.py          # NVML: free VRAM, compute mode, HardwareInfo (env), GPUMonitor
helpers/artifacts.py         # CSV schema (+ ENV_COLUMNS) + RunRecord
helpers/tasks.py             # Task registry (torch-free) → task_kernels.py: loss, output shaping, metric, K-sub-model kernels
helpers/optimizers.py        # Optimizer registry (torch-free) → optimizer_builders.py: per-job and stacked builds
helpers/stacked_optim.py     # StackedSGD/StackedAdam + the bucket optimizer assembly
helpers/splitting.py         # SplitSpec + the split registry
helpers/prefetch.py          # `fugue prefetch`: each dataset's declared downloads, verified by MD5
helpers/paths.py             # data/runs/registry dirs + offline flag, all env-overridable
helpers/gpu.py               # gpu_key_from_name(): the slug that namespaces ram_profiles.json, torch-free

profiling/profile_resources.py # `fugue profile`: VRAM/RAM per pair through the Trainer's steps; strategies' measure hooks
profiling/sim_layouts.py       # `fugue simulate`: each parallel strategy's plan() over two profile sets, diffed
examples/plugin.py             # A whole plugin — model, dataset, workload, strategy — through fugue.api. tests/test_example_plugin.py runs it on CPU
```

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
| `FUGUE_OFFLINE` | unset | Truthy: never download; loaders fail naming the path expected |
| `FUGUE_PLUGINS` | unset | Comma-separated modules or `.py` files that register models, datasets, experiments, workloads or strategies (relative paths are made absolute on first load) |

## Extending: plugins

A plugin is a module fugue imports before it reads any registry — named in
`$FUGUE_PLUGINS` or declared by an installed package under the `fugue.plugins`
entry point. It imports only `fugue.api`, which re-exports every `register_*`
and the classes to subclass (`Strategy`, `Dispatcher`, `Trainer`,
`WorkloadStrategy`, …). A name already registered, built-in included, raises.

```python
# my_lab/extras.py
from fugue.api import DatasetBundle, register_dataset, register_experiment, register_model

@register_model("my_net")
def build(n_classes, in_shape): ...          # -> nn.Module

@register_dataset("my_data")
def load(root, download): ...                 # -> DatasetBundle(train, test, n_classes, in_shape)

register_experiment("my-ensemble", {"type": "ensemble", "model": "my_net",
                                    "dataset": "my_data", "committee_size": 4,
                                    "batch_size": 128, "epochs": 5, "lr": 0.01})
```

```bash
FUGUE_PLUGINS=my_lab.extras fugue validate
```

A strategy is a `Strategy` declaration plus a `Dispatcher` and a `Trainer`;
`examples/plugin.py` is a complete one. A new (model, dataset) pair needs a
profile before the estimator can size it: `fugue profile --filter
my_net__my_data`. Until then a parallel run launches every unit at once.

Always run `fugue validate` after adding an experiment — in a plugin or in your
own `registry/experiments.json`: it checks every experiment's model, dataset and
profile without touching the GPU.

## Code conventions

- **Language**: English only — code, comments, identifiers, string values, log messages
- **Formatter / linter**: `ruff` (lint + format, replaces black + isort). Config in `pyproject.toml`.
- **Type checker**: `mypy` over `src/fugue/helpers/`, `src/fugue/core/`, `src/fugue/profiling/`, `tests/`. Heavy ML deps ignored via overrides.
- **Type hints**: required on all new functions; use `from __future__ import annotations`
- **Dataclasses**: `@dataclass(frozen=True)` for value objects (`JobSpec`, `SplitSpec`)
- **New strategies/workloads**: declare a `Strategy` under `@register_strategy` (with its `Dispatcher` and `Trainer`) or a `WorkloadStrategy` under `@register_workload("slug")`. The runner reads them back out of the registry; nothing is edited in `cli.py`.
- **Overriding a Trainer step**: write the reason in `reasons`, or `load_trainer()` refuses the trainer.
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

Path filters skip CI on docs-only changes (`*.md`, `*.pdf`, `*.png`, `*.tex`, `runs/`).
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

The estimator measures no job cost at run time. Concurrency is decided, in order:

1. what the user declares (`--max-parallel`, `--num-workers`), which always wins;
2. the estimate from the measured profile, when it is complete for the strategy;
3. otherwise every unit at once, with a warning that names the missing fields.

At run time it reads only the machine's budget (free VRAM, available RAM, CPU count),
of which it plans for a fraction: `--vram-safety` and `--ram-safety` (in (0, 1],
default `DEFAULT_SAFETY = 0.95` in `src/fugue/helpers/safety.py`, the one place it
is set). They are not recorded in the CSV and resume does not compare them, like
`--max-parallel`.

`Dispatcher.plan(jobs, budget)` returns the `Layout`. The default goes through
`optimize_cluster_layout()` in `src/fugue/helpers/layout.py`, which jointly optimises `(jobs, num_workers)`:
it iterates over all feasible DataLoader worker counts, calls `estimate_max_parallel()` at each,
and selects the config that maximises parallel jobs, then DataLoader workers. Each unit
costs its tensors (`vram_mb`) plus its process's VRAM outside the allocator, both from
the profile; DataLoader workers cost `_host.ram_worker_mb` each.

What applies is the strategy's to declare (`src/fugue/strategies/base.py`):
`process_vram_field` / `process_vram_field_compiled`, `required_pair_fields()`,
`required_host_fields()`, `group_ram_mb()` / `group_vram_mb()` (what the group pays
once), and `missing_profile_fields()`, the single completeness check. The hooks are
the extension point: a strategy whose processes do not follow the generic assumption
(MPS clients share the server's context) can override them with a measured cost. A compiled run
reads the compiled process field (Triton/Inductor modules live outside the allocator)
and needs only that one.

| Strategy | Process VRAM per unit | Paid once per group |
|---|---|---|
| `mp` | `vram_process[_compiled]_mb` per client, as if it had its own context: an overestimate, the server's VRAM left to the safety margin | — |
| `ray` | `vram_process[_compiled]_mb` per actor; RAM per actor is `ram_mb_ray*`, its runtime included | RAM: `_host.ram_ray_head_mb` (the head node) |
| `unified_model` | `vram_process[_compiled]_mb` once, for one unit holding `vram_mb × K` | — |
| `seq` | does not consult the estimator | — |

Profiles from before these fields existed were incomplete, so they were removed:
**the repository ships no `ram_profiles.json`**; `fugue profile` writes one for the
card it runs on. Until then every parallel run takes path 3. `fugue profile` creates
the file (and `registry/`) when it is missing; every reader treats a missing file as
no profiles. An unprofiled GPU keeps its own key and resolves to an
empty profile dict; it never borrows another card's numbers.

## `runs/` layout and CSV schema

A result is a **row**, not a directory. `runs/` holds the two master CSVs plus an
optional `samples/` dir for GPU time series — the one artifact with more than one row
per job. The old `<exp>/<timestamp>/<job>/` tree is gone; every field it carried is a
column now. Root overridable with `$FUGUE_RUNS_DIR`.

**master_groups.csv** (34): `group_id, exp_id, executor, compile, compile_mode, drop_last, seed, split_seed, config_id, mode, K, max_parallel, num_workers, scheduler, head_overhead_mb, features, T_group, total_samples, throughput_group, energy_group, gpu_util_mean, gpu_util_max, vram_peak_mb, vram_steady_mb, timestamp, gpu_name, torch_version, cuda_version, nv_driver_version, gpu_compute_mode, gpu_vram_total_mb, cpu_model, cpu_cores, determinism`

**master_individual.csv** (32): `group_id, job_id, exp_id, dataset, model, executor, compile, compile_mode, drop_last, num_workers, split_id, train_frac, total_time_s, total_samples, throughput_sps, gpu_util_mean, gpu_util_max, vram_peak_mb, vram_steady_mb, energy_j, early_stopped, epochs_run, gpu_name, final_train_loss, final_train_acc, final_val_loss, final_val_acc, seed, batch_size, epochs, lr, amp`

> `gpu_util_mean` is NaN in master_groups for `seq` — use per-job individual rows instead.
>
> `compile_mode` is the `torch.compile` mode (`--compile-mode`, torch's `default` unless
> told, the same for every executor), blank when nothing compiled. Rows from before
> the column are blank too: that campaign compiled the unified model with
> `reduce-overhead` and seq/MPS/Ray with `default`. Resume never counts a blank row for a
> compiled cell.
>
> `drop_last` says whether the training loader dropped its short last batch: `True` by
> default for every executor, `False` with `--keep-last-batch` (the unified model's
> stacked path drops it regardless, and its individual rows say so). Rows from before
> the column are blank: seq/MPS/Ray kept the tail then. Resume never counts them.
>
> `seed` and `split_seed` are the run's (`--seed`, `--split-seed`; each job adds its index
> to the first), and `config_id` hashes the experiment's definition, ad-hoc flags included.
> Resume compares the three. Rows from before the columns are blank: they count as the
> default seeds (42 and 0) and as any definition of their `exp_id`.
>
> `vram_peak_mb` is NVML's device-wide peak over the whole group (CUDA contexts, the cuDNN
> algorithm search of the first steps, evaluation included). `vram_steady_mb` is PyTorch's
> reserved peak after the first epoch and before evaluating, summed over the jobs that
> train in concurrent processes (MPS, Ray) and the largest job's elsewhere: what the
> tensors and allocator need once cuDNN's search, whose workspace is sized from free
> memory, is over. It excludes CUDA contexts (one per Ray actor, shared under MPS, one for
> the unified model), so compare strategies on both columns. In master_individual a
> unified-model row carries its whole process (all K models). Blank for one-epoch jobs.
>
> An experiment can add columns of its own with a `record` mapping (the thesis plugin
> records `size`); they land after `mode` and stay out of `config_id`.
>
> Adding a column is safe: the writer migrates an older header before appending
> (with a `.bak`), because `DictWriter` would otherwise shift every trailing value.

## Commit convention

Conventional Commits — `feat`, `fix`, `refactor`, `add`, `docs`, `test`, `chore`, `perf`.
`add:` is used for non-code additions (results, papers).

**Never add agent trailers to commits** — `Co-Authored-By: Claude`, `Generated
with …`, session links, or any other agent's equivalent. The message explains
the change; who typed it is not part of the record.

## Available skills

Use `/skill-name` or describe the task — the agent will invoke the right skill automatically:

Everything listed here lives in `.claude/skills/` because it encodes something about
*this* repo — its paths, its CSV schema, its conventions. Generic tooling was moved to
user level so it is not vendored per project.

| Skill | Triggers on |
|-------|-------------|
| `analyze-results` | Reading the master CSVs, computing metrics |
| `git-commit` | Committing changes (Conventional Commits) |
| `update-docs` | Auto-updating AGENTS.md and README before a commit |
| `python-refactor` | Restructuring code, applying patterns |
| `pytorch-patterns` | PyTorch practices for training pipelines, plus this project's benchmark-reproducibility controls |
| `run-experiment` | Running/monitoring/debugging experiments (GPU-only — on the VM) |
| `edit-experiment` | Adding or modifying experiments, models, datasets, workloads or strategies (plugins) |
| `profile-ram` | Re-profiling `ram_profiles.json`, simulating layout with `fugue simulate` |
| `vm-bootstrap` | Bringing the GCP GPU VM up from scratch, and operating it during a campaign |
