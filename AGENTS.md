# fugue — guide for agents working on the code

Agent-neutral file; `CLAUDE.md` points here. This file is for changing fugue.
To *use* fugue, read `README.md` or the installable skills in `skills/`.

## What this repo is

fugue benchmarks GPU concurrency strategies (seq, MPS, Ray, unified model) for
training many small models on one NVIDIA GPU. It ships a minimal set of models,
datasets and three demo experiments; everything else comes from plugins.

The thesis that uses it is a separate repo,
[thesis](https://github.com/joaquinarroyo/thesis) (`../thesis`), which runs its
campaign through fugue as a plugin. The dependency runs one way: thesis →
fugue. Nothing here names the thesis's experiments, models or datasets.

## Execution environment

Experiments run on a Linux host with an NVIDIA GPU; tests run in CI on Linux
with CPU torch wheels. **On a machine without an NVIDIA GPU** (the macOS dev
box):

- ❌ Do not run experiments (`fugue run`): no CUDA, meaningless numbers.
- ❌ Do not run `pytest`: CI is the supported test environment.
- ❌ Do not run `fugue profile`: it reads NVML and trains for real.
- ✅ Run `ruff check .`, `ruff format .`, `mypy`.
- ✅ Run CPU-only commands that answer from the registries: `fugue list`,
  `fugue validate`, `fugue <cmd> --help`, `fugue simulate --card <slug>`.
- ✅ Edit code and docs; leave GPU execution to the user or to CI.

If unsure whether a command needs a GPU, ask first.

## Setup and quality gates

```bash
./setup.sh                    # venv/ + torch wheel for the driver + `pip install -e ".[dev]"`
source venv/bin/activate

pre-commit run --all-files    # ruff lint+format + mypy, as CI
ruff check . && ruff format . # lint, format
mypy                          # src/ and tests/ (paths in pyproject.toml)
pytest tests/ -n auto --cov   # GPU host or CI only; coverage floor 40%

# Smoke-test every strategy with no download (synthetic plugin; CPU is enough for wiring)
FUGUE_PLUGINS=tests/smoke_plugin.py fugue run \
    --model smoke_net --dataset smoke_clf --k 4 --epochs 1 \
    --exec seq mp ray unified_model --no-save-results
```

## Architecture

```
fugue run ─► core/parser.py   OPTIONS → argparse; validate_inputs() reports every error at once
          ─► core/campaign.py one subprocess per cell (RunOptions); resume, retries, watchdog
          ─► core/cli.py      ExperimentRunner: workload → jobs, strategy → run_group()
                 ├── WorkloadStrategy  ensemble | cv | hpo | multi_model   (core/workloads.py)
                 └── Strategy (strategies/base.py)  parent process: start(), plan() a Layout, execute(), stop()
                        └── Trainer     training process: the common steps, overridden per strategy
```

**A strategy is one class, composed with a trainer.** `Strategy`
(`src/fugue/strategies/base.py`, torch-free) is the declaration in class
attributes and the behaviour in methods with defaults. `src/fugue/strategies/catalog.py`
holds one declaration per built-in, registered with `@register_strategy` in
`STRATEGIES`: `slug` (the `executor` column and `--exec` value — a data key,
renaming one orphans its rows), `label`, `baseline`,
`features` (its `--features` switches, as `Flag`s), `records` /
`records_job` (its CSV columns), `teardown` / `measure` hooks, and its
`implementation` (the subclass of it that runs it) and `trainer` by import
path. The catalog is torch-free. Each built-in lives in one file with the same
layout — 1. Strategy (e.g. `RayStrategy(catalog.Ray)`), 2. Trainer,
3. transport to another process, 4. its own pieces in step order:
`sequential.py`, `mps.py`, `ray.py`, `unified_model.py`.

**The Trainer is the common path** (`src/fugue/training/trainer.py`, Template Method):
`load_data`, `build_models`, `compile`, `build_loaders`, `build_optimizer`,
`train_epoch`, `evaluate`. A trainer trains a `Unit`: the jobs one step loop
trains together, with their seeds — one job for seq, MPS and Ray, a bucket of
K for the unified model. Processes are the strategy's business, not the
unit's. Every trainer's steps have the same signatures (the unit, or the state
`setup` built for it); `evaluate` returns one metrics dict per job and
`run(unit)` one row per job. A trainer overrides a step only with its reason
in `reasons`; `Strategy.load_trainer()` refuses one that does not (or explains
a step it does not override). seq and MPS override nothing, Ray only
`load_data`, the unified model its stacked steps.

**Measurement is callbacks** (`src/fugue/training/callbacks.py`), one
interface of four events (`on_train_begin`, `on_epoch_begin`, `on_epoch_end`,
`on_train_end`) plus `fields()` for the row. fugue's own are
`ClockCallback` (training time), `VramWindowCallback` (steady VRAM after the
first epoch) and, for seq's trainer, `GPUMonitorCallback`, in
`Trainer.measures`. `Trainer.notify` alone decides the measurement window:
with no other callback it opens once before the first epoch and closes once
after the last (no device sync in between); with other callbacks it pauses
around each epoch's events, so an observer's work stays out of the time. The
unified model's loop sends the same events, one epoch per round. The group row's steady VRAM combines as the strategy's
`group_vram()` says (the largest by default; the sum for a process per job). A group runs through one fixed sequence,
`run_group()` (`src/fugue/strategies/base.py`): `start()`, the plan (once,
lazily, through `RunContext.plan()`), the group's `GroupClock`, `execute()`,
`stop()` whatever happened, then `aggregate()`. A strategy written as `execute()`
gets the clock, the plan and the group row from it. Ray plans in `start()`
before `ray.init`, so the head's RAM is charged once, from the profile; mp
plans after its MPS server is up and runs its units through
`RunContext.spawn()`, which fails the group when a job does not come back.
The unified model plans a `UnifiedLayout` whose `parts` are the stretches it
trains one after another (its buckets when they do not fit together), so
`fugue simulate` reads the layout that runs. Every
training process starts through `src/fugue/training/worker.py`: `bootstrap()`
then `run_unit(slug, unit, opts)` — a child gets the slug, not the class.

**Options are declared once** (`src/fugue/core/options.py`): each `OptionSpec` yields
its parser flag, its place in a cell's argv, and whether `--resume` compares
it. `--features vf:1,s:0,fl:1` is generic; code reads `opts.enabled("vf")`,
which raises on a key no strategy declares. `validate_inputs()` checks every
input against the catalog and `OPTIONS` and reports all errors together;
`fugue validate` runs the same function.

**Layouts are planned, not guessed** (`src/fugue/helpers/layout.py`, torch-free):
`Strategy.plan(jobs, budget) -> Layout`; `Budget` is the hardware plus the
profiles. The budget is a parameter, so `fugue simulate` asks every
`STRATEGIES.where(parallel=True)` about another card without naming any.

**Every registry is a `Registry[T]`** (`src/fugue/helpers/registry.py`): strategies,
workloads, tasks, optimizers, splits, models, datasets, template rules.
Strategy slugs match exactly; the others are lower-cased. A name registered
twice raises, built-ins are named by import path and resolved on first use,
and plugins load inside the first lookup. **Reading a registry must not import
torch** (it keeps `fugue run --help` at ~0.04 s); `tests/test_torch_free_paths.py`
guards it, and `tests/test_heavy_deps_stay_lazy.py` does the same for ray.

**Rows are built from what ran** (`src/fugue/helpers/artifacts.py`): `RunRecord` turns
the jobs' results and the strategy's `aggregate()` into the two CSV rows.
The schema is the shared columns plus what registered strategies and workloads
declare, plus an experiment's `record` fields (validated before training;
they cannot name a column the tool writes).

### Key files (under `src/fugue/`)

```
api.py                        # The public plugin API: every register_* and the classes to subclass. Torch-free
core/commands.py              # `fugue` sub-command table, the only entry point
core/parser.py                # `fugue run`'s command line. Torch-free
core/options.py               # OPTIONS, RunOptions, Flag/Features, validate_inputs()
core/cli.py                   # ExperimentRunner
core/campaign.py              # The matrix: expand, resume, retries, watchdog
core/workloads.py             # Workload registry + the four built-in workloads
strategies/catalog.py         # built-in declarations + STRATEGIES; build_strategy(). Torch-free
strategies/base.py            # Strategy, RunContext, run_group(): start → plan → clock → execute → stop → aggregate. Torch-free
strategies/sequential.py      # The baseline
strategies/mps.py             # MPS clients (+ MPSManager, the daemon and its teardown)
strategies/ray.py             # Ray actors and Tune trials (+ the head-node measure hook, Ray-only helpers)
strategies/unified_model.py   # K models stacked: BucketBuilder, build_bucket_model, TEMPLATE_RULES, vmap kernels
strategies/stacked_optim.py   # StackedSGD/StackedAdam, their builders, the bucket optimizer assembly
training/trainer.py           # JobSpec, Unit, UnitOptions, Trainer
training/callbacks.py         # Callback hooks: ClockCallback, VramWindowCallback, GPUMonitorCallback
training/worker.py            # bootstrap() + run_unit()
helpers/registry.py           # Registry[T], resolve(), plugin loading ($FUGUE_PLUGINS, fugue.plugins entry points)
helpers/registries.py         # MODELS / DATASETS (+ Download) and Registries: experiments, profiles. Torch-free
helpers/experiments.py        # demo-ensemble, demo-cv, demo-hpo + register_experiment, record validation
helpers/models.py             # mlp, simplecnn, resnet18, resnet50
helpers/datasets.py           # mnist, cifar10, cifar100 (offline-aware, mirrors + MD5)
helpers/layout.py             # HardwareBudget, ProfileBudget, Budget, Layout, the estimator. Torch-free
helpers/hardware.py           # NVML: free VRAM, compute mode, HardwareInfo, GPUMonitor
helpers/artifacts.py          # CSV schema (+ ENV_COLUMNS) + RunRecord + header migration
helpers/tasks.py              # Task registry (torch-free) → task_kernels.py
helpers/optimizers.py         # Optimizer registry (torch-free) → optimizer_builders.py
helpers/splitting.py          # SplitSpec + the split registry
helpers/prefetch.py           # `fugue prefetch`
helpers/paths.py              # data/runs/registry dirs, env-overridable, checkout vs installed
helpers/runtime_env.py        # Process env set before torch loads: allocator, Inductor cache, scratch dir
helpers/safety.py             # DEFAULT_SAFETY, the one place it is set
profiling/profile_resources.py  # `fugue profile`
profiling/sim_layouts.py        # `fugue simulate`
```

`examples/plugin.py` is a complete plugin (model, dataset, workload, strategy)
that `tests/test_example_plugin.py` runs on CPU; keep it working with the API.

## Concurrency estimation and the profiler

Concurrency is decided in order: what the user sets (`--max-parallel`,
`--num-workers`); else the estimate from a profile complete for the strategy;
else every unit at once with a warning naming the missing fields. At run time
only the budget is read (free VRAM, available RAM, CPUs), scaled by
`--vram-safety` / `--ram-safety`; these are not recorded and `--resume` does
not compare them.

The default `plan()` calls `optimize_cluster_layout()`: over every feasible
DataLoader worker count it calls `estimate_max_parallel()` and keeps the most
parallel jobs, then the most workers. What applies is the strategy's to
declare in `src/fugue/strategies/base.py`: `process_field()`,
`required_pair_fields()`, `required_host_fields()`, `group_ram_mb()` /
`group_vram_mb()` (paid once per group), `ram_first()` / `ram_marginal()`, and
`missing_profile_fields()`, the single completeness check.

| Strategy | Process VRAM per unit | RAM | Paid once per group |
|---|---|---|---|
| `mp` | `vram_process[_compiled]_mb` per client (overestimate: clients share the server's context) | `ram_mb[_compiled]` + `ram_mb_marginal[_compiled]` | — |
| `ray` | the same, per actor | `ram_mb_ray` + `ram_mb_ray_marginal`; compiled `ram_mb_ray_compiled`, always uniform | `_host.ram_ray_head_mb` |
| `unified_model` | once, for one unit holding `vram_mb × K` | — | — |
| `seq` | does not consult the estimator | | |

Two-value RAM model when `marginal < first`, else uniform.

The profiler (`src/fugue/profiling/profile_resources.py`) measures each pair in plain
subprocesses first (phase 1: `vram_mb`, `ram_mb*`, `vram_process*`,
`_host.ram_worker_mb`), then calls each strategy's `measure` hook (Ray:
`profile_actor_n` sequentially for base, `profile_concurrent` with all N
actors at once for compiled, because they compile together). Phase 1 drops the
page cache before the first process (root or passwordless sudo; it warns
otherwise) and keeps every process alive until all are sampled, so deltas of
`MemAvailable` are incremental. Invariants after Ray's phase:
`ram_mb_ray ≥ ram_mb`, `ram_mb_ray_marginal ≥ ram_mb_marginal`,
`ram_mb_ray_compiled ≥ ram_mb_compiled`, `ram_mb_ray_marginal_compiled = None`.
It builds models with `build_module` (never `get_model`, which reads the
profiles being measured), trains with the experiment's optimizer and pinned
loaders, and saves after each phase.

No `ram_profiles.json` ships. A card with no section resolves to empty
profiles; it never borrows another card's numbers.

## CSV schema

The headers and the meaning of every column are written once, in
`skills/fugue-results/references/columns.md`, which users install with the
skill. `tests/test_docs_match_the_code.py` asserts the headers match
`GROUP_COLUMNS` / `INDIVIDUAL_COLUMNS`: adding a column means updating that
file in the same commit. The writer migrates an older header before appending
(with a `.bak`); a CSV with the retired `unn_features` column is refused.

## Code conventions

- **English** for code, comments, identifiers, logs and these docs.
- **ruff** lint + format (line length 88), **mypy** over `src/` and `tests/`;
  both pinned in the `dev` extra. Do not hand-format.
- Type hints on every new function; `from __future__ import annotations`;
  `X | None`, `list[T]`.
- `@dataclass(frozen=True)` for value objects (`JobSpec`, `SplitSpec`); never
  add mutable state to `JobSpec`.
- New strategy: a `Strategy` subclass under `@register_strategy` that writes
  `execute()`, plus a `Trainer` if it trains differently, in one file. New workload: `@register_workload("slug")` with
  `required_keys`. Nothing in `src/fugue/core/cli.py` is edited.
- Overriding a Trainer step: write the reason in `reasons`.
- Heavy imports (torch, ray) inside the function that needs them on any path
  reachable from a registry read or `--help`.
- Where it goes: GPU hardware → `src/fugue/helpers/hardware.py`; sizing a group →
  `src/fugue/helpers/layout.py`; data splits → `src/fugue/helpers/splitting.py`; a strategy's own
  helper → that strategy's file.
- No helpers or abstractions used in only one place. No `import *`, mutable
  defaults, bare `except:`, or `print()` in library code (use `logging`).

## Dependencies

`pyproject.toml`: runtime in `[project].dependencies` (exact pins for torch and
ray: the stack is part of the measurement), development tools in the `dev`
extra. `setup.sh` exists for the torch index URL that PEP 621 cannot express
(cu126, cu129 or cu130 from the driver, CPU otherwise) and installs `-e ".[dev]"`.
`uv.lock` is not versioned: no lock can pick the torch wheel per driver.

## CI

`.github/workflows/ci.yml`, on push to `main` and on every PR:

- **ruff**: `ruff check` + `ruff format --check`, at the pinned version.
- **mypy**: against CPU torch and the installed package (torch installed, or
  every `Tensor` collapses to `Any`).
- **tests**: `pip install -e ".[dev]"` over CPU torch, `pytest -n auto --cov`
  (two workers; most slow tests wait on subprocesses). `timeout = 300` per test.
- **package**: build the wheel, `twine check`, install it alone with
  `--no-deps`, check it installs only `fugue` at the declared version, then run
  `fugue --help`, `fugue list`, `fugue run --help` and `import fugue.api`
  without torch.

The installed environment is cached per `pyproject.toml` hash. The path filter
skips CI when a change touches only `*.md` files, so a docs-only PR does not
run the docs tests: they run on the next PR that touches code.

## Releasing

The version lives only in `fugue.__version__` (`dynamic = ["version"]`). The
distribution is `fugue-bench` (`fugue` on PyPI is another project); import and
CLI stay `fugue`. SemVer; on 0.x the minor carries breaking changes, say so in
the release notes.

```bash
# bump __version__ in src/fugue/__init__.py, commit, then:
git tag vX.Y.Z && git push origin vX.Y.Z
```

`.github/workflows/release.yml` calls `ci.yml` as its gates, checks the tag
against `__version__`, builds, and publishes through PyPI Trusted Publishing
(OIDC, no token). One-time setup: on PyPI add a pending publisher (owner
`joaquinarroyo`, repo `fugue`, workflow `release.yml`, environment `pypi`); on
GitHub create the `pypi` environment, with a required reviewer if a publish
should wait for a human.

## Parked work

The saturation sweep and theoretical-limit analysis (analytical ceiling,
`detect_knee()`, `mem_bw_util_pct`) are on the tag `archive/theoretical-limit`,
not on `main`: `git checkout -b saturation archive/theoretical-limit`.

## Commits

Conventional Commits: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`,
`perf` (and `add` for non-code additions), optional scope (`ray`, `mps`,
`unified_model`, `cli`, `profiling`, `deps`, …). Imperative subject under 72
characters; a body for non-obvious rationale. One concern per commit; a doc
made stale by a change goes in the same commit as the change.

`main` changes only through a pull request with green CI (the ruleset requires
it). Pull requests are merged **with rebase** (`gh pr merge --rebase`), never
with a merge commit or squash: `main` stays linear and every commit keeps its
message.

**Never add agent trailers to commits** — `Co-Authored-By: Claude`, `Generated
with …`, session links, or any other agent's equivalent. The message explains
the change; who typed it is not part of the record.

## Skills

`skills/` holds the skills users install with `npx skills add
joaquinarroyo/fugue`: `fugue-run`, `fugue-plugin`, `fugue-results` (with the
CSV schema in `references/`), `fugue-profile`. They are written for a
user with `pip install fugue-bench`: no internal source paths, no thesis, no
dev conventions. A change to a flag, a column or the plugin API updates the
skill that shows it. The docs test checks the sub-commands and flags of the
`fugue` calls they show (inline or in shell blocks, env-prefixed or continued
with `\`), the backticked paths and the CSV headers; a flag in a table, or a
wrong value for a real flag, it does not see.
