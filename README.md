# fugue

**fugue** trains many neural networks on a single GPU and measures what you gain
depending on how you run them. You declare a workload — an ensemble, a
cross-validation, a hyperparameter search, a heterogeneous set of models —
choose a concurrency strategy, and it leaves the time, energy, GPU utilisation
and peak memory of that run in a CSV.

_The name comes from the musical fugue: several independent voices enter on the
same subject and sound at once, each one complete, over a single instrument._

## Context

fugue is the experimental tool of the **undergraduate thesis** _Desarrollo de
estrategias para el entrenamiento paralelo de modelos neuronales en GPUs
individuales_ — [Licenciatura en Ciencias de la
Computación](https://dcc.fceia.unr.edu.ar), Facultad de Ciencias Exactas,
Ingeniería y Agrimensura, UNR.

- Author: Joaquín Arroyo
- Advisor: Dr. Matías Gerard · Co-advisor: Dr. Leandro Vignolo

The document — methodology, results, analysis and conclusions — lives in a
separate repo: [thesis](https://github.com/joaquinarroyo/thesis). This README
covers only how to use the tool.

## Why

The common case in a lab is not one huge model but **many small ones**: five
folds, ten seeds, twenty hyperparameter configurations. None of them fills the
GPU on its own. Running them one at a time wastes the card; running them all at
once sometimes saturates it and ends up worse. Which of the two happens depends
on the model, the batch size, the host RAM and the specific GPU — you don't
derive it, you measure it.

fugue exists to measure that on your hardware, with the four strategies running
the same workload under the same conditions.

It helps if you have **one** GPU and many independent trainings to launch. It
does not help you split **one** large model across several GPUs: that is
DDP/FSDP and a different problem.

## Goal

Compare, over the same measurement, four ways of occupying a single GPU:

| `--exec` | How it shares the GPU | Where it tends to pay off |
|----------|-----------------------|---------------------------|
| `seq` | One job at a time | Baseline the speedup is computed against |
| `mp` | Processes sharing SMs via CUDA MPS | Medium jobs that do not saturate VRAM |
| `ray` | Time-multiplexed processes, with a scheduler | HPO with early stopping |
| `unified_model` | One process, one CUDA context | Many small jobs, where per-process overhead dominates |

The comparison rests on measurement invariants: same GPU, same software
environment, same data and same seeds for every strategy. The execution
environment (torch, CUDA, driver and CPU versions) is stored in every result
row, next to the numbers it qualifies.

## Built-in strategies

Each executor is a different way of dividing the GPU among the jobs of a
workload. They run the same workload and write the same metrics, so comparing
them is direct. What follows is the minimum needed to pick one and know what to
expect; the full treatment — what each mechanism measures, how they behave and
why — is in the thesis (work in progress).

### `seq` — Sequential

Runs one job at a time, in the same process, until all are done. There is no
concurrency: it is the denominator the other three are compared against. Each
job gets its own seed derived from `--seed`.

### `mp` — Concurrent processes with CUDA MPS

Launches jobs as independent processes (`spawn`) that share the GPU through
**CUDA MPS**: their kernels coexist on different SMs instead of taking turns.
The executor brings the `nvidia-cuda-mps-control` daemon up and down on its own,
and assigns each client a fraction of the SMs via
`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`, split evenly among the concurrent
processes.

The cost is that each process pays for its own CUDA context, its own copy of the
dataset and, with `--compile`, its own compilation.

Requires `nvidia-cuda-mps-control` to be installed and reachable on `PATH` (on
several distributions it lives in `/usr/sbin`). `setup.sh` warns if it is
missing.

### `ray` — Ray Tune

Launches jobs as Ray actors, or as Ray Tune *trials* when the workload is a
hyperparameter search. **It does not use MPS**: each worker opens its own CUDA
context and the driver time-multiplexes them, switching contexts rather than
dividing SMs.

What it contributes is not the sharing mechanism but the scheduler:
`--scheduler` accepts `fifo`, `asha`, `median` and `hyperband`, and the last
three cut off the worst-performing trials early. In HPO that usually matters
more than any concurrency gain; outside HPO — ensembles, cross-validation —
there is nothing to prune and only the coordinator's overhead remains.

### `unified_model` — Unified Model

`--exec unified_model` trains every job inside a single PyTorch process, sharing
the CUDA context and one copy of each dataset. It is an in-house implementation
inspired by the UnifiedNN paper (Taki et al. 2024), with three extensions that
can be switched off one at a time for ablation studies, with `--features`:

| Key | What it does |
|-----|--------------|
| `vf` | `torch.vmap` + `functional_call`: a single batched kernel for K homogeneous sub-models |
| `s` | One CUDA stream per bucket, to overlap different buckets (off whenever the run compiles) |
| `fl` | One loss over `(K·B, C)` instead of K separate ones |

All three are on by default. `--features vf:0,s:0,fl:0` is the paper-equivalent
configuration; keys left out keep their default. The effective combination is
persisted in the `features` column in the same format (e.g. `vf:1,s:1,fl:0`).

Several values run one cell each, so the six canonical configurations
(baseline → vmap → two terminal branches, streams and compile, each with and
without fused loss) are two commands — see the matrix examples below. The keys
are declared by the strategy (`Flag` in its catalog entry), not by the CLI: a
new strategy with its own switches gets them through the same `--features`.

## Installation

Python 3.13, and disk for the datasets you run. Two supported scenarios, and only two:

| | What for | What you need |
| --- | --- | --- |
| **Linux** (Debian/Ubuntu and others) | Running benchmarks. The only place where the numbers mean anything. | NVIDIA GPU with driver ≥ 550 |
| **macOS** (Apple Silicon or Intel) | Development: writing code, running the tests, reading already-measured CSVs. | Nothing special |

**The CUDA Toolkit is not needed**: PyTorch wheels ship their own CUDA runtime.
`setup.sh` detects the system and resolves both paths — `apt-get` on Linux,
`brew` on macOS — and on macOS installs the CPU stack and skips everything
NVIDIA-related instead of failing.

Windows is not supported and there are no plans for it to be.

```bash
git clone https://github.com/joaquinarroyo/fugue.git
cd fugue
python3 -m venv venv && source venv/bin/activate
./setup.sh
```

**Install it in a virtualenv of its own, not next to your project.** The
dependencies are pinned to exact versions — `torch==2.11.0`, `ray==2.53.0` —
and that is the point rather than an oversight: a speedup only means something
if every strategy was measured against the same stack, so the stack is part of
the instrument. Those pins will fight anything else you have installed. fugue
is a measuring tool you run; what you add to it goes in a plugin (see
[Extending](#extending)), not the other way round.

### Without cloning

```bash
python3 -m venv venv && source venv/bin/activate
pip install fugue-bench          # the distribution is fugue-bench
fugue --help                     # the command stays fugue
```

The distribution is **`fugue-bench`** because `fugue` on PyPI is an unrelated
distributed-computing project. The import name and the CLI are both `fugue`;
only the install line differs.

That is the way in if you want to *run* fugue — the CLI, the demo experiments,
your own plugins. What it does not do is
the thing `setup.sh` exists for: pip takes PyTorch from PyPI, which is the CUDA
build that wheel happens to target rather than the one matching your driver. On
a machine where the numbers are meant to mean something, clone and run
`setup.sh`.

`setup.sh` detects the CUDA version the driver reports, picks the matching
PyTorch wheel (cu118 … cu130, or CPU if there is no GPU) and installs the
project in editable mode. It exists only for that: the extra index cannot be
declared in `pyproject.toml`.

To check everything landed:

```bash
nvidia-smi                                                    # driver alive
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
fugue validate                                                # every experiment resolves
```

## Usage

The installation leaves **a single command**, `fugue`, and everything else hangs
off it as a sub-command. `fugue --help` lists them; `fugue <subcommand> --help`
shows the options of each.

| Sub-command | What for |
|-------------|----------|
| `fugue run` | Run experiments: one, a range, or a whole matrix |
| `fugue list` | List the available experiments |
| `fugue validate` | Check that every experiment resolves, without training |
| `fugue profile` | Measure VRAM/RAM per (model, dataset) pair — once per new GPU |
| `fugue simulate` | See what layout today's profiles give, and what new ones would change |
| `fugue prefetch` | Download the datasets before measuring |

Typical flow:

```bash
fugue list                         # what experiments exist
fugue validate                     # that models, datasets and profiles resolve
fugue profile                      # optional: profile the GPU (~30-60 min, once)

fugue run --exp demo-ensemble --exec seq     # baseline
fugue run --exp demo-ensemble --exec mp      # MPS
fugue run --exp demo-hpo --exec ray --scheduler asha
fugue run --exp demo-ensemble --exec unified_model --compile
```

Main `fugue run` flags:

| Flag | Default | What it does |
|------|---------|--------------|
| `--exp demo-ensemble` | required | Experiments: ids, ranges in `fugue list` order (`demo-ensemble:demo-cv`), comma lists or `all` |
| `--task` | `classification` | What the model learns: decides the loss and what "accuracy" measures (ad-hoc only) |
| `--exec` | `seq` | Strategies: `seq`, `mp`, `ray`, `unified_model` (accepts several) |
| `--compile` | off | `off`, `on` or `both` (runs each cell with and without `torch.compile`) |
| `--scheduler` | `fifo` | Ray Tune schedulers (accepts several; an error unless a selected strategy takes one) |
| `--features` | each switch's default | A strategy's switches, in the `features` column's format: `--features vf:1,s:0,fl:1`. Several values are a matrix axis; a key no selected strategy declares is an error |
| `--seed` / `--split-seed` | 42 / 0 | Training and split seed |
| `--gpu` | 0 | GPU index |
| `--max-parallel` | estimated | How many jobs at once (sub-models under `unified_model`) |
| `--num-workers` | estimated | DataLoader workers per job |
| `--vram-safety` / `--ram-safety` | 0.95 / 0.95 | Fraction of the free VRAM / available RAM the estimate may fill, in (0, 1]. `fugue simulate` takes them too |

### Concurrency: estimated, or by hand

How many jobs run at once and with how many DataLoader workers is estimated from
the measured VRAM/RAM profiles and the host's cores, and is recorded in the
`max_parallel` column of the group CSV.

**The profile is optional.** If there is none for that (model, dataset) pair — a
brand-new GPU, your own model — there is nothing to divide memory by, so fugue
warns and launches every job together. It may fit, or it may OOM: no check is
possible without having measured first. That is where `--max-parallel` comes in,
fixing the group size by hand so you can lower it until it fits:

```bash
fugue run --exp demo-ensemble --exec mp                    # all 4 at once, no safety net
fugue run --exp demo-ensemble --exec mp --max-parallel 2   # two at a time
```

`fugue profile` is still what turns that trial and error into an estimate: once
the pair is measured, concurrency follows on its own and `--max-parallel`
becomes unnecessary.

### Campaigns

`fugue run` accepts several experiments and several configurations at once: the
product of what you pass is the run matrix.

```bash
fugue run --exp all --exec seq                                # full baseline
fugue run --exp demo-ensemble:demo-cv --exec mp --compile     # only those two, compiled
fugue run --exp 1,4,5 --exec seq mp ray              # three executors, three experiments
fugue run --exp demo-hpo --exec ray --scheduler fifo asha --compile both
fugue run --exp all --exec unified_model --features vf:0,s:0,fl:0 vf:1,s:0,fl:0 vf:1,s:1,fl:0 vf:1,s:1,fl:1 --passes 3 --resume
fugue run --exp all --exec unified_model --compile --features vf:1,s:0,fl:0 vf:1,s:0,fl:1 --passes 3 --resume
```

- Experiment selection takes ids, spelled as `fugue list` shows them, inclusive
  ranges in that order (`a:b`, `a:`, `:b`), comma lists or `all`.
- `--compile both` runs each cell with and without `torch.compile`;
  `--scheduler` only expands for Ray, so sweeping it does not duplicate runs of
  the others.
- `--passes N` repeats the whole matrix; `--resume` skips cells already present
  in `master_groups.csv` (with `--since TIMESTAMP` to ignore older campaigns),
  and `--retries N` retries a failing cell.

Each cell runs in its own process, as the bash scripts this replaced used to do.
That is not an implementation detail: the TorchInductor cache is cleared when the
process starts, so `--compile` warmup is measured cold, the CUDA context starts
clean and the allocator does not arrive fragmented from the previous run. It is
also what makes it possible to kill and retry a hung cell — a watchdog declares
one dead if it stops consuming CPU **and** GPU.

### Configuration through the environment

Everything has a working default; these variables exist to run fugue outside the
original machine without touching code.

| Variable | Default | What for |
|----------|---------|----------|
| `FUGUE_DATA_DIR` | `<repo>/data` | Reuse already-downloaded datasets |
| `FUGUE_RUNS_DIR` | `<repo>/runs` | Where result CSVs are written |
| `FUGUE_REGISTRY_DIR` | `<repo>/registry` | Where what *you* define and measure is stored. Starts empty; point it elsewhere and the tool reads and writes there, starting from scratch |
| `FUGUE_EXPERIMENTS_DIR` | `$FUGUE_REGISTRY_DIR` | Just `experiments.json`. Define experiments of your own while still reading the profiles measured for a clone |
| `FUGUE_PROFILES_DIR` | `$FUGUE_REGISTRY_DIR` | Just `ram_profiles.json`. Split from the above because the two have opposite lives: you write experiments, the machine measures profiles |
| `FUGUE_OFFLINE` | unset | If truthy nothing is downloaded: each loader fails naming the path it expected |
| `FUGUE_PLUGINS` | unset | Modules or `.py` files that register extra models/datasets |

```bash
FUGUE_DATA_DIR=/mnt/datasets FUGUE_OFFLINE=1 fugue run --exp demo-ensemble --exec mp
```

## What it produces

A result is **one row**, not a directory:

```
runs/
├── master_individual.csv   # one row per job:   time, throughput, energy, final accuracy
├── master_groups.csv       # one row per group: makespan, total energy, peak VRAM, environment
└── samples/                # optional: GPU time series, if sampling was on
```

The most-used columns: `executor`, `compile`, `exp_id`, `T_group` (group
makespan), `throughput_group`, `energy_group`, `vram_peak_mb`, `max_parallel`.
The full schema of both CSVs is in [AGENTS.md](AGENTS.md).

Speedup is not stored: it is derived when analysing, as `seq`'s `T_group` over
that of the compared strategy.

The repository versions no results: `runs/` is where a checkout writes its own,
and a fresh install writes to the working directory. The thesis's measurements
(540 groups over 17 experiments, on a T4 and an L4) are versioned in the
[thesis repository](https://github.com/joaquinarroyo/thesis), under `data/`, with
the account of what was measured and how to read it.

### Figures and tables

fugue measures and writes the CSVs; it does not draw. The thesis's figures and
tables are generated in [its own repository](https://github.com/joaquinarroyo/thesis)
from its copy of the results, because every choice in them — page width, palette, language,
which comparisons — belongs to that document and not to the tool.

## Experiments

Three small demos ship with the tool (`src/fugue/helpers/experiments.py`), one per
workload the built-in models and datasets can run:

| ID | Family | What it parallelises | K |
|----|--------|----------------------|---|
| `demo-ensemble` | `ensemble` | Four ResNet18 on CIFAR-10, different seeds | 4 |
| `demo-cv` | `cv` | 3-fold cross-validation of a small CNN on MNIST | 3 |
| `demo-hpo` | `hpo` | A 2×2 grid over learning rate and batch size | 4 |

The thesis's campaign (E01–E17, with its own models and datasets) is not part of
the tool: it lives in the [thesis repository](https://github.com/joaquinarroyo/thesis)
as a plugin (`fugue_thesis`), registered the way any plugin registers its own.

`fugue list` prints them with their hyperparameters.

### Running something that is not in the registry

You do not need to define an experiment to try one: `fugue run` accepts the
description directly, builds the definition in memory and runs.

```bash
fugue run --model resnet18 --dataset cifar10 --k 5 --epochs 10 --exec mp
fugue run --model mlp --dataset mnist --type cv --k 5
fugue run --model resnet18 --dataset cifar10 --type hpo \
          --search-space lr=0.1,0.01 batch_size=64,128 --exec ray
fugue run --type multi_model --model simplecnn resnet18 --dataset mnist cifar10
```

The id recorded in the CSVs is `adhoc` unless you pass `--name`. The results are
rows like any other, with the same schema. To make something permanent it is
worth writing it into `registry/experiments.json`, which is merged over the
built-in catalogue — or pointing `FUGUE_REGISTRY_DIR` at your own copy.

Before a long run it is worth prefetching the datasets:

```bash
fugue prefetch         # the datasets the experiments name
fugue prefetch --all   # every registered dataset, plugins' included
```

## Extending

Everything the tool knows about lives in a registry: models, datasets,
experiments, workload types, strategies, tasks, optimizers, splits. A plugin
registers into them from outside and imports one module, `fugue.api`. A name
already registered — a built-in included — raises instead of replacing it.

A plugin is loaded before any registry is read: name it in `$FUGUE_PLUGINS` (a
dotted module or a `.py` file, comma-separated) or, from an installed package,
declare it under the `fugue.plugins` entry point:

```toml
[project.entry-points."fugue.plugins"]
my_lab = "my_lab.fugue_plugin"
```

`examples/plugin.py` is a whole plugin in one file — a model, a dataset, a
workload and a strategy. It runs on CPU against a synthetic dataset, and
`tests/test_example_plugin.py` runs it in CI, so it is the copy of this section
that cannot go stale:

```bash
FUGUE_PLUGINS=examples/plugin.py FUGUE_EXPERIMENTS_DIR=examples \
    fugue run --exp X01 --exec threads seq --no-save-results
```

### Models, datasets and experiments

```python
# my_lab/extras.py
from fugue.api import Download, register_dataset, register_experiment, register_model

@register_model("my_net")
def build(n_classes, in_shape):
    ...                                   # -> nn.Module

@register_dataset("my_data", downloads=(
    Download("my_data.tar.gz", md5="...", urls=("https://mirror/a", "https://origin/b")),
))
def load(root, download):
    ...                                   # -> DatasetBundle(train, test, n_classes, in_shape)

register_experiment("my-ensemble", {
    "type": "ensemble", "model": "my_net", "dataset": "my_data",
    "committee_size": 4, "batch_size": 128, "epochs": 5, "lr": 0.01,
})
```

```bash
FUGUE_PLUGINS=my_lab.extras fugue validate
fugue prefetch --exp my-ensemble         # fetches the declared downloads, verified by MD5
fugue profile --filter my_net__my_data   # optional: without this concurrency is not estimated
```

`downloads` is optional; a dataset that fetches itself (or ships with its
loader) leaves it out. An experiment can label its rows with columns of its own
through a `record` mapping, e.g. `"record": {"size": "medium"}`: they are
written after `mode` and are not part of the experiment's `config_id`.

### Strategies

A strategy is a declaration and two roles. The **declaration** is what the rest
of the tool reads: the slug (what `--exec` accepts and what the CSV's
`executor` column stores), its switches, its columns. The **dispatcher** runs in
the launching process and decides how a group's jobs are spread; the
**trainer** trains them, inheriting every step of the common path.

```python
from fugue.api import Dispatcher, Flag, Strategy, Trainer, Unit, UnitOptions, register_strategy

class MyTrainer(Trainer):
    """Overrides nothing: jobs train exactly as under the baseline."""

class MyDispatcher(Dispatcher):
    def dispatch(self, jobs, gpu_index, seed, *, workload=None):
        layout = self.plan(jobs, self.budget(gpu_index))   # Layout(units, workers)
        t0 = time.perf_counter()
        results = [...]                   # however this strategy runs them, e.g.
                                          # MyTrainer(UnitOptions(gpu_index, layout.workers)).run(Unit(job, seed + i))
        return results, self.finish(
            jobs, results, T_group=time.perf_counter() - t0,
            units=layout.units, workers=layout.workers,
            my_column="whatever this strategy alone measured",
        )

@register_strategy
class Mine(Strategy):
    slug = "mine"
    label = "Mine"
    dispatcher = MyDispatcher             # or "my_lab.mine:MyDispatcher", resolved on use
    trainer = MyTrainer
    records = ("my_column",)
    features = (Flag("fast", "fast path", help="what --features fast:1 turns on"),)
```

`plan()` sizes the group from the measured profile and the machine's budget;
`--max-parallel` and `--num-workers` always win. `finish()` builds the group
row through `aggregate()`: pass what only this strategy knows — the group's
wall-clock, the layout it used, its own declared columns — and the id, the slug,
K, the compile flag and the totals come from `jobs` and `results`. *Where* the
clock starts is deliberately not decided for you: it is a measurement boundary.
A strategy whose jobs combine differently (energy, memory) overrides
`aggregate()`, and nothing else.

A trainer may override any step — `load_data`, `build_models`, `compile`,
`build_loaders`, `build_optimizer`, `train_epoch`, `evaluate` — but only with
the reason written down, or the catalog refuses to load it:

```python
class MyTrainer(Trainer):
    reasons = {"build_loaders": "one loader shared by every job of the group"}

    def build_loaders(self, job, train_subset, val_subset, seed):
        ...
```

A column is yours as soon as you declare it: `records` adds one to
`master_groups.csv`, `records_job` adds one to `master_individual.csv` (filled
from each per-job result), and the header is the union of what is registered.
`features` are read in code with `self.features.enabled("fast")` (or
`opts.enabled(...)`) and recorded in the `features` column; `--features` with a
key the selected strategies do not declare is rejected before anything runs.
`teardown` and `measure` name functions the campaign calls to release the GPU
after a killed cell, and `fugue profile` calls to measure what the strategy
costs beyond its jobs.

### Workload types and splits

A workload type — how an experiment expands into jobs — is registered under the
value the experiment's `type` field will carry:

```python
from fugue.api import WorkloadStrategy, register_workload

@register_workload("my_sweep")
class MySweep(WorkloadStrategy):
    records = ("my_axis",)                # a per-job column of its own

    def generate_jobs(self, exp_id, **kwargs):
        cfg = self.config(exp_id)         # the experiment, as the registry resolved it
        return [self._make_job(..., extra={"my_axis": value}) for value in ...]
```

What varies from job to job is the workload's knowledge, so it declares it:
without `records` the value survives only inside `job_id`, as text.

Splits carry two independent things, which is why "train on a quarter of the
data" is not a kind of its own: `SplitSpec.kind` says how the data is
partitioned (`fixed`, `holdout`, `kfold`), and `train_frac` says how much of the
resulting training side is used. The second composes with every value of the
first, and is recorded for every job.

A partition the tool does not have — stratified, temporal, grouped — is
registered like everything else, and gets `train_frac` applied to whatever it
returns:

```python
from fugue.api import register_split
from fugue.helpers.splitting import Split

@register_split("temporal")
def _temporal(dataset, spec):
    cut = int(len(dataset) * 0.8)
    return Split(Subset(dataset, range(cut)), Subset(dataset, range(cut, len(dataset))))
```

### Tasks and optimizers

A task defines its loss, how the output is shaped before that loss, and what
number it reports as "accuracy" — a hit rate, an R², a per-token accuracy:

```python
from fugue.api import TaskSpec, register_task

register_task(TaskSpec(
    slug="my_task",
    criterion=MyLoss,
    prepare=lambda out, y: (out, y),
    evaluate=lambda model, loader, device: {"loss": ..., "acc": ...},
))
```

An optimizer is registered with **both** implementations, because the project
builds it twice: once per job (plain torch) and once stacked over K sub-models in
the Unified Model. Registering them together is what prevents it existing for
three strategies and missing from the fourth:

```python
from fugue.api import OptimizerSpec, register_optimizer

register_optimizer(OptimizerSpec(
    slug="lion",
    build=lambda params, lr, **kw: Lion(params, lr=lr, **kw),
    stacked_target="my_lab.stacked:build_stacked_lion",   # optional
))
```

Without `stacked_target`, the Unified Model rejects that optimizer by name rather
than guessing. Same for a task with no vectorised kernel.

## Development

```bash
pre-commit install           # once
pre-commit run --all-files   # ruff + mypy + assorted checks
pytest tests/                # 600+ tests, run on CPU
```

CI runs `ruff`, `mypy` and `pytest` on every PR, over CPU torch and with a
minimal subset of dependencies (no `ray`, `sklearn`, `transformers`): every
module that uses them has to import them inside the function that needs them.
The test job fails if coverage drops below 40 %, as a ratchet and not as a
target — a good part of the code needs a real GPU to execute.

Code conventions and architecture details: [AGENTS.md](AGENTS.md).

### Parked work

The saturation sweep and the theoretical-limit analysis — analytical ceiling from
VRAM and CPU, `detect_knee()` over the throughput curve, the monitor's
`mem_bw_util_pct` — were explored and left out; the thesis lists them as future
work. They are not on `main`, they are on the `archive/theoretical-limit` tag:

```bash
git checkout -b saturation archive/theoretical-limit
```

A tag and not a branch on purpose: it is ~1000 lines that work but that nobody is
carrying forward, and a parked branch suggests otherwise.

## Common problems

**`nvidia-smi` fails after a kernel update.** DKMS did not rebuild the NVIDIA
modules for the new kernel; `dkms status` shows which ones they are built for.

```bash
sudo apt-get install -y linux-headers-$(uname -r)
sudo /usr/sbin/dkms install nvidia-current/550.163.01 -k $(uname -r)
sudo modprobe nvidia
```

**Ray kills workers over memory.** The RAM profiles went stale, or the current
GPU was never profiled. Compare with `fugue simulate` and re-profile with
`fugue profile`.

**MPS does not start, or is left as a zombie.** A previous run left the daemon
hanging:

```bash
sudo pkill -f nvidia-cuda-mps && sudo rm -rf /tmp/mps_pipe /tmp/mps_log
```

**`torch.compile` fails.** If the error mentions `ptxas` or Triton, reinstall
torch with its official wheel, which ships its own `ptxas`. If it mentions `nvcc`
or `cpp_extension`, then the full CUDA Toolkit is needed. If it is a RAM spike
while compiling, re-profile with `--compile` so that `ram_mb_compiled` gets
measured.

## License

MIT — see [LICENSE](LICENSE).
