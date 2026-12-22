---
name: fugue-plugin
description: Extend fugue from outside the package with a plugin — register models, datasets, experiments, workload types, tasks, optimizers, splits or a whole new concurrency strategy through `fugue.api`. Use when the user wants to benchmark their own model or dataset with fugue, define experiments, write an `experiments.json` (`~/.local/share/fugue/` when pip-installed, `registry/` in a clone, or `$FUGUE_EXPERIMENTS_DIR`), add a strategy (a Strategy subclass + its Trainer), or load code with FUGUE_PLUGINS or the `fugue.plugins` entry point.
---

# Extending fugue with a plugin

Everything fugue knows lives in a registry: models, datasets, experiments,
workload types, strategies, tasks, optimizers, splits. A plugin registers into
them and imports only `fugue.api` (torch-free to import). A name already
registered, a built-in included, raises.

Built in: models `mlp`, `simplecnn`, `resnet18`, `resnet50`; datasets `mnist`,
`cifar10`, `cifar100`; workload types `ensemble`, `cv`, `hpo`, `multi_model`;
experiments `demo-ensemble`, `demo-cv`, `demo-hpo`.

## Loading a plugin

```bash
FUGUE_PLUGINS=my_lab.extras fugue validate             # a dotted module
FUGUE_PLUGINS=./extras.py,my_lab.more fugue list       # or .py files, comma-separated
```

Or, from an installed package:

```toml
[project.entry-points."fugue.plugins"]
my_lab = "my_lab.fugue_plugin"
```

## Models, datasets, experiments

```python
# my_lab/extras.py
from fugue.api import Download, DatasetBundle, register_dataset, register_experiment, register_model

@register_model("my_net")
def build(n_classes, in_shape):               # -> nn.Module
    ...

@register_dataset("my_data", downloads=(       # downloads is optional
    Download("my_data.tar.gz", md5="...", urls=("https://mirror/a", "https://origin/b")),
))
def load(root, download):                      # -> DatasetBundle(train, test, n_classes, in_shape)
    ...                                        # download=False: no network, raise naming the path

register_experiment("my-ensemble", {
    "type": "ensemble", "model": "my_net", "dataset": "my_data",
    "committee_size": 4, "batch_size": 128, "epochs": 5, "lr": 0.01,
})
```

Then:

```bash
FUGUE_PLUGINS=my_lab.extras fugue validate          # always, after adding an experiment
FUGUE_PLUGINS=my_lab.extras fugue prefetch --exp my-ensemble
FUGUE_PLUGINS=my_lab.extras fugue profile --filter my_net__my_data   # optional, see fugue-profile
```

`fugue validate` imports the factory of every model and dataset an experiment
names and checks it takes `(n_classes, in_shape)` or `(root, download)`. It
does not call them: what they return is only seen when a job runs.

### Experiments without code

`experiments.json` in the registry dir (`<repo>/registry/` in a clone,
`~/.local/share/fugue/` installed, or `$FUGUE_EXPERIMENTS_DIR`) is merged over
what is registered. Same shape, keyed by id:

```json
{
  "my-cv": {"type": "cv", "model": "resnet18", "dataset": "cifar10", "folds": 5,
            "batch_size": 128, "epochs": 10, "lr": 0.01,
            "optimizer": "sgd", "optimizer_kwargs": {"momentum": 0.9},
            "amp": true, "record": {"size": "medium"}}
}
```

| Field | Notes |
|---|---|
| `type` | `ensemble` (`committee_size`), `cv` (`folds`), `hpo` (`search_space`, optional `holdout`, default 0.2), `multi_model` (`models` list), or a plugin's workload |
| `model`, `dataset` | Any registered name; `fugue validate` lists the known ones on a miss |
| `optimizer` | Default `adamw`; `optimizer_kwargs` passed through |
| `amp` | Mixed precision |
| `record` | Optional extra columns for the group row (e.g. `size`). Cannot name a column the tool writes. Not part of `config_id` |

HPO `search_space` is a grid: `{"lr": [0.001, 0.01], "batch_size": [64, 128]}`
is 4 trials. `multi_model` has no top-level `model`/`dataset`; each entry of
`models` needs `name`, `dataset`, `batch_size`, `epochs`, `lr`.

## A new strategy

A strategy is one class. Its class attributes are the declaration (`slug`,
`label`, `features`, `records`, …); its methods say how a group runs, each with
a default:

| Method | Default | Override to |
|---|---|---|
| `start(run)` | nothing | bring up what the strategy owns (a daemon, a cluster); call `run.plan()` here to plan before or after it |
| `plan(jobs, budget)` | the layout from the measured profiles, `--max-parallel`/`--num-workers` winning | lay units out differently |
| `execute(units, run)` | — (required) | run the units; return one row per job |
| `stop(run)` | nothing | take down what `start` brought up; always called, even when something raised |

fugue runs them in one fixed sequence: `start` → plan → the group's clock and
device monitor start → `execute` → they stop → `stop` → the group row → CSV.
`run` is a `RunContext`:

- `run.layout` (`units`, `workers`), `run.jobs`, `run.gpu_index`, `run.workload`;
- `run.here(unit)`: train a unit in this process with the strategy's trainer;
- `run.spawn(units, init=)`: each unit in a fresh process, `layout.units` at a
  time; `init` (a module-level function or a `partial` of one) runs in the
  child first; raises when a job does not come back;
- `run.unit_options(**over)`: the `UnitOptions` a unit trains with;
- `run.record(**cols)`: this strategy's own group columns, as declared in
  `records`.

The **Trainer** trains the units and inherits every step of the common path
(`load_data`, `build_models`, `compile`, `build_loaders`, `build_optimizer`,
`train_epoch`, `evaluate`). A trainer trains a `Unit`: the jobs one step loop
trains together, with their seeds. Built-in strategies hand it units of one
job, except `unified_model`, whose units are buckets of K stacked models.
Every step takes the unit, or the state `setup` built for it, and `run(unit)`
returns one row per job. A strategy with no `trainer` gets the common one.

```python
from fugue.api import (Flag, RunContext, RunOptions, Strategy, Trainer, Unit,
                       register_strategy)

class MyTrainer(Trainer):
    reasons = {"evaluate": "prints what it scores"}   # required per override

    def evaluate(self, state, loader):                 # same signature as the base step
        metrics = super().evaluate(state, loader)      # one entry per job of the unit
        print(metrics)
        return metrics

@register_strategy
class Mine(Strategy):
    slug = "mine"                  # --exec value and `executor` column: a data key, never rename
    label = "Mine"
    trainer = MyTrainer            # or "my_lab.mine:MyTrainer", resolved on use
    records = ("features",)        # group columns; records_job adds per-job ones
    features = (Flag("fast", "fast path", help="what --features fast:1 turns on"),)

    def __init__(self, *, features=None, **limits):    # declared features arrive here
        super().__init__(**limits)
        self.switches = features or Mine.effective(RunOptions())

    def execute(self, units: list[Unit], run: RunContext):
        run.record(features=self.switches.csv())
        return [row for unit in units for row in run.here(unit)]
```

- A trainer that overrides a step without a reason in `reasons` (or explains a
  step it does not override) is refused when loaded.
- A strategy that declares `features` gets the run's switches as the
  `features=` keyword argument; read one with `.enabled("fast")`, and record
  `features.csv()` to fill the `features` column. `--features` with an
  undeclared key is rejected before anything runs. `examples/plugin.py` shows
  the whole path.
- Heavy code (torch, a cluster library) imported at the top of the strategy's
  module makes `fugue list` pay for it. To avoid that, declare the strategy in
  a light module and name the subclass that runs it in `implementation`
  (`"my_lab.mine_impl:MineImpl"`), as the built-ins do.
- `teardown` (release the GPU after a killed cell) and `measure` (profile
  what the strategy costs beyond its jobs) are optional.

### Columns and measurements

fugue times the group, monitors the device and builds both rows; a strategy
adds to them, it does not redo them.

- **Group column known while running** (a scheduler, a count):
  `run.record(col=value)`, declared in `records`.
- **Group column derived from the jobs' rows**: extend the standard row.

  ```python
  def aggregate(self, results, **group):
      row = super().aggregate(results, **group)
      row["slowest_epoch_s"] = max(r["epoch_slowest_s"] for r in results)
      return row
  ```
- **How the group's steady VRAM combines**: `group_vram(per_job, units)`, a
  classmethod; the largest job by default (one process trains them all),
  the sum of the `units` largest for a process per job (`mp`, `ray`).
- **Per-job measurement**: a `Callback` the trainer is given. It answers the
  events it needs — `on_train_begin` and `on_train_end` once,
  `on_epoch_begin` and `on_epoch_end` around each epoch — and returns its
  columns from `fields()`, declared in `records_job`. The trainer sends the
  events; fugue's clock and memory window pause around a callback's events, so
  whatever a callback does stays out of the measured time.

  ```python
  from time import perf_counter
  from fugue.api import Callback, Trainer

  class EpochTimes(Callback):
      def on_train_begin(self, trainer, state):  self.times = []
      def on_epoch_begin(self, trainer, state, epoch):  self.t0 = perf_counter()
      def on_epoch_end(self, trainer, state, epoch):
          self.times.append(perf_counter() - self.t0)
      def on_train_end(self, trainer, state):
          self.slowest, self.fastest = max(self.times), min(self.times)
      def fields(self):
          return {"epoch_slowest_s": self.slowest, "epoch_fastest_s": self.fastest}

  class MyTrainer(Trainer):
      def __init__(self, opts=None, callbacks=()):
          super().__init__(opts, [EpochTimes(), *callbacks])
  ```

## Workload types, splits, tasks, optimizers

```python
from fugue.api import (OptimizerSpec, TaskSpec, WorkloadStrategy, register_optimizer,
                       register_split, register_task, register_workload)

@register_workload("my_sweep")          # the value of an experiment's `type`
class MySweep(WorkloadStrategy):
    required_keys = ("my_values",)      # fugue validate checks them
    records = ("my_axis",)              # per-job column

    def generate_jobs(self, exp_id, **kwargs):
        cfg = self.config(exp_id)
        return [self._make_job(..., extra={"my_axis": v}) for v in cfg["my_values"]]

@register_split("temporal")             # SplitSpec.kind; train_frac applies on top
def temporal(dataset, spec): ...        # -> Split(train, val)

register_task(TaskSpec(slug="my_task", criterion=MyLoss,
                       prepare=lambda out, y: (out, y),
                       evaluate=lambda model, loader, device: {"loss": ..., "acc": ...}))

register_optimizer(OptimizerSpec(
    slug="lion",
    build=lambda params, lr, **kw: Lion(params, lr=lr, **kw),   # per job
))
```

`unified_model` trains K stacked models and keeps the stacked form of each
optimizer in a registry of its own: without an entry in
`UnifiedModel.stacked_optimizers` (`fugue.strategies.catalog`) it refuses that
optimizer by name; same for a task with no vectorised kernel.

## A complete example

The repository's `examples/plugin.py` (needs a clone) registers a model, a
synthetic dataset, a workload and a strategy, and runs on CPU:

```bash
FUGUE_PLUGINS=examples/plugin.py FUGUE_EXPERIMENTS_DIR=examples \
    fugue run --exp X01 --exec threads seq --no-save-results
```

To smoke-test a plugin without a GPU, run ad hoc with `--epochs 1
--no-save-results`; the numbers mean nothing on CPU, the wiring does.
