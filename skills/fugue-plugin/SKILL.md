---
name: fugue-plugin
description: Extend fugue from outside the package with a plugin — register models, datasets, experiments, workload types, tasks, optimizers, splits or a whole new concurrency strategy through `fugue.api`. Use when the user wants to benchmark their own model or dataset with fugue, define experiments, write an `experiments.json` (`~/.local/share/fugue/` when pip-installed, `registry/` in a clone, or `$FUGUE_EXPERIMENTS_DIR`), add a strategy (Strategy + Dispatcher + Trainer), or load code with FUGUE_PLUGINS or the `fugue.plugins` entry point.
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

A strategy is a declaration plus two roles. The **Dispatcher** runs in the
launching process and spreads a group's jobs; the **Trainer** trains them and
inherits every step of the common path (`load_data`, `build_models`, `compile`,
`build_loaders`, `build_optimizer`, `train_epoch`, `evaluate`).

A trainer trains a `Unit`: the jobs one step loop trains together, with their
seeds. Built-in strategies hand it units of one job (`Unit.of(job, seed)`),
except `unified_model`, whose units are buckets of K stacked models. Every step
takes the unit, or the state `setup` built for it, and `run(unit)` returns one
row per job.

```python
import time
from fugue.api import (Dispatcher, Flag, RunOptions, Strategy, Trainer, Unit,
                       UnitOptions, register_strategy)

class MyTrainer(Trainer):
    reasons = {"evaluate": "prints what it scores"}   # required per override

    def evaluate(self, state, loader):                 # same signature as the base step
        metrics = super().evaluate(state, loader)      # one entry per job of the unit
        print(metrics)
        return metrics

class MyDispatcher(Dispatcher):
    def __init__(self, *, features=None, **kw):        # declared features arrive here
        super().__init__(**kw)
        self.features = features or Mine.effective(RunOptions())

    def dispatch(self, jobs, gpu_index, seed, *, workload=None):
        layout = self.plan(jobs, self.budget(gpu_index))   # honours --max-parallel/--num-workers
        opts = UnitOptions(gpu_index=gpu_index, num_workers=layout.workers)
        t0 = time.perf_counter()
        results = [row for i, job in enumerate(jobs)
                   for row in MyTrainer(opts).run(Unit.of(job, seed + i))]
        return results, self.finish(jobs, results, T_group=time.perf_counter() - t0,
                                    units=layout.units, workers=layout.workers,
                                    features=self.features.csv())

@register_strategy
class Mine(Strategy):
    slug = "mine"                  # --exec value and `executor` column: a data key, never rename
    label = "Mine"
    dispatcher = MyDispatcher      # or "my_lab.mine:MyDispatcher", resolved on use
    trainer = MyTrainer
    records = ("features",)        # group columns; records_job adds per-job ones
    features = (Flag("fast", "fast path", help="what --features fast:1 turns on"),)
```

- A trainer that overrides a step without a reason in `reasons` (or explains a
  step it does not override) is refused when loaded.
- A strategy that declares `features` gets the run's switches as the
  dispatcher's `features=` keyword argument; read one with
  `self.features.enabled("fast")`, and pass `features.csv()` to `finish` to
  fill the `features` column. `--features` with an undeclared key is rejected
  before anything runs. `examples/plugin.py` shows the whole path.
- `process_per_job`, `teardown` (release the GPU after a killed cell) and
  `measure` (profile what the strategy costs beyond its jobs) are optional.
- Where the group's clock starts is yours to decide: it is a measurement
  boundary. The training clock inside each unit is the trainer's, the same for
  every strategy.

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
    build_stacked=build_stacked_lion,   # optional: over K stacked models (unified_model)
))
```

Without `build_stacked`, `unified_model` refuses that optimizer by name; same
for a task with no vectorised kernel.

## A complete example

The repository's `examples/plugin.py` (needs a clone) registers a model, a
synthetic dataset, a workload and a strategy, and runs on CPU:

```bash
FUGUE_PLUGINS=examples/plugin.py FUGUE_EXPERIMENTS_DIR=examples \
    fugue run --exp X01 --exec threads seq --no-save-results
```

To smoke-test a plugin without a GPU, run ad hoc with `--epochs 1
--no-save-results`; the numbers mean nothing on CPU, the wiring does.
