---
name: fugue-plugin
description: Extend fugue from outside the package with a plugin — register models, datasets, experiments, workload types, tasks, optimizers, splits or a whole new concurrency strategy through `fugue.api`. Use when the user wants to benchmark their own model or dataset with fugue, define experiments, write `registry/experiments.json`, add a strategy (Strategy + Dispatcher + Trainer), or load code with FUGUE_PLUGINS or the `fugue.plugins` entry point.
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

```python
import time
from fugue.api import Dispatcher, Flag, Strategy, Trainer, Unit, UnitOptions, register_strategy

class MyTrainer(Trainer):
    reasons = {"build_loaders": "one loader shared by every job"}   # required per override

    def build_loaders(self, job, train_subset, val_subset, seed):
        ...

class MyDispatcher(Dispatcher):
    def dispatch(self, jobs, gpu_index, seed, *, workload=None):
        layout = self.plan(jobs, self.budget(gpu_index))   # honours --max-parallel/--num-workers
        t0 = time.perf_counter()
        results = [MyTrainer(UnitOptions(gpu_index, layout.workers)).run(Unit(job, seed + i))
                   for i, job in enumerate(jobs)]
        return results, self.finish(jobs, results, T_group=time.perf_counter() - t0,
                                    units=layout.units, workers=layout.workers,
                                    my_column="what only this strategy measured")

@register_strategy
class Mine(Strategy):
    slug = "mine"                  # --exec value and `executor` column: a data key, never rename
    label = "Mine"
    dispatcher = MyDispatcher      # or "my_lab.mine:MyDispatcher", resolved on use
    trainer = MyTrainer
    records = ("my_column",)       # group columns; records_job adds per-job ones
    features = (Flag("fast", "fast path", help="what --features fast:1 turns on"),)
```

- A trainer that overrides a step without a reason in `reasons` (or explains a
  step it does not override) is refused when loaded.
- A strategy that declares `features` gets the run's switches as the
  dispatcher's `features=` constructor argument; read one with
  `features.enabled("fast")`. `--features` with an undeclared key is rejected
  before anything runs. `examples/plugin.py` shows the whole path.
- `process_per_job`, `teardown` (release the GPU after a killed cell) and
  `measure` (profile what the strategy costs beyond its jobs) are optional.
- Where the clock starts is yours to decide: it is a measurement boundary.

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
