---
name: edit-experiment
description: How to add, modify, or extend experiments in fugue. Use this skill when adding a new experiment (a plugin's register_experiment or registry/experiments.json), updating VRAM/RAM profiles in ram_profiles.json, changing batch size or epochs, adding a new model or dataset, adding a new workload type, or implementing a new strategy (Strategy + Dispatcher + Trainer).
---

# Editing Experiments & Extending the Framework

Everything below is registered from **outside** the package, through
`fugue.api`, in a plugin: a module named in `$FUGUE_PLUGINS` (dotted module or
`.py` file) or declared under the `fugue.plugins` entry point. The core ships
only the standard set (models `mlp`, `simplecnn`, `resnet18`, `resnet50`;
datasets `mnist`, `cifar10`, `cifar100`) and three demo experiments
(`demo-ensemble`, `demo-cv`, `demo-hpo`). The thesis's E01–E17 and their models
and datasets are the `fugue_thesis` plugin in the thesis repo. A name already
registered, built-in included, raises.

## Adding or Modifying an Experiment

Two places, same shape: a plugin calls `register_experiment(exp_id, config)`,
or you write the entry in `registry/experiments.json` (merged over what is
registered). Ids are taken exactly as written; ranges (`a:b`) follow
`fugue list` order.

### Common fields (all experiments)

```json
{
  "dataset": "cifar10",
  "model": "resnet18",
  "type": "ensemble",
  "batch_size": 128,
  "epochs": 10,
  "lr": 0.01,
  "optimizer": "sgd",
  "optimizer_kwargs": {"momentum": 0.9},
  "amp": true,
  "record": {"size": "medium"}
}
```

| Field | Values | Notes |
|-------|--------|-------|
| `dataset` | any registered dataset | `fugue validate` lists the registered ones when a name is unknown |
| `model` | any registered model | Same |
| `type` | `ensemble`, `cv`, `hpo`, `multi_model`, or a plugin's workload | Determines the job generator |
| `amp` | `true` / `false` | Automatic Mixed Precision |
| `record` | mapping | Optional: extra columns copied into the group row after `mode` (the thesis records `size`). Not part of `config_id` |

### Workload-specific fields

**Ensemble** (`type: "ensemble"`): `{ "committee_size": 3 }`

**Cross-Validation** (`type: "cv"`): `{ "folds": 5 }`

**HPO** (`type: "hpo"`):
```json
{
  "search_space": {"lr": [0.001, 0.01, 0.1], "optimizer": ["sgd", "adam"]},
  "holdout": 0.2
}
```
The grid is a Cartesian product — 3×2 = 6 trials. `holdout` (default 0.2) is
the validation fraction each trial holds out.

**Multi-model** (`type: "multi_model"`): no top-level `model`/`dataset`; a
`models` list, one entry per job, each with its own hyperparameters:
```json
{"models": [{"name": "simplecnn", "dataset": "mnist", "batch_size": 256, "epochs": 20, "lr": 0.01}]}
```
Every entry needs `name`, `dataset`, `batch_size`, `epochs` and `lr`; an unknown
key (e.g. the old `priority`) is a validation error.

## Updating VRAM/RAM Profiles

`registry/ram_profiles.json` stores measurements for concurrency estimation,
nested by GPU slug (`nvidia-t4`, `nvidia-l4`, … — `src/fugue/helpers/gpu.py`) and then by
`"{model}__{dataset}"` (lower-cased, `Registries.pair_key`). A card with no
bucket of its own gets an empty one — it never borrows another card's numbers.

Run `fugue profile` on that GPU to write it (see the `profile-ram` skill). With
no complete profile, `Dispatcher.plan()` (`src/fugue/strategies/base.py`)
launches all K units at once with a warning naming the missing fields —
`--max-parallel N` is the manual cap.

## Adding a New Model or Dataset

```python
from fugue.api import Download, DatasetBundle, register_dataset, register_model

@register_model("my_net")
def build_my_net(n_classes, in_shape):     # -> bare nn.Module
    ...

@register_dataset("my_data", downloads=(Download("my_data.tgz", "<md5>", ("https://mirror/a",)),))
def load_my_data(root, download):          # -> DatasetBundle(train, test, n_classes, in_shape)
    ...
```

With `download=False` a loader must not hit the network and must raise naming
the path it expected. `downloads` is optional: what `fugue prefetch` fetches
(mirrors in order, kept only if the MD5 matches). Then profile the new pairs
(`fugue profile --filter my_net__my_data`) and add experiments.

## Adding a New Strategy

A strategy is a declaration plus two roles, all through `fugue.api`
(`examples/plugin.py` is a complete one):

1. **`Dispatcher`** (launching process): `dispatch(self, jobs, gpu_index, seed, *, workload=None) -> (results, group_row)`. Size the group with `layout = self.plan(jobs, self.budget(gpu_index))` (honours `--max-parallel` / `--num-workers`), run the jobs, and return `self.finish(jobs, results, T_group=..., units=layout.units, workers=layout.workers, **own_columns)`. Override `aggregate()` only if the jobs combine differently.
2. **`Trainer`** (training process): inherits `load_data`, `build_models`, `compile`, `build_loaders`, `build_optimizer`, `train_epoch`, `evaluate`. Override a step only with its reason in `reasons = {"step": "why"}` — `Strategy.load_trainer()` refuses otherwise. A child process reaches it with `run_unit(slug, Unit(job, seed), UnitOptions(...))` (`src/fugue/training/worker.py`).
3. **`Strategy`** under `@register_strategy`: `slug` (the `executor` column, a data key), `label`, `dispatcher`, `trainer` (objects or `"module:attr"`), `process_per_job`, `records` / `records_job` (its own columns), `features` (`Flag`s, read with `features.enabled(key)`, asked for with `--features key:0`), optional `teardown` / `measure`. Nothing in `src/fugue/core/cli.py` is edited.

## Adding a New Workload Type

```python
from fugue.api import WorkloadStrategy, register_workload

@register_workload("my_sweep")
class MySweep(WorkloadStrategy):
    required_keys = ("my_axis_values",)    # fugue validate checks them
    records = ("my_axis",)                 # a per-job column

    def generate_jobs(self, exp_id, **kwargs):
        cfg = self.config(exp_id)
        return [self._make_job(..., extra={"my_axis": v}) for v in cfg["my_axis_values"]]
```

The slug is the `type` value experiments declare.

## Checklist When Adding an Experiment

- [ ] Entry registered (plugin or `registry/experiments.json`) with the right `type` and workload fields
- [ ] `registry/ram_profiles.json` has the `(model, dataset)` pair under the slug of the GPU it will run on, or you accept that every unit launches at once
- [ ] `fugue validate` passes — models, datasets, profiles, workload-required keys
- [ ] Actually run before committing: `fugue run --exp <id> --exec seq`, or a cheap ad-hoc equivalent (`fugue run --model M --dataset D --epochs 1`) — `--epochs` only applies to ad-hoc runs, a registered entry takes its own
