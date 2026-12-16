---
name: edit-experiment
description: How to add, modify, or extend experiments in the Tesina benchmark project. Use this skill when adding a new experiment to experiments.json, updating VRAM/RAM profiles in ram_profiles.json, changing batch size or epochs, adding a new model or dataset, adding a new workload type, or implementing a new executor strategy.
---

# Editing Experiments & Extending the Framework

## Adding or Modifying an Experiment

The 17 that ship are defined in `src/fugue/helpers/experiments.py` (`BUILTIN`); your own go in `registry/experiments.json`, which is merged over them. Either way an entry is keyed by ID (e.g., `"E16"`) and has the same shape.

### Common fields (all experiments)

```json
{
  "dataset": "cifar10",
  "model": "resnet18",
  "type": "ensemble",
  "size": "medium",
  "batch_size": 128,
  "epochs": 10,
  "lr": 0.01,
  "optimizer": "sgd",
  "optimizer_kwargs": {"momentum": 0.9},
  "amp": true
}
```

| Field | Values | Notes |
|-------|--------|-------|
| `dataset` | `mnist`, `cifar10`, `cifar100`, `flowers102`, `cal_housing`, `wikitext`, `sst2`, `imagenette` | Registered in `src/fugue/helpers/datasets.py` |
| `model` | `mlp`, `simplecnn`, `lenet`, `mobilenet_v3_small`, `resnet18`, `resnet50`, `transformer`, `xlm_roberta`, `vgg16_cbam` | Registered in `src/fugue/helpers/models.py` |
| `type` | `ensemble`, `cv`, `hpo`, `multi_model` | Determines workload generator |
| `size` | `small`, `medium`, `large`, `mixed` | Based on VRAM per job (see below); `mixed` is for `multi_model` |
| `amp` | `true` / `false` | Automatic Mixed Precision |

### Size classification rules

| Size | Models | Approx. VRAM/job |
|------|--------|-----------------|
| `small` | MLP, SimpleCNN, MobileNetV3Small | < ~500 MB |
| `medium` | ResNet18 | ~2 GB |
| `large` | ResNet50 | ~5 GB |
| `mixed` | heterogeneous groups (E16/E17) | varies per entry — no single figure |

### Workload-specific fields

**Ensemble** (`type: "ensemble"`):
```json
{ "committee_size": 3 }
```

**Cross-Validation** (`type: "cv"`):
```json
{ "folds": 5 }
```

**HPO** (`type: "hpo"`):
```json
{
  "search_space": {
    "lr": [0.001, 0.01, 0.1],
    "optimizer": ["sgd", "adam"]
  }
}
```
The grid is expanded as a Cartesian product — 3×2 = 6 jobs in this example.

**Multi-model** (`type: "multi_model"`, E16/E17): no top-level `model`/`dataset`;
a `models` list instead, one entry per job, each with its own hyperparameters.
```json
{
  "models": [
    {"name": "lenet", "dataset": "mnist", "batch_size": 256, "epochs": 20, "lr": 0.01}
  ]
}
```
Every entry needs `name`, `dataset`, `batch_size`, `epochs` and `lr` — that is
what `MultiModelWorkload.validate()` checks.

## Updating VRAM/RAM Profiles

`registry/ram_profiles.json` stores empirical measurements for concurrency estimation. It is nested two levels deep: the GPU slug first (`nvidia-t4`, `nvidia-l4`, … — see `HardwareInfo.get_gpu_key()`), then `"{model}__{dataset}"`.

```json
{
  "nvidia-t4": {
    "resnet18__cifar10": {"vram_mb": 229, "ram_mb": 1333},
    "resnet50__cifar100": {"vram_mb": 446, "ram_mb": 1271}
  },
  "nvidia-l4": {
    "lenet__mnist": {"vram_mb": 30, "ram_mb": 1100}
  }
}
```

`Registries.PROFILES` resolves the active GPU's bucket first and only then the pair (`src/fugue/helpers/registries.py`), so an entry written at the top level never resolves. A card with no bucket of its own gets an empty one — it never borrows another card's numbers.

To add a new profile, run `fugue profile` on that GPU (see the `profile-ram` skill). If no profile exists there is no fallback estimate: `Dispatcher._resolve_layout` (`src/fugue/strategies/base.py`) prints a warning and launches all K jobs at once, which either fits or OOMs — `--max-parallel N` is the manual cap.

## Adding a New Model

1. Define the `nn.Module` in `src/fugue/helpers/models.py` (or import it).
2. Register a factory with `@register_model("slug")` in the same file: it takes `(n_classes, in_shape)` and returns the bare module. `Registries.get_model()` is a lookup over that registry, not a place to edit — it pairs the module with whatever profile exists into a `ModelSpec`.
3. Add empirical profiles to `registry/ram_profiles.json` (under the GPU slug) for each dataset it will use.
4. Add experiment entries — to `src/fugue/helpers/experiments.py` if they ship with the tool, or to your own `registry/experiments.json`, which is merged over the built-ins.

## Adding a New Dataset

1. Add a loader in `src/fugue/helpers/datasets.py` decorated with `@register_dataset("slug")`. It takes `(root, download)`; with `download=False` it must not hit the network and must raise naming the path it expected.
2. Return a `DatasetBundle(train, test, n_classes, in_shape)` (a `NamedTuple`, so it still unpacks as the old 4-tuple).
3. Place data files under `data/` (or use torchvision download).

## Adding a New Executor

The framework uses the Strategy pattern. To add a new executor:

1. Create a file in `src/fugue/strategies/` — one per executor (see `src/fugue/strategies/sequential.py` as reference) — with a class subclassing `Dispatcher` from `src/fugue/strategies/base.py`:
   - `dispatch(self, jobs: list[JobSpec], gpu_index: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]`
   - `max_parallel` and `num_workers` are constructor arguments, not `dispatch()` parameters.
   - Beside it, a `Trainer` subclass (`src/fugue/training/trainer.py`) overriding only the steps this strategy trains differently; most override none.

2. Register it, naming both `dispatcher` and `trainer`, with a `Strategy` subclass under `@register_strategy` in `src/fugue/strategies/catalog.py`. That single declaration is what feeds the `--exec` choices and the runner — `src/fugue/core/cli.py` has no selection block to edit. (The four built-ins are registered by import path at the bottom of `registry.py` so that reading the table costs no torch import.)

3. The executor receives a list of `JobSpec` objects and is responsible for:
   - Deciding how many jobs to run in parallel (call `self._resolve_layout()`, which wraps `optimize_cluster_layout()` / `estimate_max_parallel()` from `src/fugue/helpers/hardware.py` and honours the CLI overrides)
   - Handing each job to its trainer (`run_unit(self.slug, Unit(job, seed), opts)` from `src/fugue/training/worker.py`)
   - Returning `(results, group_metrics)` for `ArtifactManager` to persist

## Adding a New Workload Type

1. Create a class in `src/fugue/core/workloads.py` subclassing `WorkloadStrategy` (see `EnsembleWorkload`):
   - `generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]` — it reads the config itself from `Registries.RUNS[exp_id]`

2. Register it with `@register_workload("slug")` in the same file. The slug is the `type` value experiments declare; nothing in `src/fugue/core/cli.py` needs editing.

3. Add any new experiment-level fields to the entries that use this workload, and declare them in the workload's `required_keys` so `fugue validate` checks for them.

## Checklist When Adding an Experiment

- [ ] Entry added (built-in or your own file) with correct `type`, `size`, and workload-specific fields
- [ ] `registry/ram_profiles.json` has a profile for the `(model, dataset)` pair, under the slug of the GPU it will run on
- [ ] `size` field is correct (check VRAM against classification table)
- [ ] `fugue validate` passes — it checks every experiment resolves: models, datasets, profiles, workload-required keys
- [ ] Actually run before committing: `fugue run --exp EXX --exec seq`, or a cheap ad-hoc equivalent (`fugue run --model M --dataset D --epochs 1`) — `--epochs` only applies to ad-hoc runs, a registered entry takes its own
