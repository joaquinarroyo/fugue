---
name: edit-experiment
description: How to add, modify, or extend experiments in the Tesina benchmark project. Use this skill when adding a new experiment to experiments.json, updating VRAM/RAM profiles in ram_profiles.json, changing batch size or epochs, adding a new model or dataset, adding a new workload type, or implementing a new executor strategy.
---

# Editing Experiments & Extending the Framework

## Adding or Modifying an Experiment

The 17 that ship are defined in `helpers/experiments.py` (`BUILTIN`); your own go in `registry/experiments.json`, which is merged over them. Either way an entry is keyed by ID (e.g., `"E16"`) and has the same shape.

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
| `dataset` | `mnist`, `cifar10`, `cifar100`, `flowers102`, `cal_housing` | Loaded by `helpers/registries.py` |
| `model` | `mlp`, `simplecnn`, `mobilenet_v3_small`, `resnet18`, `resnet50` | |
| `type` | `ensemble`, `cv`, `hpo` | Determines workload generator |
| `size` | `small`, `medium`, `large` | Based on VRAM per job (see below) |
| `amp` | `true` / `false` | Automatic Mixed Precision |

### Size classification rules

| Size | Models | Approx. VRAM/job |
|------|--------|-----------------|
| `small` | MLP, SimpleCNN, MobileNetV3Small | < ~500 MB |
| `medium` | ResNet18 | ~2 GB |
| `large` | ResNet50 | ~5 GB |

### Workload-specific fields

**Ensemble** (`type: "ensemble"`):
```json
{ "committee_size": 3 }
```

**Cross-Validation** (`type: "cv"`):
```json
{ "k_folds": 5 }
```

**HPO** (`type: "hpo"`):
```json
{
  "hpo_grid": {
    "lr": [0.001, 0.01, 0.1],
    "optimizer": ["sgd", "adam"]
  }
}
```
The grid is expanded as a Cartesian product — 3×2 = 6 jobs in this example.

## Updating VRAM/RAM Profiles

`registry/ram_profiles.json` stores empirical measurements for concurrency estimation. Keys are `"{model}__{dataset}"`.

```json
{
  "resnet18__cifar10": {"vram_mb": 229, "ram_mb": 1008},
  "resnet50__cifar100": {"vram_mb": 446, "ram_mb": 241}
}
```

To add a new profile: run the model once with `seq` executor, note the `vram_peak_mb` from `runs/master_individual.csv`, and add the entry. If no profile exists, `helpers/registries.py` falls back to an estimate.

## Adding a New Model

1. Define the `nn.Module` in `helpers/registries.py` (or import it).
2. Register it in the `get_model()` function, returning a `ModelSpec` with `vram_mb` and `ram_mb`.
3. Add empirical profiles to `registry/ram_profiles.json` for each dataset it will use.
4. Add experiment entries — to `helpers/experiments.py` if they ship with the tool, or to your own `registry/experiments.json`, which is merged over the built-ins.

## Adding a New Dataset

1. Add loading logic in `get_dataset()` in `helpers/registries.py`.
2. Return `(train_ds, test_ds, n_classes, in_shape)`.
3. Place data files under `data/` (or use torchvision download).

## Adding a New Executor

The framework uses the Strategy pattern. To add a new executor:

1. Create a class in `experiments/executors.py` implementing the executor interface (see `SequentialExecutor` as reference):
   - `run(jobs: list[JobSpec], monitor: GPUMonitor, ...) -> list[dict]`

2. Register it in `experiments/cli.py` — add the key to the executor selection block.

3. The executor receives a list of `JobSpec` objects and is responsible for:
   - Deciding how many jobs to run in parallel (use `estimate_max_parallel()` from `helpers/hardware.py`)
   - Calling `train_one()` for each job
   - Returning result dicts for `ArtifactManager` to persist

## Adding a New Workload Type

1. Create a class in `experiments/workloads.py` implementing the workload interface (see `EnsembleWorkload`):
   - `generate(exp_config: dict) -> list[JobSpec]`

2. Register in `experiments/cli.py`.

3. Add any new experiment-level fields to the entries that use this workload, and declare them in the workload's `required_keys` so `fugue validate` checks for them.

## Checklist When Adding an Experiment

- [ ] Entry added (built-in or your own file) with correct `type`, `size`, and workload-specific fields
- [ ] `registry/ram_profiles.json` has a profile for the `(model, dataset)` pair
- [ ] `size` field is correct (check VRAM against classification table)
- [ ] Tested with `run_sanity_check.sh` or a 1-epoch manual run before committing
