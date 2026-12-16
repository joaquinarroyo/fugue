---
name: python-refactor
description: Refactor Python code in the Tesina project following its established patterns: Strategy pattern with ABC, frozen dataclasses, type hints, black/isort formatting, and module boundaries. Use this skill whenever the user wants to restructure code, extract a class, add type hints, split a module, apply the Strategy pattern, or clean up imports. Trigger for any "refactorizar", "reorganizar", "separar en clases", or requests to improve code structure.
---

# Python Refactor — Tesina Code Conventions

## Core Patterns

### Strategy Pattern (executors / workloads)

New executors and workloads always extend an ABC. Follow this template:

```python
from abc import ABC, abstractmethod
from typing import Any

class Dispatcher(ABC):
    def __init__(
        self,
        *,
        max_parallel: int | None = None,
        num_workers: int | None = None,
    ) -> None:
        ...

    @abstractmethod
    def dispatch(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        ...
```

The CLI overrides (`max_parallel`, `num_workers`) are constructor arguments, not `execute()` parameters — the base class resolves them against the profile in `_resolve_layout()`.

Concrete classes live one per file under `src/fugue/strategies/`. Each must implement `execute()` and return `(results_list, group_metrics_dict)`.

Workloads (`src/fugue/core/workloads.py`) follow the same ABC pattern — a `generate_jobs(exp_id, **kwargs)` method produces a `list[JobSpec]`, reading the config itself from `Registries.RUNS[exp_id]`.

### JobSpec — Frozen Dataclass

`JobSpec` is the transfer object between workloads and executors:

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class JobSpec:
    exp_id: str
    job_id: str
    dataset: str
    model: str
    # ... all config fields
```

Use `frozen=True` for any immutable config/spec dataclass. Never add mutable state to `JobSpec`.

### Type Hints

- Use `from __future__ import annotations` at the top of every module
- Prefer `X | Y` union syntax (Python 3.10+) over `Optional[X]`
- Use `list[T]`, `dict[K, V]`, `tuple[A, B]` (lowercase, not `List`/`Dict`)
- Return types are always explicit on public methods

```python
from __future__ import annotations

def estimate_max_parallel(
    jobs: list[JobSpec],
    gpu_vram_mb: float,
    safety_factor: float = 0.9,
) -> int:
    ...
```

## Module Responsibilities

| Module | Owns |
|--------|------|
| `src/fugue/core/cli.py` | `ExperimentRunner` orchestration |
| `src/fugue/core/options.py` | `OPTIONS`, `RunOptions`, `Flag`/`Features`, `validate_inputs()` |
| `src/fugue/strategies/catalog.py` | `Strategy` declarations + `STRATEGIES` (torch-free) |
| `src/fugue/strategies/` | One file per strategy, Dispatcher + Trainer: `sequential.py`, `mps.py` (+`MPSManager`), `ray.py`, `unified_model.py` |
| `src/fugue/core/workloads.py` | `EnsembleWorkload`, `CVWorkload`, `HPOWorkload`, `MultiModelWorkload` |
| `src/fugue/strategies/unified_model.py` | `MultiModel`, bucketing, `build_bucket_model`, `TEMPLATE_RULES`, `UnifiedModelTrainer` |
| `src/fugue/helpers/stacked_optim.py` | Optimizers over stacked params, per-sub-model hyperparameters |
| `src/fugue/training/trainer.py` | `JobSpec`, `Unit`, `Trainer` — the common training path, steps overridable with a reason |
| `src/fugue/training/callbacks.py` | Measurement window + GPU monitor / Tune callbacks |
| `src/fugue/training/worker.py` | `bootstrap()`, `run_unit()` |
| `src/fugue/helpers/artifacts.py` | CSV schema + `RunRecord` |
| `src/fugue/helpers/hardware.py` | NVML, `HardwareInfo`, `GPUMonitor` |
| `src/fugue/helpers/layout.py` | `Budget`, `Layout`, the concurrency estimator (torch-free) |
| `src/fugue/helpers/registry.py` | `Registry[T]`, external plugin loading |
| `src/fugue/helpers/registries.py` | `MODELS` / `DATASETS`, `@register_model` / `@register_dataset`, `Registries` (experiments, profiles, lookups) |
| `src/fugue/helpers/models.py` | Architectures and their registrations |
| `src/fugue/helpers/datasets.py` | Dataset loaders and their registrations |
| `src/fugue/helpers/paths.py` | data/runs/registry dirs, all env-overridable |
| `src/fugue/helpers/splitting.py` | `SplitSpec`, `make_split()` |
| `src/fugue/helpers/utils.py` | Seeds, timestamps, `mkdir`, misc |
| `src/fugue/helpers/experiments.py` | The demo experiments + `register_experiment` |
| `src/fugue/api.py` | What a plugin imports |

**Rule of thumb**: if logic touches GPU hardware → `src/fugue/helpers/hardware.py`; if it sizes a group → `src/fugue/helpers/layout.py`; if it transforms training data splits → `src/fugue/helpers/splitting.py`; if it defines what to train → `registry/` or `workloads.py`.

## Formatting

This project uses **ruff** for both linting and formatting (line length 88); it
replaced black + isort. Config in `pyproject.toml`, version pinned so the verdict
does not change with the calendar.

```bash
ruff check .          # lint
ruff format .         # format
mypy                  # types
pytest tests/ --cov   # tests, 40% coverage floor
```

Run them before committing — CI enforces the same four. The formatter is
non-negotiable: don't hand-reformat.

## Common Refactors

### Extracting a helper function

Keep side-effect-free utilities in `src/fugue/helpers/utils.py`. If a function touches one specific domain (e.g., hardware), put it in the matching `src/fugue/helpers/` module.

### Adding a new Executor

1. Subclass `Dispatcher` in a new module under `src/fugue/strategies/` (one file per executor)
2. Implement `execute()` with the standard signature
3. Declare it in the executor registry with a `Strategy` subclass under `@register_strategy` in `src/fugue/strategies/catalog.py` — slug, label and capabilities. That one declaration feeds the `--exec` choices and the runner; there is no second place to edit and no choices list to extend. The slug is also the value written to the `executor` column of the master CSVs, so renaming one orphans every run already recorded under the old name.

### Adding a new Workload

1. Subclass `WorkloadStrategy` in `src/fugue/core/workloads.py`
2. Implement `generate_jobs(exp_id, **kwargs) -> list[JobSpec]`, and declare `required_keys` so `fugue validate` checks the config
3. Register it with `@register_workload("slug")` in the same file — the slug *is* the `type` value experiment entries declare
4. Use that `type` in the experiment entries; `src/fugue/core/cli.py` has no dispatch to update

### Splitting a large function

Prefer small functions with clear names over comments. If you find yourself writing `# step 1`, `# step 2` in a function body, extract named helpers.

## Anti-patterns to Avoid

- `import *` — always explicit imports
- Mutable default arguments — use `None` + guard
- Bare `except:` — catch specific exceptions
- `print()` in library code — use `logging.getLogger(__name__)`
- Global state outside `registry/` — pass config through function arguments
