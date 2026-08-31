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

class ExecutionStrategy(ABC):
    def __init__(
        self,
        *,
        max_parallel: int | None = None,
        num_workers: int | None = None,
    ) -> None:
        ...

    @abstractmethod
    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        ...
```

The CLI overrides (`max_parallel`, `num_workers`) are constructor arguments, not `execute()` parameters — the base class resolves them against the profile in `_resolve_layout()`.

Concrete classes live one per file under `src/fugue/core/executors/`. Each must implement `execute()` and return `(results_list, group_metrics_dict)`.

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
| `src/fugue/core/cli.py` | CLI parsing, `ExperimentRunner` orchestration |
| `src/fugue/core/executors/` | `SequentialExecutor`, `MPSExecutor` (+`MPSManager`), `RayExecutor`, `UnifiedModelExecutor` |
| `src/fugue/core/workloads.py` | `EnsembleWorkload`, `CVWorkload`, `HPOWorkload`, `MultiModelWorkload` |
| `src/fugue/core/executors/unified.py` | `MultiModel` + the unified trainer |
| `src/fugue/helpers/stacked_optim.py` | Optimizers over stacked params, per-sub-model hyperparameters |
| `src/fugue/helpers/training.py` | `JobSpec`, `train_one()` — the actual training loop |
| `src/fugue/helpers/artifacts.py` | CSV persistence (`ArtifactManager`) |
| `src/fugue/helpers/hardware.py` | `GPUMonitor`, `estimate_max_parallel()` |
| `src/fugue/helpers/registries.py` | `ModelSpec` + `Registries` (experiments, profiles, lookups) |
| `src/fugue/helpers/extensions.py` | `@register_model` / `@register_dataset`, external plugin loading |
| `src/fugue/helpers/models.py` | Architectures and their registrations |
| `src/fugue/helpers/datasets.py` | Dataset loaders and their registrations |
| `src/fugue/helpers/paths.py` | data/runs/registry/figs dirs, all env-overridable |
| `src/fugue/helpers/splitting.py` | `SplitSpec`, `make_split()` |
| `src/fugue/helpers/utils.py` | Seeds, timestamps, `mkdir`, misc |
| `src/fugue/figs/plotter.py` | All visualization — reads master CSVs |
| `src/fugue/helpers/experiments.py` | The built-in experiment catalogue (E01–E17) |

**Rule of thumb**: if logic touches GPU hardware → `src/fugue/helpers/hardware.py`; if it transforms training data splits → `src/fugue/helpers/splitting.py`; if it defines what to train → `registry/` or `workloads.py`.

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

1. Subclass `ExecutionStrategy` in a new module under `src/fugue/core/executors/` (one file per executor)
2. Implement `execute()` with the standard signature
3. Declare it in the executor registry with `@register_executor("slug", label=..., color=...)` from `src/fugue/core/executors/registry.py` — slug, label, colour and capabilities. That one declaration feeds the `--exec` choices, the runner, the figure colours and the table legends; there is no second place to edit and no choices list to extend. The slug is also the value written to the `executor` column of the master CSVs, so renaming one orphans every run already recorded under the old name.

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
