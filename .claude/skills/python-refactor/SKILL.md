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
    @abstractmethod
    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        num_workers: int | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        ...
```

Concrete classes live in `experiments/executors.py`. Each must implement `execute()` and return `(results_list, group_metrics_dict)`.

Workloads (`experiments/workloads.py`) follow the same ABC pattern — a `build_jobs()` method produces a `list[JobSpec]` from an experiment config dict.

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
| `core/cli.py` | CLI parsing, `ExperimentRunner` orchestration |
| `core/executors/` | `SequentialExecutor`, `MPSExecutor` (+`MPSManager`), `RayExecutor`, `UnifiedModelExecutor` |
| `core/workloads.py` | `EnsembleWorkload`, `CVWorkload`, `HPOWorkload`, `MultiModelWorkload` |
| `core/executors/unified.py` | `MultiModel` + the unified trainer |
| `helpers/stacked_optim.py` | Optimizers over stacked params, per-sub-model hyperparameters |
| `helpers/training.py` | `JobSpec`, `train_one()` — the actual training loop |
| `helpers/artifacts.py` | CSV persistence (`ArtifactManager`) |
| `helpers/hardware.py` | `GPUMonitor`, `estimate_max_parallel()` |
| `helpers/registries.py` | `ModelSpec` + `Registries` (experiments, profiles, lookups) |
| `helpers/extensions.py` | `@register_model` / `@register_dataset`, external plugin loading |
| `helpers/models.py` | Architectures and their registrations |
| `helpers/datasets.py` | Dataset loaders and their registrations |
| `helpers/paths.py` | data/runs/registry/figs dirs, all env-overridable |
| `helpers/splitting.py` | `SplitSpec`, `make_split()` |
| `helpers/utils.py` | Seeds, timestamps, `mkdir`, misc |
| `figs/plotter.py` | All visualization — reads master CSVs |
| `registry/experiments.json` | Experiment definitions (E01–E17) |

**Rule of thumb**: if logic touches GPU hardware → `helpers/hardware.py`; if it transforms training data splits → `helpers/splitting.py`; if it defines what to train → `registry/` or `workloads.py`.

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

Keep side-effect-free utilities in `helpers/utils.py`. If a function touches one specific domain (e.g., hardware), put it in the matching `helpers/` module.

### Adding a new Executor

1. Subclass `ExecutionStrategy` in `experiments/executors.py`
2. Implement `execute()` with the standard signature
3. Register it in `experiments/cli.py` (the `--executor` choices list)
4. Declare it in the executor registry (`core/executors/registry.py`) — slug, label, colour and capabilities; there is no scripts/ directory and no second place to edit

### Adding a new Workload

1. Subclass the workload ABC in `experiments/workloads.py`
2. Implement `build_jobs() -> list[JobSpec]`
3. Add a new `type` value to `registry/experiments.json` entries
4. Register the type in `experiments/cli.py` dispatch

### Splitting a large function

Prefer small functions with clear names over comments. If you find yourself writing `# step 1`, `# step 2` in a function body, extract named helpers.

## Anti-patterns to Avoid

- `import *` — always explicit imports
- Mutable default arguments — use `None` + guard
- Bare `except:` — catch specific exceptions
- `print()` in library code — use `logging.getLogger(__name__)`
- Global state outside `registry/` — pass config through function arguments
