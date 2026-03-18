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
| `experiments/cli.py` | CLI parsing, `ExperimentRunner` orchestration |
| `experiments/executors.py` | `SequentialExecutor`, `MPSExecutor`, `RayExecutor` |
| `experiments/workloads.py` | `EnsembleWorkload`, `CVWorkload`, `HPOWorkload` |
| `helpers/training.py` | `JobSpec`, `train_one()` — the actual training loop |
| `helpers/artifacts.py` | CSV/JSON persistence (`ArtifactManager`) |
| `helpers/hardware.py` | `GPUMonitor`, `estimate_max_parallel()` |
| `helpers/registries.py` | `ModelSpec`, model/dataset factory |
| `helpers/splitting.py` | `SplitSpec`, `make_split()` |
| `helpers/mps.py` | `MPSManager` (start/stop CUDA MPS daemon) |
| `helpers/utils.py` | Seeds, timestamps, `mkdir`, misc |
| `plots/plotter.py` | All visualization — reads master CSVs |
| `registry/experiments.json` | Experiment definitions (E01–E15) |

**Rule of thumb**: if logic touches GPU hardware → `helpers/hardware.py`; if it transforms training data splits → `helpers/splitting.py`; if it defines what to train → `registry/` or `workloads.py`.

## Formatting

This project uses **black** (line length 88) and **isort**:

```bash
black experiments/ helpers/ plots/ registry/
isort experiments/ helpers/ plots/ registry/
```

Run both before committing. Black is non-negotiable — don't manually reformat.

## Common Refactors

### Extracting a helper function

Keep side-effect-free utilities in `helpers/utils.py`. If a function touches one specific domain (e.g., hardware), put it in the matching `helpers/` module.

### Adding a new Executor

1. Subclass `ExecutionStrategy` in `experiments/executors.py`
2. Implement `execute()` with the standard signature
3. Register it in `experiments/cli.py` (the `--executor` choices list)
4. Add a shell script in `scripts/` if it needs special env setup (like MPS)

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
