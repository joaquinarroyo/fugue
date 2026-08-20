"""The unified-model executor: every job in one process, one CUDA context.

Its own package because it is the only executor that does not fit in one file:
the trainer, the stacked-parameter model and the optimizers over stacked
parameters are all specific to it, and none of them mean anything outside it.
The other three executors are a file each in the package above.
"""

from __future__ import annotations

from core.executors.unified.executor import (
    MultiModel,
    UnifiedModelExecutor,
    UnifiedModelFeatures,
    UnifiedTrainer,
)

__all__ = [
    "MultiModel",
    "UnifiedModelExecutor",
    "UnifiedModelFeatures",
    "UnifiedTrainer",
]
