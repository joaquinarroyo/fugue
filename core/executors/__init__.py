"""Execution strategies package."""

from core.executors.base import ExecutionStrategy
from core.executors.mps import MPSExecutor
from core.executors.ray import RayExecutor
from core.executors.seq import SequentialExecutor

# UnifiedModelExecutor lives in core.unified_model (which imports ExecutionStrategy from
# this package). Expose it lazily via __getattr__ to avoid the circular import
# that an eager `from core.unified_model import UnifiedModelExecutor` would trigger.


def __getattr__(name: str):
    if name == "UnifiedModelExecutor":
        from core.unified_model import UnifiedModelExecutor

        return UnifiedModelExecutor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Backward-compat aliases for tests that import helpers directly
_vram_fits = ExecutionStrategy._vram_fits
_is_heterogeneous = ExecutionStrategy._is_heterogeneous
_mps_ram = ExecutionStrategy._mps_ram
_mps_ram_marginal = ExecutionStrategy._mps_ram_marginal
_ray_ram = ExecutionStrategy._ray_ram
_ray_ram_marginal = ExecutionStrategy._ray_ram_marginal

__all__ = [
    "ExecutionStrategy",
    "SequentialExecutor",
    "MPSExecutor",
    "RayExecutor",
    "UnifiedModelExecutor",
    "_vram_fits",
    "_is_heterogeneous",
    "_mps_ram",
    "_mps_ram_marginal",
    "_ray_ram",
    "_ray_ram_marginal",
]
