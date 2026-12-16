"""Execution strategies: the catalog, and the four built-in strategies.

Every name here is imported lazily. Reading the registry — which is what the
CLI does to list ``--exec`` choices — must not drag in torch, and importing one
executor must not import the other three (Ray in particular is expensive and
optional).
"""

from __future__ import annotations

from fugue.strategies.catalog import (
    STRATEGIES,
    Strategy,
    baseline_slug,
    build_executor,
    declared_sweeps,
    default_scheduler,
    feature_strategies,
    get_strategy,
    parallel_slugs,
    recorded_columns,
    recorded_job_columns,
    register_strategy,
    scheduler_choices,
    slug_for,
    strategy_slugs,
    sweep_names,
)

_LAZY = {
    "ExecutionStrategy": "fugue.strategies.base:ExecutionStrategy",
    "SequentialExecutor": "fugue.strategies.sequential:SequentialExecutor",
    "MPSExecutor": "fugue.strategies.mps:MPSExecutor",
    "RayExecutor": "fugue.strategies.ray:RayExecutor",
    "UnifiedModelExecutor": "fugue.strategies.unified_model:UnifiedModelExecutor",
}


def __getattr__(name: str):
    import importlib

    if name in _LAZY:
        module_name, _, attribute = _LAZY[name].partition(":")
        return getattr(importlib.import_module(module_name), attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ExecutionStrategy",
    "MPSExecutor",
    "RayExecutor",
    "STRATEGIES",
    "SequentialExecutor",
    "Strategy",
    "UnifiedModelExecutor",
    "baseline_slug",
    "build_executor",
    "declared_sweeps",
    "default_scheduler",
    "feature_strategies",
    "get_strategy",
    "parallel_slugs",
    "recorded_columns",
    "recorded_job_columns",
    "register_strategy",
    "scheduler_choices",
    "slug_for",
    "strategy_slugs",
    "sweep_names",
]
