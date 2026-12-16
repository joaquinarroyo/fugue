"""Strategies: the catalog, and the four built-in ones (a dispatcher and a
trainer each).

Every name here is imported lazily. Reading the registry — which is what the
CLI does to list ``--exec`` choices — must not drag in torch, and importing one
strategy must not import the other three (Ray in particular is expensive and
optional).
"""

from __future__ import annotations

from fugue.strategies.catalog import (
    STRATEGIES,
    Strategy,
    baseline_slug,
    build_dispatcher,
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
    "Dispatcher": "fugue.strategies.base:Dispatcher",
    "SequentialDispatcher": "fugue.strategies.sequential:SequentialDispatcher",
    "MPSDispatcher": "fugue.strategies.mps:MPSDispatcher",
    "RayDispatcher": "fugue.strategies.ray:RayDispatcher",
    "UnifiedModelDispatcher": "fugue.strategies.unified_model:UnifiedModelDispatcher",
    "SequentialTrainer": "fugue.strategies.sequential:SequentialTrainer",
    "MPSTrainer": "fugue.strategies.mps:MPSTrainer",
    "RayTrainer": "fugue.strategies.ray:RayTrainer",
    "RayTuneTrainer": "fugue.strategies.ray:RayTuneTrainer",
    "UnifiedModelTrainer": "fugue.strategies.unified_model:UnifiedModelTrainer",
}


def __getattr__(name: str):
    import importlib

    if name in _LAZY:
        module_name, _, attribute = _LAZY[name].partition(":")
        return getattr(importlib.import_module(module_name), attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "Dispatcher",
    "MPSDispatcher",
    "MPSTrainer",
    "RayDispatcher",
    "RayTrainer",
    "RayTuneTrainer",
    "STRATEGIES",
    "SequentialDispatcher",
    "SequentialTrainer",
    "Strategy",
    "UnifiedModelDispatcher",
    "UnifiedModelTrainer",
    "baseline_slug",
    "build_dispatcher",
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
