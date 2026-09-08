"""Execution strategies: the registry, and the four built-in executors.

Every name here is imported lazily. Reading the registry — which is what the
CLI does to list ``--exec`` choices, and what ``figs/`` does for labels and
colours — must not drag in torch, and importing one executor must not import
the other three (Ray in particular is expensive and optional).
"""

from __future__ import annotations

from fugue.core.executors.registry import (
    ExecutorSpec,
    baseline_slug,
    build_executor,
    declared_sweeps,
    default_scheduler,
    executor_colors,
    executor_labels,
    executor_markers,
    executor_slugs,
    executor_specs,
    feature_specs,
    get_executor,
    group_metric_slugs,
    parallel_slugs,
    pruning_schedulers,
    recorded_columns,
    recorded_job_columns,
    register_executor,
    register_spec,
    scheduled_slugs,
    scheduler_choices,
    slug_for,
    sweep_names,
)

_LAZY = {
    "ExecutionStrategy": "fugue.core.executors.base:ExecutionStrategy",
    "SequentialExecutor": "fugue.core.executors.seq:SequentialExecutor",
    "MPSExecutor": "fugue.core.executors.mps:MPSExecutor",
    "RayExecutor": "fugue.core.executors.ray:RayExecutor",
    "UnifiedModelExecutor": "fugue.core.executors.unified:UnifiedModelExecutor",
}


def __getattr__(name: str):
    import importlib

    if name in _LAZY:
        module_name, _, attribute = _LAZY[name].partition(":")
        return getattr(importlib.import_module(module_name), attribute)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ExecutionStrategy",
    "ExecutorSpec",
    "MPSExecutor",
    "RayExecutor",
    "SequentialExecutor",
    "UnifiedModelExecutor",
    "baseline_slug",
    "build_executor",
    "declared_sweeps",
    "default_scheduler",
    "executor_colors",
    "executor_labels",
    "executor_markers",
    "executor_slugs",
    "executor_specs",
    "feature_specs",
    "get_executor",
    "group_metric_slugs",
    "parallel_slugs",
    "pruning_schedulers",
    "recorded_columns",
    "recorded_job_columns",
    "register_executor",
    "register_spec",
    "scheduled_slugs",
    "scheduler_choices",
    "slug_for",
    "sweep_names",
]
