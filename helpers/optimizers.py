"""The optimizer registry: one name, two implementations.

An optimizer is built twice in this project, and the two builds are genuinely
different code: the per-job executors ask torch for a plain optimizer over one
model's parameters, and the unified model builds a *stacked* one that carries a
per-sub-model learning rate over K models' parameters at once (see
``core.executors.unified.stacked_optim``).

Both used to be a ``match`` on the same three names in two files. Nothing tied
them together, so adding a fourth optimizer to one and forgetting the other did
not fail: the unified model raised on the name while seq/MPS/Ray ran happily,
and the two halves of a comparison stopped being the same experiment.

Registering both under one slug is what makes that impossible to get half-right:
a spec with no stacked builder is refused by the unified executor, by name,
instead of falling through.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch.optim as optim


@dataclass(frozen=True)
class OptimizerSpec:
    """How to build one optimizer, for one model or for K stacked ones."""

    slug: str
    #: ``(params, lr, **kwargs) -> Optimizer`` — the per-job path.
    build: Callable[..., optim.Optimizer]
    #: ``"module:function"`` building the stacked form, resolved on first use.
    #: Empty when this optimizer has no vectorised implementation, which the
    #: unified executor reports by name instead of guessing one.
    stacked_target: str = ""

    def stacked_builder(self) -> Callable[..., Any]:
        if not self.stacked_target:
            raise ValueError(
                f"optimizer {self.slug!r} has no stacked implementation, so the "
                f"unified model cannot train K sub-models with it. Use another "
                f"executor, or register one (see helpers/optimizers.py)."
            )
        module_name, _, attribute = self.stacked_target.partition(":")
        return getattr(importlib.import_module(module_name), attribute)


_OPTIMIZERS: dict[str, OptimizerSpec] = {}


def register_optimizer(spec: OptimizerSpec) -> OptimizerSpec:
    if spec.slug in _OPTIMIZERS:
        raise ValueError(f"optimizer {spec.slug!r} is already registered")
    _OPTIMIZERS[spec.slug] = spec
    return spec


def get_optimizer(slug: str) -> OptimizerSpec:
    key = slug.lower()
    if key not in _OPTIMIZERS:
        known = ", ".join(optimizer_slugs())
        raise ValueError(f"unknown optimizer {slug!r}. Registered: {known}")
    return _OPTIMIZERS[key]


def optimizer_slugs() -> list[str]:
    return list(_OPTIMIZERS)


def build_optimizer(slug: str, params, lr: float, **kwargs) -> optim.Optimizer:
    """The per-job optimizer: one model, one learning rate."""
    return get_optimizer(slug).build(params, lr=lr, **kwargs)


register_optimizer(
    OptimizerSpec(
        slug="sgd",
        build=lambda params, lr, **kw: optim.SGD(params, lr=lr, **kw),
        stacked_target="core.executors.unified.executor:build_stacked_sgd",
    )
)
register_optimizer(
    OptimizerSpec(
        slug="adam",
        build=lambda params, lr, **kw: optim.Adam(params, lr=lr, **kw),
        stacked_target="core.executors.unified.executor:build_stacked_adam",
    )
)
register_optimizer(
    OptimizerSpec(
        slug="adamw",
        build=lambda params, lr, **kw: optim.AdamW(params, lr=lr, **kw),
        stacked_target="core.executors.unified.executor:build_stacked_adam",
    )
)
