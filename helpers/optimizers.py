"""The optimizer registry: one name, two implementations.

An optimizer is built twice in this project, and the two builds are genuinely
different code: the per-job executors ask torch for a plain optimizer over one
model's parameters, and the unified model builds a *stacked* one that carries a
per-sub-model learning rate over K models' parameters at once (see
``helpers.stacked_optim``).

Both used to be a ``match`` on the same three names in two files. Nothing tied
them together, so adding a fourth optimizer to one and forgetting the other did
not fail: the unified model raised on the name while seq/MPS/Ray ran happily,
and the two halves of a comparison stopped being the same experiment.

Registering both under one slug is what makes that impossible to get half-right:
a spec with no stacked builder is refused by the unified executor, by name,
instead of falling through.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.optim as optim

from helpers.stacked_optim import StackedAdam, StackedSGD, per_submodel_tensor


@dataclass(frozen=True)
class OptimizerSpec:
    """How to build one optimizer, for one model or for K stacked ones."""

    slug: str
    #: ``(params, lr, **kwargs) -> Optimizer`` — the per-job path.
    build: Callable[..., optim.Optimizer]
    #: Builds the stacked form, over K sub-models' parameters at once. None
    #: when this optimizer has no vectorised implementation, which the unified
    #: executor reports by name instead of guessing one.
    build_stacked: Callable[..., Any] | None = None

    def stacked_builder(self) -> Callable[..., Any]:
        if self.build_stacked is None:
            raise ValueError(
                f"optimizer {self.slug!r} has no stacked implementation, so the "
                f"unified model cannot train K sub-models with it. Use another "
                f"executor, or register one (see helpers/optimizers.py)."
            )
        return self.build_stacked


_OPTIMIZERS: dict[str, OptimizerSpec] = {}


def register_optimizer(spec: OptimizerSpec) -> OptimizerSpec:
    """Add an optimizer to the registry, keyed case-insensitively.

    ``get_optimizer`` lowercases what it is asked for — a job config carrying
    "AdamW" has to reach the same spec as "adamw" — so registration normalises
    too. Storing the slug verbatim made an optimizer registered under a
    capitalised name unreachable under every spelling, including its own.
    """
    key = spec.slug.lower()
    if key in _OPTIMIZERS:
        raise ValueError(f"optimizer {spec.slug!r} is already registered")
    _OPTIMIZERS[key] = spec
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


# ── Stacked builders: the same optimizers over K sub-models at once ──────────


def build_stacked_sgd(*, params, lr, vec, kwargs_per_job, **_) -> torch.optim.Optimizer:
    """SGD over stacked parameters, with a per-sub-model lr/momentum/decay."""
    return StackedSGD(
        params,
        lr=lr,
        momentum=vec("momentum", 0.0),
        weight_decay=vec("weight_decay", 0.0),
        # Scalars: they change the update rule rather than scale it, and a
        # bucket that disagrees on them was rejected above.
        dampening=float(kwargs_per_job[0].get("dampening", 0.0)),
        nesterov=bool(kwargs_per_job[0].get("nesterov", False)),
    )


def build_stacked_adam(
    *, name, params, lr, vec, kwargs_per_job, device, dtype
) -> torch.optim.Optimizer:
    """Adam/AdamW over stacked parameters. torch defaults: Adam decays nothing,
    AdamW decays 1e-2, and that difference is the whole of ``decoupled``."""
    decoupled = name == "adamw"
    betas = [kw.get("betas", (0.9, 0.999)) for kw in kwargs_per_job]
    return StackedAdam(
        params,
        lr=lr,
        beta1=per_submodel_tensor([float(b[0]) for b in betas], device, dtype),
        beta2=per_submodel_tensor([float(b[1]) for b in betas], device, dtype),
        eps=vec("eps", 1e-8),
        weight_decay=vec("weight_decay", 1e-2 if decoupled else 0.0),
        decoupled=decoupled,
    )


register_optimizer(
    OptimizerSpec(
        slug="sgd",
        build=lambda params, lr, **kw: optim.SGD(params, lr=lr, **kw),
        build_stacked=build_stacked_sgd,
    )
)
register_optimizer(
    OptimizerSpec(
        slug="adam",
        build=lambda params, lr, **kw: optim.Adam(params, lr=lr, **kw),
        build_stacked=build_stacked_adam,
    )
)
register_optimizer(
    OptimizerSpec(
        slug="adamw",
        build=lambda params, lr, **kw: optim.AdamW(params, lr=lr, **kw),
        build_stacked=build_stacked_adam,
    )
)
