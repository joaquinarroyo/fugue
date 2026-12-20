"""The optimizer registry: one name, one per-job build.

A job names its optimizer by slug, and every strategy that trains one model
per job builds it from here. The unified model trains K stacked models and
keeps the stacked form of each optimizer in a registry of its own
(``UnifiedModel.stacked_optimizers`` in ``strategies/catalog.py``); an
optimizer missing there is refused by the unified model, by name, instead of
falling through to another one.

The three built-ins live in ``helpers/optimizer_builders.py`` and are named
here by import path, resolved when one is asked for: reading the table must not
import torch, and ``optim.SGD`` is torch. Same rule as the executor, task and
workload registries.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fugue.helpers.registry import Registry

if TYPE_CHECKING:
    import torch.optim as optim


@dataclass(frozen=True)
class OptimizerSpec:
    """How to build one optimizer for one model."""

    slug: str
    #: ``(params, lr, **kwargs) -> Optimizer`` — the per-job path.
    build: Callable[..., optim.Optimizer]


#: Every optimizer, keyed case-insensitively: a job config carrying "AdamW"
#: reaches the same spec as "adamw". The built-ins are named by import path,
#: for the same reason as the task registry: reading which optimizers exist
#: must not import torch. They live in ``helpers/optimizer_builders.py``.
OPTIMIZERS: Registry[OptimizerSpec] = Registry("optimizer")
OPTIMIZERS.register("sgd", "fugue.helpers.optimizer_builders:SGD")
OPTIMIZERS.register("adam", "fugue.helpers.optimizer_builders:ADAM")
OPTIMIZERS.register("adamw", "fugue.helpers.optimizer_builders:ADAMW")


def register_optimizer(spec: OptimizerSpec) -> OptimizerSpec:
    """Add an optimizer to the registry (case-insensitive slug)."""
    OPTIMIZERS.register(spec.slug, spec)
    return spec


def get_optimizer(slug: str) -> OptimizerSpec:
    """The optimizer registered under *slug*, importing it if it is a built-in."""
    return OPTIMIZERS.get(slug)


def build_optimizer(slug: str, params, lr: float, **kwargs) -> optim.Optimizer:
    """The per-job optimizer: one model, one learning rate."""
    return get_optimizer(slug).build(params, lr=lr, **kwargs)
