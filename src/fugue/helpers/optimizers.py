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

The three built-ins live in ``helpers/optimizer_builders.py`` and are named
here by import path, resolved when one is asked for: reading the table must not
import torch, and ``optim.SGD`` is torch. Same rule as the executor, task and
workload registries.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from fugue.helpers.targets import resolve

if TYPE_CHECKING:
    import torch.optim as optim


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

#: The built-ins, by import path, resolved when one is asked for. Same reason
#: as the task registry next door: reading which optimizers exist must not
#: import torch, and ``optim.SGD`` is torch. They live in
#: ``helpers/optimizer_builders.py``.
_BUILTINS: dict[str, str] = {
    "sgd": "fugue.helpers.optimizer_builders:SGD",
    "adam": "fugue.helpers.optimizer_builders:ADAM",
    "adamw": "fugue.helpers.optimizer_builders:ADAMW",
}


def register_optimizer(spec: OptimizerSpec) -> OptimizerSpec:
    """Add an optimizer to the registry, keyed case-insensitively.

    ``get_optimizer`` lowercases what it is asked for — a job config carrying
    "AdamW" has to reach the same spec as "adamw" — so registration normalises
    too. Storing the slug verbatim made an optimizer registered under a
    capitalised name unreachable under every spelling, including its own.
    """
    key = spec.slug.lower()
    if key in _OPTIMIZERS or key in _BUILTINS:
        raise ValueError(f"optimizer {spec.slug!r} is already registered")
    _OPTIMIZERS[key] = spec
    return spec


def get_optimizer(slug: str) -> OptimizerSpec:
    """The optimizer registered under *slug*, importing it if it is a built-in."""
    key = slug.lower()
    if key in _OPTIMIZERS:
        return _OPTIMIZERS[key]
    if key in _BUILTINS:
        spec = resolve(_BUILTINS[key])
        assert isinstance(spec, OptimizerSpec)
        # Memoised: a run asks for its optimizer once per job.
        _OPTIMIZERS[key] = spec
        return spec
    known = ", ".join(optimizer_slugs())
    raise ValueError(f"unknown optimizer {slug!r}. Registered: {known}")


def optimizer_slugs() -> list[str]:
    """Every optimizer that can be asked for, built-in or from a plugin."""
    return list(dict.fromkeys([*_BUILTINS, *_OPTIMIZERS]))


def build_optimizer(slug: str, params, lr: float, **kwargs) -> optim.Optimizer:
    """The per-job optimizer: one model, one learning rate."""
    return get_optimizer(slug).build(params, lr=lr, **kwargs)
