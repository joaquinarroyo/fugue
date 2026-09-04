"""The three built-in optimizers, and the torch that building them takes.

Split from ``helpers/optimizers.py``, which is the registry, for the reason
given there and in ``helpers/task_kernels.py``: a table of what exists has to
be readable without importing what implements it. ``optim.SGD`` is a torch
class, so naming it here rather than in the registry is what keeps the registry
free of torch.

The stacked builders are the same three optimizers over K sub-models' stacked
parameters — the form the unified model needs, and the reason an optimizer can
exist for three executors and be missing in the fourth unless it is registered
in one place with both.
"""

from __future__ import annotations

import torch
import torch.optim as optim

from fugue.helpers.optimizers import OptimizerSpec
from fugue.helpers.stacked_optim import StackedAdam, StackedSGD, per_submodel_tensor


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


SGD = OptimizerSpec(slug="sgd", build=optim.SGD, build_stacked=build_stacked_sgd)
ADAM = OptimizerSpec(slug="adam", build=optim.Adam, build_stacked=build_stacked_adam)
ADAMW = OptimizerSpec(slug="adamw", build=optim.AdamW, build_stacked=build_stacked_adam)
