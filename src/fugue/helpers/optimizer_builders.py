"""The three built-in optimizers, and the torch that building them takes.

Split from ``helpers/optimizers.py``, which is the registry, for the reason
given there and in ``helpers/task_kernels.py``: a table of what exists has to
be readable without importing what implements it. ``optim.SGD`` is a torch
class, so naming it here rather than in the registry is what keeps the registry
free of torch.

Their stacked forms, over K sub-models' parameters at once, are the unified
model's own (``strategies/stacked_optim.py``).
"""

from __future__ import annotations

import torch
import torch.optim as optim

from fugue.helpers.optimizers import OptimizerSpec


def _cuda_params(params) -> bool:
    """Whether every parameter (or param_group's parameters) lives on CUDA."""
    tensors: list[torch.Tensor] = []
    for p in params:
        tensors.extend(p["params"] if isinstance(p, dict) else [p])
    return bool(tensors) and all(t.is_cuda for t in tensors)


def zero_momentum_buffers(opt: torch.optim.Optimizer) -> torch.optim.Optimizer:
    """Give fused SGD its momentum buffers up front, as zeros.

    Fused SGD creates them with ``empty_like`` on its first step (pytorch
    #201615). When GradScaler skips that step -- an inf at the initial scale,
    which is the usual start under fp16 -- the buffer stays uninitialised and
    the next step reads garbage into the weights: ResNet-50 went to NaN. A zero
    buffer gives exactly the first update torch would (buf = grad) as long as
    dampening is 0, which is the only case allowed here.
    """
    for group in opt.param_groups:
        if not group.get("fused") or not group.get("momentum"):
            continue
        if group.get("dampening"):
            raise ValueError(
                "fused SGD with dampening != 0: a zero momentum buffer would "
                "change the first update, and an empty one is pytorch #201615"
            )
        for p in group["params"]:
            if p.requires_grad:
                opt.state[p].setdefault("momentum_buffer", torch.zeros_like(p))
    return opt


def fused(cls):
    """``cls`` built with its fused CUDA kernel whenever its parameters allow.

    One implementation for every executor: the fused kernel is the same update
    in one launch, and it lets GradScaler skip a step on the device instead of
    reading ``found_inf`` back with ``.item()`` on every step, which the
    foreach and for-loop paths force.
    """

    def build(params, lr: float, **kwargs):
        params = list(params)
        kwargs.pop("foreach", None)
        if _cuda_params(params):
            kwargs["fused"] = True
        return zero_momentum_buffers(cls(params, lr=lr, **kwargs))

    build.__name__ = f"fused_{cls.__name__}"
    return build


SGD = OptimizerSpec(slug="sgd", build=fused(optim.SGD))
ADAM = OptimizerSpec(slug="adam", build=fused(optim.Adam))
ADAMW = OptimizerSpec(slug="adamw", build=fused(optim.AdamW))
