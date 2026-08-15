"""Optimizers over stacked parameters with per-sub-model hyperparameters.

WHY THIS EXISTS. On UnifiedNN's vectorised path, ``stack_module_state`` stacks
the K sub-models: every parameter becomes shape ``[K, ...]``. A stock
``torch.optim`` only accepts one scalar per ``param_group``, and a param_group
cannot cover a slice of a tensor, so all K sub-models ended up sharing the
``lr`` of the bucket's first job.

For ensembles and CV that is harmless -- every job shares the same ``lr`` --
but for HPO it is fatal: a learning-rate sweep stops sweeping. Measured on E14
(4-value lr sweep), the 8 trials landed in an accuracy range of 0.034 against
0.155 for the sequential executor, all of them training at the first trial's
lr.

WHAT CAN BE VECTORISED. Hyperparameters that act as scalars inside the update
rule (``lr``, ``weight_decay``, ``momentum``, ``betas``, ``eps``) become
``[K, 1, 1, ...]`` tensors broadcast over the stacking dimension. Fusion is
preserved: the K sub-models still update in a single set of kernels.

What cannot: flags that change *what* is computed rather than *how much*
(``nesterov``, ``amsgrad``, the optimizer family itself). Those force a
separate bucket, exactly like ``batch_size`` or the architecture.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.optim import Optimizer

# Flags that cannot be vectorised: they change the shape of the update.
NON_VECTORISABLE_FLAGS = ("nesterov", "amsgrad")


def per_submodel_tensor(
    values: list[float], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Build the ``[K]`` vector holding one hyperparameter per sub-model."""
    return torch.tensor(values, device=device, dtype=dtype)


def _broadcast(vec: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """Reshape ``[K]`` to ``[K, 1, 1, ...]`` to broadcast over a stacked param."""
    return vec.view(-1, *([1] * (param.dim() - 1)))


class StackedSGD(Optimizer):
    """SGD over stacked parameters, with per-sub-model hyperparameters.

    ``lr``, ``momentum`` and ``weight_decay`` are length-K vectors. ``nesterov``
    and ``dampening`` stay bucket-wide: the first changes the formula, the
    second is essentially never swept.
    """

    def __init__(
        self,
        params: list[torch.Tensor],
        lr: torch.Tensor,
        momentum: torch.Tensor,
        weight_decay: torch.Tensor,
        *,
        dampening: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "dampening": dampening,
            "nesterov": nesterov,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # noqa: D102
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            dampening = group["dampening"]
            nesterov = group["nesterov"]
            has_wd = bool((weight_decay != 0).any())
            has_momentum = bool((momentum != 0).any())
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if has_wd:
                    grad = grad.add(p * _broadcast(weight_decay, p))
                if has_momentum:
                    momentum_b = _broadcast(momentum, p)
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = grad.clone().detach()
                        state["momentum_buffer"] = buf
                    else:
                        buf.mul_(momentum_b).add_(grad, alpha=1 - dampening)
                    grad = grad.add(buf * momentum_b) if nesterov else buf
                p.add_(-_broadcast(lr, p) * grad)
        return loss


class StackedAdam(Optimizer):
    """Adam / AdamW over stacked parameters, with per-sub-model hyperparameters.

    ``lr``, ``beta1``, ``beta2``, ``eps`` and ``weight_decay`` are length-K
    vectors. ``decoupled`` tells AdamW (True) from Adam (False) and stays
    bucket-wide, because it changes where the decay enters.
    """

    def __init__(
        self,
        params: list[torch.Tensor],
        lr: torch.Tensor,
        beta1: torch.Tensor,
        beta2: torch.Tensor,
        eps: torch.Tensor,
        weight_decay: torch.Tensor,
        *,
        decoupled: bool = True,
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "weight_decay": weight_decay,
            "decoupled": decoupled,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # noqa: D102
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            decoupled = group["decoupled"]
            has_wd = bool((weight_decay != 0).any())
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]

                lr_b = _broadcast(lr, p)
                beta1_b = _broadcast(beta1, p)
                beta2_b = _broadcast(beta2, p)
                eps_b = _broadcast(eps, p)
                wd_b = _broadcast(weight_decay, p)

                if decoupled:
                    # AdamW: decay applies to the parameter, not to the gradient.
                    p.mul_(1 - lr_b * wd_b)
                elif has_wd:
                    grad = grad.add(p * wd_b)

                # Bias correction: the betas are per-sub-model, so the
                # correction factors are too. These stay tiny ([K, 1, ...]).
                bias_c1 = 1 - beta1_b**t
                bias_c2 = 1 - beta2_b**t
                step_size = lr_b / bias_c1

                # ``lerp_`` computes b*x + (1-b)*y in one pass and accepts a
                # tensor weight, so the moments update without temporaries.
                exp_avg.lerp_(grad, 1 - beta1_b)
                # One scratch buffer, reused three times: g^2, then the
                # denominator, then the update. Allocating per operation is
                # what made the first version ~2x the cost of the fused kernel.
                scratch = grad * grad
                exp_avg_sq.lerp_(scratch, 1 - beta2_b)
                torch.div(exp_avg_sq, bias_c2, out=scratch)
                scratch.sqrt_().add_(eps_b)
                torch.div(exp_avg, scratch, out=scratch)
                p.sub_(scratch.mul_(step_size))
        return loss
