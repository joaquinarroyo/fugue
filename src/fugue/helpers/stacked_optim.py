"""Optimizers over stacked parameters with per-sub-model hyperparameters.

WHY THIS EXISTS. On the unified model's vectorised path, ``stack_module_state`` stacks
the K sub-models: every parameter becomes shape ``[K, ...]``. A stock
``torch.optim`` only accepts one scalar per ``param_group``, and a param_group
cannot cover a slice of a tensor, so all K sub-models ended up sharing the
``lr`` of the bucket's first job.

For ensembles and CV that is harmless -- every job shares the same ``lr`` --
but for HPO it is fatal: a learning-rate sweep stops sweeping. Measured on E14
(4-value lr sweep), the 8 trials landed in an accuracy range of 0.034 against
0.155 for the sequential executor, all of them training at the first trial's
lr, and the best trial lost 12.3 points of accuracy.

HOW IT WORKS. A stacked parameter is contiguous with K leading, so ``p[i]`` is
a contiguous view of sub-model i. Exposing those views as K param_groups -- one
per sub-model, each carrying its own hyperparameters -- lets PyTorch's own
fused kernels do the update. Nothing here reimplements Adam or SGD.

That matters for cost. An earlier version recomposed the update out of ~8
elementwise passes; on a T4 it ran 3.8x-27x the fused step depending on how
many parameter tensors the model has, and cost E12 +30% end to end. Slicing
brings it to 1.12x-1.15x on ResNet-18.

The outer optimizer holds the *stacked* parameters so that ``GradScaler``
unscales the real gradients under AMP; the inner one holds the views, whose
``.grad`` is rebound to the matching slice on every step.

WHAT CANNOT BE VECTORISED. Flags that change *what* is computed rather than
*how much* (``nesterov``, ``amsgrad``, the optimizer family itself) force a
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


class _SlicedStacked(Optimizer):
    """Drives one ``torch.optim`` per sub-model over slices of stacked params.

    Subclasses only supply ``_make_inner``: the param_group layout differs
    between optimizer families, the plumbing does not.
    """

    #: Per-sub-model hyperparameters, set by each subclass before it calls up.
    #: Heterogeneous on purpose: ``lr`` and ``weight_decay`` are length-K lists
    #: read as ``_hp["lr"][i]``, while ``nesterov`` and ``dampening`` are single
    #: values shared by every group — so ``Any`` is the honest annotation, not
    #: a shortcut. Declared here because the base class reads it (`freeze_sub`)
    #: while the subclasses assign it, which is what a type checker cannot see
    #: on its own.
    _hp: dict[str, Any]

    def __init__(
        self, params: list[torch.Tensor], defaults: dict[str, Any], k: int
    ) -> None:
        # The outer optimizer owns the stacked tensors. AMP's GradScaler walks
        # ``param_groups`` to unscale gradients, and those live on the stacked
        # tensors -- the views do not carry their own storage.
        super().__init__(params, defaults)
        self._stacked = list(params)
        # detach(): a slice of a Parameter is not a leaf, and ``.grad`` may only
        # be set on leaves. The detached view shares storage, so the update
        # still lands on the original tensor.
        self._views = [[p.detach()[i] for p in self._stacked] for i in range(k)]
        self._bound: list[torch.Tensor | None] = []
        self._inner = self._make_inner()
        # Fused inner kernels unscale and skip on the device, so GradScaler can
        # hand them grad_scale/found_inf instead of reading found_inf back with
        # .item() every step -- the same contract as the fused optimizers every
        # other executor gets from the shared builder.
        self._step_supports_amp_scaling = self._fused_ok()

    def _make_inner(self) -> Optimizer:
        raise NotImplementedError

    def _fused_ok(self) -> bool:
        """Fused kernels are CUDA-only; elsewhere PyTorch picks foreach."""
        return bool(self._stacked) and self._stacked[0].is_cuda

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Release or zero the stacked gradients, honouring ``set_to_none``.

        Keeping the gradients alive would let the view bindings survive between
        steps and save a rebind of K x n_tensors slices per step. It is not
        worth it: gradients are outputs of the compiled backward graph, and
        CUDA Graphs requires the previous iteration's outputs to be released
        before the next run. Holding them raised "accessing tensor output of
        CUDAGraphs that has been overwritten by a subsequent run" on every
        ``--compile`` cell.

        Releasing means the per-sub-model views too: each view's ``.grad`` is a
        slice of last step's stacked gradient, and ``_bound`` holds those
        gradients themselves. Clearing only the stacked tensors left a full
        set of K gradients alive through the next forward and backward, next
        to the new one (+K x one model's gradients at the peak).
        """
        for p in self._stacked:
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.zero_()
        if set_to_none:
            for views in self._views:
                for view in views:
                    view.grad = None
            self._bound = []

    def _bind_grads(self) -> None:
        """Point each view's ``.grad`` at its slice of this step's gradients.

        Every step, in practice: ``zero_grad`` releases the gradients (see
        above), so autograd hands back new tensors and the identity check only
        spares a rebind when someone steps twice on the same gradients. The
        slices come from one ``unbind`` per stacked tensor rather than one
        indexing call per (view, tensor) pair: the rebind ran K x n_tensors
        dispatches on every step, Python time that grows with K and that a
        CPU-bound step pays in wall clock.
        """
        grads = [p.grad for p in self._stacked]
        if len(grads) == len(self._bound) and all(
            a is b for a, b in zip(grads, self._bound)
        ):
            return
        slices = [None if g is None else g.unbind(0) for g in grads]
        for i, views in enumerate(self._views):
            for view, sl in zip(views, slices):
                view.grad = None if sl is None else sl[i]
        self._bound = grads

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # noqa: D102
        loss = closure() if closure is not None else None
        self._bind_grads()
        # GradScaler sets these on the optimizer it was given (this one); the
        # fused kernels that consume them belong to the inner one.
        # Only a fused inner reads them; a non-fused one asserts they are unset.
        if self._step_supports_amp_scaling:
            for attr in ("grad_scale", "found_inf"):
                if hasattr(self, attr):
                    setattr(self._inner, attr, getattr(self, attr))
        try:
            self._inner.step()
        finally:
            for attr in ("grad_scale", "found_inf"):
                if hasattr(self._inner, attr):
                    delattr(self._inner, attr)
        return loss

    def freeze_sub(self, i: int) -> None:
        """Stop sub-model ``i`` from moving, whatever the optimizer's state.

        Zeroing its gradient is not enough once the optimizer carries state.
        SGD with momentum keeps applying a velocity buffer that only decays as
        ``momentum**n``; Adam keeps stepping from its moving averages; and
        AdamW's decoupled weight decay shrinks the weights from ``p`` alone,
        with no gradient involved at all. A sub-model declared finished would
        go on drifting for tens of steps.

        Setting its learning rate to zero closes all three: every one of those
        updates is scaled by ``lr``.
        """
        self._hp["lr"][i] = 0.0
        self._inner.param_groups[i]["lr"] = 0.0


class StackedSGD(_SlicedStacked):
    """SGD over stacked parameters, with per-sub-model hyperparameters.

    ``lr``, ``momentum`` and ``weight_decay`` are length-K vectors.
    ``nesterov`` and ``dampening`` stay bucket-wide: the first changes the
    formula, the second is essentially never swept.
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
        self._hp = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "dampening": dampening,
            "nesterov": nesterov,
        }
        super().__init__(list(params), dict(self._hp), len(lr))

    def _make_inner(self) -> Optimizer:
        hp = self._hp
        groups = [
            {
                "params": views,
                "lr": float(hp["lr"][i]),
                "momentum": float(hp["momentum"][i]),
                "weight_decay": float(hp["weight_decay"][i]),
                "dampening": hp["dampening"],
                "nesterov": hp["nesterov"],
            }
            for i, views in enumerate(self._views)
        ]
        if not self._fused_ok():
            return torch.optim.SGD(groups, lr=float(hp["lr"][0]))
        from fugue.helpers.optimizer_builders import zero_momentum_buffers

        return zero_momentum_buffers(
            torch.optim.SGD(groups, lr=float(hp["lr"][0]), fused=True)
        )


class StackedAdam(_SlicedStacked):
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
        self._hp = {
            "lr": lr,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "weight_decay": weight_decay,
            "decoupled": decoupled,
        }
        super().__init__(list(params), dict(self._hp), len(lr))

    def _make_inner(self) -> Optimizer:
        hp = self._hp
        groups = [
            {
                "params": views,
                "lr": float(hp["lr"][i]),
                "betas": (float(hp["beta1"][i]), float(hp["beta2"][i])),
                "eps": float(hp["eps"][i]),
                "weight_decay": float(hp["weight_decay"][i]),
            }
            for i, views in enumerate(self._views)
        ]
        cls = torch.optim.AdamW if hp["decoupled"] else torch.optim.Adam
        return cls(groups, lr=float(hp["lr"][0]), fused=self._fused_ok())
