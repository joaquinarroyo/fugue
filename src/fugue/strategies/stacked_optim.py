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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch.optim import Optimizer

from fugue.helpers.optimizers import build_optimizer, get_optimizer

if TYPE_CHECKING:
    from fugue.strategies.unified_model import MultiModel
    from fugue.training.trainer import JobSpec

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


# ── A bucket's optimizer ────────────────────────────────────────────────────
#
# Which of the two forms a unified-model bucket gets, and over which tensors.
# Duck-typed on the bucket's MultiModel (``_use_vmap``, ``_vparams``,
# ``models``) so this module does not import the strategy that uses it.


def build_stacked_optimizer(
    jobs: Sequence[JobSpec],
    multi: MultiModel,
    name: str,
) -> Optimizer:
    """Optimizer over stacked params when the bucket's hyperparameters differ.

    Only reached from the vmap path when the jobs do not agree on ``lr`` or
    ``optimizer_kwargs`` -- in practice, HPO sweeping a numeric hyperparameter.
    Each such value becomes a length-K vector broadcast over the stacking
    dimension; see ``strategies.stacked_optim``.

    Flags that change the update rule rather than scale it cannot be
    vectorised, so a bucket whose jobs disagree on them is rejected outright
    rather than silently resolved to the first job's value -- which is the bug
    this whole path exists to fix.
    """
    # ``_vparams``, not ``multi.parameters()``: assigning the template module
    # to ``multi._base`` registers it as a submodule, so its UNSTACKED
    # parameters come along. Slicing those per sub-model is meaningless -- the
    # optimizer would index the template's output dimension as if it were the
    # stacking one -- and it raises IndexError outright whenever K exceeds that
    # dimension, which is any small head (an MLP regressing to one output, a
    # classifier over few classes) in a bucket of more than a couple of jobs.
    params = list(multi._vparams.values())
    device, dtype = params[0].device, params[0].dtype
    kwargs_per_job = [dict(j.optimizer_kwargs) for j in jobs]

    for flag in NON_VECTORISABLE_FLAGS:
        values = {bool(kw.get(flag, False)) for kw in kwargs_per_job}
        if len(values) > 1:
            raise ValueError(
                f"Jobs in one bucket disagree on {flag!r}, which changes the "
                "update rule and cannot be vectorised. Split the bucket by "
                f"{flag!r} (as is already done for batch_size and optimizer)."
            )

    def vec(key: str, default: float) -> torch.Tensor:
        return per_submodel_tensor(
            [float(kw.get(key, default)) for kw in kwargs_per_job], device, dtype
        )

    lr = per_submodel_tensor([float(j.lr) for j in jobs], device, dtype)

    builder = stacked_builder(name)
    return builder(
        name=name,
        params=params,
        lr=lr,
        vec=vec,
        kwargs_per_job=kwargs_per_job,
        device=device,
        dtype=dtype,
    )


def stacked_builder(name: str) -> Any:
    """The stacked form of optimizer ``name``, from the unified model's own
    registry (``UnifiedModel.stacked_optimizers``).

    Refused by name when it has none: an optimizer that exists for seq, MPS
    and Ray and silently fell back to another one here is how the two halves
    of a comparison stop being the same experiment.
    """
    from fugue.strategies.catalog import UnifiedModel

    get_optimizer(name)  # an unknown name fails as it does everywhere else
    try:
        return UnifiedModel.stacked_optimizers.get(name)
    except ValueError:
        raise ValueError(
            f"optimizer {name!r} has no stacked implementation, so the unified "
            "model cannot train K sub-models with it. Use another strategy, or "
            "register one in UnifiedModel.stacked_optimizers."
        ) from None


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


def build_bucket_optimizer(
    jobs: Sequence[JobSpec],
    multi: MultiModel,
    *,
    collapse: bool = True,
    steps: Sequence[int] | None = None,
) -> Optimizer:
    """Build a bucket-wide optimizer through the shared builder (fused on CUDA).

    The param_group layout is the unified model's own business; the optimizer
    implementation is not, and comes from ``build_optimizer`` like every other
    executor's.

    When ``multi._use_vmap`` is ``True`` (K > 1 homogeneous bucket), the
    stacked parameters live directly on ``multi`` (via ``_vparams``), so
    they are accessed through ``multi.parameters()``.  A single param_group
    is used when every job in the bucket shares its hyperparameters *and* its
    number of steps: nothing then needs a per-sub-model knob.

    ``steps`` is each job's epochs times its loader's batches. Folds with equal
    epochs and loaders of different lengths finish apart, which the epochs
    alone do not show; left out, every loader is taken to be equally long.

    When the budgets differ, the vectorised optimizer is used instead, even
    if the hyperparameters match.  A member that runs out of epochs early is
    masked out of the loss, which zeroes its gradient — but a zero gradient
    does not stop an optimizer that carries state.  Momentum keeps applying a
    decaying velocity, Adam keeps stepping from its moving averages, and
    AdamW's decoupled weight decay does not involve the gradient at all.
    Freezing such a member needs its own ``lr``, and a single param_group over
    stacked tensors has no way to express one.

    When ``multi._use_vmap`` is ``False`` (K == 1), the original per-sub-model
    param_group layout is used:

    * ``collapse=True`` — when all jobs share ``lr`` and ``optimizer_kwargs``,
      all parameters merge into a single ``param_group``.
    * ``collapse=False`` — one ``param_group`` per sub-model; used for CV/HPO
      where per-sub-model ``lr=0`` freeze-on-finish is needed.
    """
    name = jobs[0].optimizer.lower()
    first_lr = jobs[0].lr
    first_kwargs = dict(jobs[0].optimizer_kwargs)

    if multi._use_vmap:
        # Stacked params leave no way to give each sub-model its own
        # param_group: every tensor covers all K at once. As long as the jobs
        # in the bucket share their hyperparameters -- ensemble and CV -- a
        # single param_group with PyTorch's fused kernels is enough. When they
        # differ -- HPO sweeping lr -- they must be vectorised, or the sweep
        # silently collapses onto the first job's values.
        uniform_hparams = all(
            j.lr == first_lr and dict(j.optimizer_kwargs) == first_kwargs for j in jobs
        )
        # Differing budgets mean the epoch mask can fire, which needs a
        # per-sub-model lr to freeze the finished member — see the docstring.
        uniform_steps = len(set(steps or [j.epochs for j in jobs])) == 1
        if not uniform_hparams or not uniform_steps:
            return build_stacked_optimizer(jobs, multi, name)

        # ``_vparams``, not ``multi.parameters()``: the latter also yields the
        # unstacked template's parameters (see build_stacked_optimizer), which
        # never get a gradient -- and now that momentum buffers are created up
        # front, they would have cost a whole model of zeros in VRAM.
        vmap_params: list[dict[str, Any]] = [
            {"params": list(multi._vparams.values()), "lr": first_lr, **first_kwargs}
        ]
        return build_optimizer(name, vmap_params, lr=first_lr)

    models = list(multi.models)
    all_same = all(
        j.lr == first_lr and dict(j.optimizer_kwargs) == first_kwargs for j in jobs
    )
    if collapse and all_same:
        all_params: list[torch.nn.Parameter] = []
        for m in models:
            all_params.extend(m.parameters())
        param_groups: list[dict[str, Any]] = [
            {"params": all_params, "lr": first_lr, **first_kwargs}
        ]
    else:
        param_groups = [
            {"params": list(m.parameters()), "lr": j.lr, **dict(j.optimizer_kwargs)}
            for j, m in zip(jobs, models)
        ]
    # The same builder as every other executor: fused on CUDA, whatever path
    # this bucket takes (dispatcher or lockstep).
    return build_optimizer(name, param_groups, lr=first_lr)
