"""Tests for freezing a sub-model that runs out of epochs mid-bucket.

When a bucket's members have different epoch budgets, the one that finishes
first is masked out of the loss so the dispatched tensor keeps its shape. The
mask makes its gradient zero — and a zero gradient is NOT enough to hold the
weights still:

* SGD with momentum keeps applying a velocity buffer that decays as
  ``momentum**n``, so the weights drift for tens of steps.
* Adam keeps stepping from its moving averages.
* AdamW's decoupled weight decay shrinks the weights from ``p`` itself, with
  no gradient involved at all — and the benchmark's ``adamw`` entries pass no
  kwargs, so they run at PyTorch's default ``weight_decay=0.01``.

All three are scaled by ``lr``, so freezing means zeroing that member's
learning rate. On the vectorised path a single param_group over stacked
tensors has no per-member ``lr``, which is why the bucket optimizer switches
to the vectorised one as soon as the epoch budgets differ.

This never fires in the published campaign — every bucket there has a uniform
epoch budget, verified across all 17 experiments — so none of it changes a
published number. It matters for what comes next: pruning an HPO trial is
exactly "mark this member finished mid-run".
"""

from __future__ import annotations

import pytest
import torch

from fugue.helpers.splitting import SplitSpec
from fugue.helpers.stacked_optim import StackedAdam, StackedSGD, _SlicedStacked
from fugue.strategies.unified_model import MultiModel, _build_bucket_optimizer
from fugue.training.trainer import JobSpec

K = 3
CPU = torch.device("cpu")


def _job(epochs: int = 5, lr: float = 0.1, optimizer: str = "sgd", **over) -> JobSpec:
    base = dict(
        job_id=f"j{epochs}",
        exp_id="E01",
        dataset="cifar10",
        model="mlp",
        batch_size=8,
        epochs=epochs,
        lr=lr,
        amp=False,
        optimizer=optimizer,
        split=SplitSpec(kind="fixed"),
    )
    base.update(over)
    return JobSpec(**base)  # type: ignore[arg-type]


def _multi(k: int = K) -> MultiModel:
    return MultiModel([torch.nn.Linear(4, 2) for _ in range(k)], task="classification")


# ── Optimizer routing ────────────────────────────────────────────────────────


def test_uniform_bucket_keeps_the_single_group_optimizer() -> None:
    """Nothing can finish early, so the fast path stays. This is the shape of
    every bucket in the published campaign."""
    jobs = [_job(epochs=5) for _ in range(K)]
    opt = _build_bucket_optimizer(jobs, _multi(), CPU)
    assert not isinstance(opt, _SlicedStacked)
    assert len(opt.param_groups) == 1


def test_differing_epochs_switch_to_the_per_member_optimizer() -> None:
    """The knob that freezes a finished member only exists on this path."""
    jobs = [_job(epochs=5), _job(epochs=5), _job(epochs=10)]
    opt = _build_bucket_optimizer(jobs, _multi(), CPU)
    assert isinstance(opt, _SlicedStacked)


def test_differing_hyperparameters_still_switch() -> None:
    jobs = [_job(lr=0.1), _job(lr=0.2), _job(lr=0.3)]
    assert isinstance(_build_bucket_optimizer(jobs, _multi(), CPU), _SlicedStacked)


@pytest.mark.parametrize("optimizer", ["sgd", "adam", "adamw"])
def test_routing_holds_for_every_supported_optimizer(optimizer: str) -> None:
    jobs = [_job(epochs=5, optimizer=optimizer), _job(epochs=9, optimizer=optimizer)]
    opt = _build_bucket_optimizer(jobs, _multi(k=2), CPU)
    assert isinstance(opt, _SlicedStacked)


def test_the_vectorised_optimizer_takes_only_the_stacked_parameters() -> None:
    """MultiModel keeps the template module as ``_base`` so vmap has something
    to call, which registers its UNSTACKED parameters as submodule parameters.
    Slicing those per sub-model indexes the template's output dimension as if
    it were the stacking one: meaningless where it fits, IndexError where it
    does not."""
    multi = _multi()
    jobs = [_job(epochs=5), _job(epochs=5), _job(epochs=10)]
    opt = _build_bucket_optimizer(jobs, multi, CPU)

    stacked = {id(p) for p in multi._vparams.values()}
    taken = {id(p) for group in opt.param_groups for p in group["params"]}
    assert taken <= stacked
    assert len(list(multi.parameters())) > len(stacked)  # the template is there


def test_a_small_output_head_does_not_break_the_bucket() -> None:
    """The regression guard: an MLP regressing to a single output has a final
    parameter whose leading dimension is 1, so any bucket of more than one job
    used to raise IndexError while building its optimizer."""
    multi = MultiModel([torch.nn.Linear(8, 1) for _ in range(4)], task="regression")
    jobs = [_job(epochs=e, task="regression") for e in (2, 4, 6, 8)]
    opt = _build_bucket_optimizer(jobs, multi, CPU)
    assert isinstance(opt, _SlicedStacked)
    opt.freeze_sub(0)


# ── The freeze itself ────────────────────────────────────────────────────────


def _stacked_sgd(momentum: float) -> tuple[torch.Tensor, StackedSGD]:
    param = torch.zeros(K, 4, requires_grad=True)
    opt = StackedSGD(
        [param],
        lr=torch.full((K,), 0.1),
        momentum=torch.full((K,), momentum),
        weight_decay=torch.zeros(K),
    )
    return param, opt


def test_a_zero_gradient_alone_does_not_stop_momentum() -> None:
    """The premise of the whole fix, pinned so it cannot be argued away: with
    momentum, masking the loss is not enough."""
    param, opt = _stacked_sgd(momentum=0.9)
    opt.zero_grad()
    param.sum().backward()  # everyone gets a gradient of 1
    opt.step()

    moved_once = param[0].clone()
    for _ in range(5):  # gradient now zero for every member, no freeze applied
        opt.zero_grad(set_to_none=False)
        opt.step()
    assert not torch.allclose(param[0], moved_once), (
        "the velocity buffer should still be moving the weights"
    )


def test_freezing_holds_the_member_still_despite_momentum() -> None:
    param, opt = _stacked_sgd(momentum=0.9)
    opt.zero_grad()
    param.sum().backward()
    opt.step()

    opt.freeze_sub(0)
    frozen = param[0].clone()
    active = param[1].clone()
    for _ in range(5):
        opt.zero_grad(set_to_none=False)
        opt.step()

    assert torch.equal(param[0], frozen), "the frozen member moved"
    assert not torch.allclose(param[1], active), "the others must keep training"


def test_freezing_survives_further_gradients() -> None:
    """A frozen member still gets fed batches to keep the tensor shape, so a
    stray gradient must not revive it."""
    param, opt = _stacked_sgd(momentum=0.0)
    opt.freeze_sub(1)
    frozen = param[1].clone()
    for _ in range(3):
        opt.zero_grad()
        param.sum().backward()
        opt.step()
    assert torch.equal(param[1], frozen)


def _stacked_sgd_with_decay(decay: float) -> tuple[torch.Tensor, StackedSGD]:
    param = torch.ones(K, 4, requires_grad=True)
    opt = StackedSGD(
        [param],
        lr=torch.full((K,), 0.1),
        momentum=torch.zeros(K),
        weight_decay=torch.full((K,), decay),
    )
    return param, opt


def test_a_zero_gradient_alone_does_not_stop_coupled_weight_decay() -> None:
    """The one case where the mask does look sufficient, and is not.

    Without momentum a zero gradient leaves SGD's update at zero — but only
    while ``weight_decay`` is zero as well. Coupled decay enters as
    ``g <- g + lambda*p`` *before* the momentum recurrence, so a masked member
    keeps shrinking from ``p`` alone, with no gradient involved. Weight decay
    is one of the hyperparameters an HPO sweep varies, so a bucket can reach
    this.
    """
    param, opt = _stacked_sgd_with_decay(0.01)
    param.sum().backward()  # materialise .grad so it can be zeroed
    opt.zero_grad(set_to_none=False)

    still = param[0].clone()
    for _ in range(4):
        opt.step()
        opt.zero_grad(set_to_none=False)

    assert not torch.allclose(param[0], still), (
        "coupled decay should still be shrinking the masked member"
    )


def test_freezing_stops_coupled_weight_decay_too() -> None:
    """And zeroing the member's learning rate does cover it: the decay term is
    scaled by ``lr`` like every other."""
    param, opt = _stacked_sgd_with_decay(0.01)
    param.sum().backward()
    opt.zero_grad(set_to_none=False)

    opt.freeze_sub(0)
    frozen = param[0].clone()
    active = param[1].clone()
    for _ in range(4):
        opt.step()
        opt.zero_grad(set_to_none=False)

    assert torch.equal(param[0], frozen), "the frozen member moved"
    assert not torch.allclose(param[1], active), "the others must keep decaying"


@pytest.mark.parametrize("decoupled", [False, True], ids=["adam", "adamw"])
def test_freezing_stops_adam_and_adamw(decoupled: bool) -> None:
    """Adam keeps stepping from its moving averages, and AdamW also shrinks
    weights from p alone. The benchmark's adamw entries carry no kwargs, i.e.
    PyTorch's default weight_decay=0.01.

    The real step first is what gives the test its teeth: it fills the moments
    and materialises ``.grad``. PyTorch skips a parameter whose ``.grad`` is
    None, so without it nothing moves, frozen or not.
    """
    param = torch.nn.Parameter(torch.ones(K, 4))
    opt = StackedAdam(
        [param],
        lr=torch.full((K,), 0.1),
        beta1=torch.full((K,), 0.9),
        beta2=torch.full((K,), 0.999),
        eps=torch.full((K,), 1e-8),
        weight_decay=torch.full((K,), 0.01 if decoupled else 0.0),
        decoupled=decoupled,
    )
    param.sum().backward()
    opt.step()

    opt.freeze_sub(0)
    frozen = param[0].clone()
    active = param[1].clone()
    for _ in range(4):
        opt.zero_grad(set_to_none=False)
        opt.step()

    assert torch.equal(param[0], frozen), "the frozen member moved"
    assert not torch.allclose(param[1], active), "a zero gradient must not stop it"


def test_freezing_one_member_leaves_the_others_untouched() -> None:
    param, opt = _stacked_sgd(momentum=0.9)
    opt.freeze_sub(2)
    for _ in range(3):
        opt.zero_grad()
        param.sum().backward()
        opt.step()
    assert torch.equal(param[2], torch.zeros(4))
    assert (param[0].abs() > 0).all()
    assert (param[1].abs() > 0).all()


def test_freeze_is_idempotent() -> None:
    param, opt = _stacked_sgd(momentum=0.9)
    opt.freeze_sub(0)
    opt.freeze_sub(0)
    frozen = param[0].clone()
    opt.zero_grad()
    param.sum().backward()
    opt.step()
    assert torch.equal(param[0], frozen)
