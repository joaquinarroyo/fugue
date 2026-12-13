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

from typing import Any

import pytest
import torch

from fugue.core.executors.unified import MultiModel, _build_bucket_optimizer
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.stacked_optim import _SlicedStacked
from fugue.helpers.training import JobSpec
from tests.unified_run import (
    assert_trained_alone,
    distance,
    job,
    train_alone,
    train_unified,
)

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

#: The four families of the thesis' appendix, plus SGD's coupled decay.
FAMILIES: dict[str, tuple[str, dict[str, Any]]] = {
    "sgd": ("sgd", {}),
    "sgd_momentum": ("sgd", {"momentum": 0.9}),
    "sgd_decay": ("sgd", {"weight_decay": 0.05}),
    "adam": ("adam", {}),
    "adamw": ("adamw", {}),
}
#: Where a zero gradient does hold the weights still: no momentum, no decay.
MASK_IS_ENOUGH = {"sgd"}


def _uneven(family: str) -> list[JobSpec]:
    """Member 0 finishes first and is dispatched for two more epochs."""
    kind, kwargs = FAMILIES[family]
    lr = 0.05 if kind == "sgd" else 5e-3
    return [job(i, kind, lr=lr, epochs=e, **kwargs) for i, e in enumerate((1, 2, 3))]


@pytest.mark.parametrize("family", FAMILIES)
def test_a_finished_member_stays_where_its_budget_left_it(family: str) -> None:
    """Each member against training alone for its own number of epochs: the ones that
    finish early must not move again, and the rest must not notice."""
    jobs = _uneven(family)
    assert_trained_alone(train_unified(jobs), jobs)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_mask_alone_does_not_freeze(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The premise of the fix, and what gives the test above its teeth: without
    ``freeze_sub`` the finished member drifts, in every family but plain SGD."""
    monkeypatch.setattr(_SlicedStacked, "freeze_sub", lambda self, i: None)
    jobs = _uneven(family)
    run = train_unified(jobs)
    drift = distance(run.final[0], train_alone(jobs[0], run, 0))
    if family in MASK_IS_ENOUGH:
        assert drift < 1e-8
    else:
        assert drift > 1e-5
    # The one that trains to the end is right either way.
    assert distance(run.final[2], train_alone(jobs[2], run, 2)) < 1e-8


def test_statistics_need_their_own_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither the mask nor the lr reaches BatchNorm, whose buffers are written by the
    forward: without the gate a finished member goes on absorbing batches."""
    monkeypatch.setattr(MultiModel, "close_stat_gates", lambda self, i: None)
    jobs = _uneven("adamw")
    run = train_unified(jobs)
    alone = train_alone(jobs[0], run, 0)
    assert distance(run.final[0], alone) < 1e-8
    assert distance(run.final[0], alone, statistics=True) > 1e-3
