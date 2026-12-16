"""Under AMP one loss scale serves the whole bucket: a sub-model that diverged
must not keep the others from training."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch
from torch.utils.data import TensorDataset

import fugue.strategies.unified_model as unified
from fugue.core.options import Features
from fugue.helpers.registries import DatasetBundle
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.unified_model import (
    UnifiedModelTrainer,
    _BucketState,
    _lockstep_epoch,
    _step_bucket,
)
from fugue.training.callbacks import ClockCallback
from fugue.training.trainer import JobSpec, Unit, UnitOptions

CPU = torch.device("cpu")
N, EPOCHS = 80, 12  # 10 batches per epoch, 120 steps


def _build(
    monkeypatch: pytest.MonkeyPatch,
    jobs: list[JobSpec],
    data: TensorDataset,
    model: Callable[..., torch.nn.Module],
    *,
    vectorized: bool,
    alone: bool = True,
) -> tuple[_BucketState, UnifiedModelTrainer]:
    """The bucket as the trainer builds it, under a CPU GradScaler (a CPU run
    has none of its own). ``alone`` False builds it for the bucket dispatcher,
    as beside another bucket."""
    monkeypatch.setattr(unified.Registries, "get_model", model)
    features = Features((("vf", vectorized), ("s", False), ("fl", True)))
    trainer = UnifiedModelTrainer(UnitOptions(num_workers=0), features)
    bundle = DatasetBundle(data, data, 3, (4,))
    monkeypatch.setattr(trainer, "load_data", lambda unit: bundle)
    s = cast(
        _BucketState,
        trainer.setup(Unit(tuple(jobs), tuple(range(len(jobs)))), alone=alone),
    )
    s.clock = ClockCallback()
    s.scaler = torch.amp.GradScaler("cpu")
    return s, trainer


def _jobs(lrs: tuple[float, ...], *, epochs: int, folds: bool = False) -> list[JobSpec]:
    return [
        JobSpec(
            job_id=f"j{i}",
            exp_id="demo",
            dataset="cifar10",
            model="mlp",
            batch_size=8,
            epochs=epochs,
            lr=lr,
            amp=True,
            optimizer="adamw",
            split=SplitSpec(kind="kfold", k=3, split_id=i) if folds else SplitSpec(),
        )
        for i, lr in enumerate(lrs)
    ]


def _bucket(
    monkeypatch: pytest.MonkeyPatch,
    *,
    vectorized: bool,
    folds: bool = False,
    lrs: tuple[float, ...] = (0.01, 0.01, 0.01),
    diverged: int | None = 1,
    lockstep: bool = True,
) -> _BucketState:
    """Three linear models, ``diverged`` with weights whose forward overflows
    whatever the scale."""
    built: list[torch.nn.Linear] = []

    def model(*a, **kw) -> torch.nn.Linear:
        net = torch.nn.Linear(4, 3)
        if len(built) == diverged:
            torch.nn.init.constant_(net.weight, 3e38)
        built.append(net)
        return net

    g = torch.Generator().manual_seed(0)
    data = TensorDataset(
        torch.randn(N, 4, generator=g) + 2, torch.randint(0, 3, (N,), generator=g)
    )
    s, _ = _build(
        monkeypatch,
        _jobs(lrs, epochs=EPOCHS, folds=folds),
        data,
        model,
        vectorized=vectorized,
        alone=lockstep,
    )
    return s


def _weights(s: _BucketState) -> list[torch.Tensor]:
    if s.multi._use_vmap:
        return list(s.multi._vparams["weight"].detach().clone())
    return [m.weight.detach().clone() for m in s.multi.models]  # type: ignore[union-attr,operator]


def _run(s: _BucketState, lockstep: bool) -> None:
    if lockstep:
        for epoch in range(s.jobs[0].epochs):
            _lockstep_epoch(s, CPU, epoch)
        return
    while not s.fully_done():
        _step_bucket(s, CPU, True)


@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize(
    "lockstep, folds, lrs",
    [
        (True, False, (0.01, 0.01, 0.01)),
        (False, False, (0.01, 0.01, 0.01)),
        (False, False, (0.01, 0.02, 0.03)),
        (False, True, (0.01, 0.01, 0.01)),
    ],
    ids=["lockstep", "dispatcher", "per-member-lr", "folds"],
)
def test_the_others_go_on_without_a_diverged_member(
    monkeypatch: pytest.MonkeyPatch,
    vectorized: bool,
    lockstep: bool,
    folds: bool,
    lrs: tuple[float, ...],
) -> None:
    s = _bucket(
        monkeypatch, vectorized=vectorized, folds=folds, lrs=lrs, lockstep=lockstep
    )
    before = _weights(s)
    _run(s, lockstep)
    after = _weights(s)

    assert list(s.diverged) == [1]
    # AdamW would otherwise decay it, with no gradient at all.
    assert torch.equal(after[1], before[1])
    for i in (0, 2):
        assert torch.isfinite(after[i]).all()
        assert not torch.allclose(after[i], before[i], atol=1e-2)
    assert s.scaler is not None and s.scaler.get_scale() >= 1.0


def test_a_healthy_bucket_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even after the scale fell for a reason that is gone: nobody's gradient
    is still overflowing, so there is nobody to take out."""
    s = _bucket(monkeypatch, vectorized=True, diverged=None)
    s.scaler = torch.amp.GradScaler("cpu", init_scale=0.5)
    _run(s, lockstep=True)
    assert s.diverged == {}
    assert s.scaler.get_scale() == 0.5


class _Scripted(torch.nn.Module):
    """Overflows on the forwards it is told to, and skips ``b`` on others."""

    def __init__(self, overflows=lambda n: False, skips=lambda n: False) -> None:
        super().__init__()
        self.a = torch.nn.Linear(4, 4)
        self.b = torch.nn.Linear(4, 4)
        self.head = torch.nn.Linear(4, 3)
        self.overflows, self.skips, self.calls = overflows, skips, 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        h = self.a(x)
        if not self.skips(self.calls):
            h = self.b(h)
        return self.head(h) * (float("inf") if self.overflows(self.calls) else 1.0)


def _scripted_bucket(
    monkeypatch: pytest.MonkeyPatch, models: list[_Scripted], epochs: int
) -> tuple[_BucketState, UnifiedModelTrainer]:
    left = iter(models)
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(
        torch.randn(N, 4, generator=g), torch.randint(0, 3, (N,), generator=g)
    )
    return _build(
        monkeypatch,
        _jobs((0.001,) * len(models), epochs=epochs),
        data,
        lambda *a, **kw: next(left),
        vectorized=False,
    )


def test_a_member_that_overflows_now_and_then_is_the_only_one_taken_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One batch in ten. The scale must not reach zero between looks: every
    gradient would turn NaN, and the whole bucket be taken out."""
    flaky = _Scripted(overflows=lambda n: n % 10 == 3)
    s, trainer = _scripted_bucket(
        monkeypatch, [_Scripted(), flaky, _Scripted()], epochs=200
    )
    _run(s, lockstep=True)
    assert list(s.diverged) == [1]
    assert s.scaler is not None and s.scaler.get_scale() >= 1.0

    s_out = s.out_at[1]
    # And its row says so: its own loss is finite on most batches.
    rows = unified._finalize(trainer, [s], {"total_time_s": 1.0})
    assert [row["early_stopped"] for row in rows] == [False, True, False]
    assert rows[0]["total_samples"] == 200 * N
    assert rows[1]["total_samples"] == s_out * 8
    assert rows[1]["epochs_run"] == s_out // 10


def test_diverging_after_its_own_budget_is_not_stopping_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = _bucket(monkeypatch, vectorized=True)
    s.out_at[1] = EPOCHS * 10 + 3  # done by then, only kept for the shape
    assert unified._trained(s, 1) == (EPOCHS * N, EPOCHS)


def test_one_bad_batch_under_a_lost_scale_takes_nobody_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    healthy = _Scripted(overflows=lambda n: n == 52)
    s, _ = _scripted_bucket(monkeypatch, [healthy, _Scripted()], epochs=EPOCHS)
    s.scaler = torch.amp.GradScaler("cpu", init_scale=2.0**-11)
    _run(s, lockstep=True)
    assert s.diverged == {}


def test_a_diverged_member_is_held_whatever_parameters_get_a_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layers skipped at random leave some gradients at None, so a held weight
    is tied to its parameter and not to a position."""
    odd = _Scripted(overflows=lambda n: True, skips=lambda n: n % 2 == 1)
    s, _ = _scripted_bucket(monkeypatch, [_Scripted(), odd], epochs=EPOCHS)
    before = {k: v.clone() for k, v in odd.state_dict().items()}
    _run(s, lockstep=True)
    assert list(s.diverged) == [1]
    for key, value in odd.state_dict().items():
        assert torch.equal(value, before[key]), key
