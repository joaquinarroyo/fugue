"""Under AMP one loss scale serves the whole bucket: a sub-model that diverged
must not keep the others from training."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import TensorDataset

import fugue.core.executors.unified as unified
from fugue.core.executors.unified import _BucketState, _run_lockstep, _step_bucket
from fugue.core.executors.unified_features import UnifiedModelFeatures
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec

CPU = torch.device("cpu")
N, EPOCHS = 80, 12  # 10 batches per epoch, 120 steps


def _bucket(
    monkeypatch: pytest.MonkeyPatch,
    *,
    vectorized: bool,
    folds: bool = False,
    lrs: tuple[float, ...] = (0.01, 0.01, 0.01),
    diverged: int | None = 1,
) -> _BucketState:
    """Three linear models under a CPU GradScaler, ``diverged`` with weights
    whose forward overflows whatever the scale."""
    built: list[torch.nn.Linear] = []

    def model(*a, **kw) -> torch.nn.Linear:
        net = torch.nn.Linear(4, 3)
        if len(built) == diverged:
            torch.nn.init.constant_(net.weight, 3e38)
        built.append(net)
        return net

    monkeypatch.setattr(unified.Registries, "get_model", model)
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(
        torch.randn(N, 4, generator=g) + 2, torch.randint(0, 3, (N,), generator=g)
    )
    jobs = [
        JobSpec(
            job_id=f"j{i}",
            exp_id="E01",
            dataset="cifar10",
            model="mlp",
            batch_size=8,
            epochs=EPOCHS,
            lr=lr,
            amp=True,
            optimizer="adamw",
            split=SplitSpec(kind="kfold", k=3, split_id=i) if folds else SplitSpec(),
        )
        for i, lr in enumerate(lrs)
    ]
    s = _BucketState(
        jobs=jobs,
        seeds=list(range(len(jobs))),
        device=CPU,
        device_type="cpu",
        train_ds=data,
        test_ds=data,
        n_classes=3,
        in_shape=(4,),
        num_workers=0,
        features=UnifiedModelFeatures(vectorized_fwd=vectorized),
    )
    s.scaler = torch.amp.GradScaler("cpu")
    return s


def _weights(s: _BucketState) -> list[torch.Tensor]:
    if s.multi._use_vmap:
        return list(s.multi._vparams["weight"].detach().clone())
    return [m.weight.detach().clone() for m in s.multi.models]  # type: ignore[union-attr,operator]


def _run(s: _BucketState, lockstep: bool) -> None:
    if lockstep:
        _run_lockstep(s, CPU)
        return
    while not s.fully_done():
        _step_bucket(s, CPU, 0.0, True)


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
    s = _bucket(monkeypatch, vectorized=vectorized, folds=folds, lrs=lrs)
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
) -> _BucketState:
    left = iter(models)
    monkeypatch.setattr(unified.Registries, "get_model", lambda *a, **kw: next(left))
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(
        torch.randn(N, 4, generator=g), torch.randint(0, 3, (N,), generator=g)
    )
    s = _BucketState(
        jobs=[
            JobSpec(
                job_id=f"j{i}",
                exp_id="E01",
                dataset="cifar10",
                model="mlp",
                batch_size=8,
                epochs=epochs,
                lr=0.001,
                amp=True,
                optimizer="adamw",
                split=SplitSpec(),
            )
            for i in range(len(models))
        ],
        seeds=list(range(len(models))),
        device=CPU,
        device_type="cpu",
        train_ds=data,
        test_ds=data,
        n_classes=3,
        in_shape=(4,),
        num_workers=0,
        features=UnifiedModelFeatures(vectorized_fwd=False),
    )
    s.scaler = torch.amp.GradScaler("cpu")
    return s


def test_a_member_that_overflows_now_and_then_is_the_only_one_taken_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One batch in ten. The scale must not reach zero between looks: every
    gradient would turn NaN, and the whole bucket be taken out."""
    flaky = _Scripted(overflows=lambda n: n % 10 == 3)
    s = _scripted_bucket(monkeypatch, [_Scripted(), flaky, _Scripted()], epochs=200)
    _run(s, lockstep=True)
    assert list(s.diverged) == [1]
    assert s.scaler is not None and s.scaler.get_scale() >= 1.0

    s_out = s.out_at[1]
    # And its row says so: its own loss is finite on most batches.
    rows, _ = unified._finalize([s], 0, 1.0, CPU, None)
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
    s = _scripted_bucket(monkeypatch, [healthy, _Scripted()], epochs=EPOCHS)
    s.scaler = torch.amp.GradScaler("cpu", init_scale=2.0**-11)
    _run(s, lockstep=True)
    assert s.diverged == {}


def test_a_diverged_member_is_held_whatever_parameters_get_a_gradient(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layers skipped at random leave some gradients at None, so a held weight
    is tied to its parameter and not to a position."""
    odd = _Scripted(overflows=lambda n: True, skips=lambda n: n % 2 == 1)
    s = _scripted_bucket(monkeypatch, [_Scripted(), odd], epochs=EPOCHS)
    before = {k: v.clone() for k, v in odd.state_dict().items()}
    _run(s, lockstep=True)
    assert list(s.diverged) == [1]
    for key, value in odd.state_dict().items():
        assert torch.equal(value, before[key]), key
