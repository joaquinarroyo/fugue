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
