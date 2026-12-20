"""What a bucket does when its sub-models run out of steps, through the real
dispatcher step: nobody moves after finishing, whatever optimizer layout the
bucket chose.
"""

from __future__ import annotations

from typing import cast

import pytest
import torch
from torch.utils.data import TensorDataset

import fugue.strategies.unified_model as unified
from fugue.core.options import Features
from fugue.helpers.registries import DatasetBundle
from fugue.helpers.splitting import SplitSpec
from fugue.strategies.stacked_optim import _SlicedStacked
from fugue.strategies.unified_model import (
    UnifiedModelTrainer,
    _BucketState,
    _step_bucket,
)
from fugue.training.callbacks import ClockCallback
from fugue.training.trainer import JobSpec, Unit, UnitOptions

CPU = torch.device("cpu")


def _bucket(
    monkeypatch: pytest.MonkeyPatch,
    splits: list[SplitSpec],
    *,
    n: int,
    epochs: int = 3,
    vectorized: bool = True,
    alone: bool = True,
) -> _BucketState:
    """AdamW at its defaults: it moves a weight whose gradient is zero."""
    monkeypatch.setattr(
        unified.Registries, "get_model", lambda *a, **kw: torch.nn.Linear(4, 3)
    )
    g = torch.Generator().manual_seed(0)
    data = TensorDataset(
        torch.randn(n, 4, generator=g), torch.randint(0, 3, (n,), generator=g)
    )
    jobs = [
        JobSpec(
            job_id=f"j{i}",
            exp_id="demo",
            dataset="cifar10",
            model="mlp",
            batch_size=8,
            epochs=epochs,
            lr=0.01,
            amp=False,
            optimizer="adamw",
            split=split,
        )
        for i, split in enumerate(splits)
    ]
    features = Features((("vf", vectorized), ("s", False), ("fl", True)))
    trainer = UnifiedModelTrainer(UnitOptions(num_workers=0), features)
    bundle = DatasetBundle(data, data, 3, (4,))
    monkeypatch.setattr(trainer, "load_data", lambda unit: bundle)
    s = cast(
        _BucketState,
        trainer.setup(Unit(tuple(jobs), tuple(range(len(jobs)))), alone=alone),
    )
    s.clock = ClockCallback()
    return s


def _weights(s: _BucketState, i: int) -> torch.Tensor:
    if s.multi._use_vmap:
        return s.multi.get_sub_model_state(i)["weight"].detach().clone()
    return s.multi.models[i].weight.detach().clone()  # type: ignore[union-attr,operator]


def _run(buckets: list[_BucketState]) -> dict[tuple[int, int], torch.Tensor]:
    """Step the buckets in turns; each member's weights when it finished."""
    done: dict[tuple[int, int], torch.Tensor] = {}
    while not all(s.fully_done() for s in buckets):
        for b, s in enumerate(buckets):
            if s.fully_done():
                continue
            before = [_weights(s, i) for i in range(len(s.jobs))]
            _step_bucket(s, CPU, len(buckets) == 1)
            for i, t in enumerate(s.finish_times):
                if t is not None:
                    done.setdefault((b, i), before[i])
    return done


@pytest.mark.parametrize("vectorized", [True, False])
def test_a_fold_with_fewer_batches_is_frozen_when_it_finishes(
    monkeypatch: pytest.MonkeyPatch, vectorized: bool
) -> None:
    """Equal epochs, loaders of one and two batches: the epochs alone said the
    folds finish together, and the short one kept moving."""
    folds = [SplitSpec(kind="kfold", k=2, split_id=i) for i in range(2)]
    s = _bucket(monkeypatch, folds, n=31, vectorized=vectorized)
    assert sorted(len(tl) for tl in s.loaders) == [1, 2]
    assert isinstance(s.opt_fused, _SlicedStacked) == vectorized

    for (_, i), weights in _run([s]).items():
        assert torch.equal(_weights(s, i), weights)


def test_folds_with_equal_loaders_keep_the_single_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shape of every CV bucket in the campaign."""
    folds = [SplitSpec(kind="kfold", k=2, split_id=i) for i in range(2)]
    s = _bucket(monkeypatch, folds, n=32)
    assert not isinstance(s.opt_fused, _SlicedStacked)
    assert len(s.opt_fused.param_groups) == 1


def test_a_collapsed_eager_bucket_finishes_beside_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without vmap a bucket that could run lockstep holds one param_group for
    all K, and the dispatcher indexed it by sub-model: IndexError."""
    buckets = [
        _bucket(
            monkeypatch,
            [SplitSpec()] * 2,
            n=32,
            epochs=e,
            vectorized=False,
            alone=False,
        )
        for e in (1, 2)
    ]
    assert all(len(s.opt_fused.param_groups) == 1 for s in buckets)
    for (b, i), weights in _run(buckets).items():
        assert torch.equal(_weights(buckets[b], i), weights)
