"""Tests for helpers.splitting."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import TensorDataset

from fugue.helpers.splitting import SplitSpec, Splitter


def _ds(n: int = 100) -> TensorDataset:
    x = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(n, dtype=torch.long)
    return TensorDataset(x, y)


def test_fixed_returns_none_pair() -> None:
    train, val = Splitter.make_split(_ds(), SplitSpec(kind="fixed"))
    assert train is None and val is None


def test_holdout_partitions_correctly() -> None:
    ds = _ds(100)
    train, val = Splitter.make_split(ds, SplitSpec(kind="holdout", holdout=0.2, seed=7))
    assert train is not None and val is not None
    assert len(train) == 80
    assert len(val) == 20
    # disjoint
    assert set(train.indices).isdisjoint(set(val.indices))
    assert set(train.indices) | set(val.indices) == set(range(100))


def test_holdout_deterministic_for_seed() -> None:
    ds = _ds(50)
    a_train, a_val = Splitter.make_split(ds, SplitSpec(kind="holdout", seed=42))
    b_train, b_val = Splitter.make_split(ds, SplitSpec(kind="holdout", seed=42))
    assert a_train is not None and b_train is not None
    assert a_val is not None and b_val is not None
    assert a_train.indices == b_train.indices
    assert a_val.indices == b_val.indices


def test_kfold_partitions_full_dataset() -> None:
    ds = _ds(100)
    seen: list[int] = []
    for fold in range(5):
        _, val = Splitter.make_split(
            ds, SplitSpec(kind="kfold", k=5, split_id=fold, seed=0)
        )
        assert val is not None
        seen.extend(val.indices)
    assert sorted(seen) == list(range(100))


def test_kfold_handles_uneven_division() -> None:
    ds = _ds(103)
    sizes = []
    for fold in range(5):
        _, val = Splitter.make_split(
            ds, SplitSpec(kind="kfold", k=5, split_id=fold, seed=0)
        )
        assert val is not None
        sizes.append(len(val))
    # 103 / 5 = 20 rem 3 → three folds get 21, two get 20
    assert sum(sizes) == 103
    assert sorted(sizes) == [20, 20, 21, 21, 21]


def test_kfold_rejects_k_le_1() -> None:
    with pytest.raises(ValueError):
        Splitter.make_split(_ds(), SplitSpec(kind="kfold", k=1))


def test_unknown_kind_raises() -> None:
    with pytest.raises(ValueError):
        Splitter.make_split(_ds(), SplitSpec(kind="bogus"))
