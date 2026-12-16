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


# ── train_frac: the second axis, over any kind ───────────────────────────────


def test_train_frac_shrinks_the_training_side_of_a_fixed_split() -> None:
    """A fixed split has no train subset until a fraction is asked for."""
    train, val = Splitter.make_split(_ds(100), SplitSpec(kind="fixed", train_frac=0.25))
    assert train is not None and len(train) == 25
    # The validation side is still the dataset's own: subsampling the training
    # data must not invent a validation split that was not asked for.
    assert val is None


def test_train_frac_composes_with_kfold() -> None:
    """The fold is still the fold; only the training side gets smaller.

    This is what makes it a dimension rather than a kind: a learning curve over
    cross-validation needs both at once, and one enum cannot carry two answers.
    """
    ds = _ds(100)
    full_train, full_val = Splitter.make_split(ds, SplitSpec(kind="kfold", k=5, seed=0))
    half_train, half_val = Splitter.make_split(
        ds, SplitSpec(kind="kfold", k=5, seed=0, train_frac=0.5)
    )
    assert full_train is not None and half_train is not None
    assert len(full_train) == 80 and len(half_train) == 40
    assert full_val is not None and half_val is not None
    assert len(full_val) == len(half_val) == 20


def test_train_frac_is_deterministic_and_validated() -> None:
    ds = _ds(100)
    spec = SplitSpec(kind="fixed", train_frac=0.3, seed=7)
    first, _ = Splitter.make_split(ds, spec)
    second, _ = Splitter.make_split(ds, spec)
    assert first is not None and second is not None
    assert [first[i][1].item() for i in range(len(first))] == [
        second[i][1].item() for i in range(len(second))
    ]
    with pytest.raises(ValueError):
        Splitter.make_split(ds, SplitSpec(train_frac=0.0))


# ── register_split: a workload can bring its own partition ───────────────────


def test_a_registered_split_is_dispatched_to_and_gets_train_frac_for_free() -> None:
    """The extension point, from the outside.

    A temporal split — train on the first half, validate on the rest — is the
    kind of thing that used to require editing splitting.py. Registered, it is
    reached by ``kind`` and still gets ``train_frac`` applied to whatever it
    returns, because that axis is handled once, above every kind.
    """
    from torch.utils.data import Subset

    from fugue.helpers import splitting

    @splitting.register_split("test_temporal")
    def _temporal(dataset, spec):
        cut = len(dataset) // 2
        return splitting.Split(
            Subset(dataset, list(range(cut))),
            Subset(dataset, list(range(cut, len(dataset)))),
        )

    try:
        assert "test_temporal" in splitting.SPLITS.names()
        train, val = Splitter.make_split(
            _ds(100), SplitSpec(kind="test_temporal", train_frac=0.5)
        )
        assert train is not None and val is not None
        assert len(train) == 25  # half of the 50 the split handed over
        assert len(val) == 50
    finally:
        splitting.SPLITS.unregister("test_temporal")


# ── resolve: what a job trains and validates on ──────────────────────────────


def test_fixed_validates_on_the_datasets_test_not_its_train() -> None:
    """Every executor used to fill a fixed split's validation side with the
    training set, so its "validation" accuracy was training accuracy."""
    train_ds, test_ds = _ds(100), _ds(20)
    train, val, _ = Splitter.resolve(train_ds, test_ds, SplitSpec(kind="fixed"))
    assert train is train_ds
    assert val is test_ds


def test_a_split_that_cuts_validation_keeps_its_own() -> None:
    train_ds, test_ds = _ds(100), _ds(20)
    train, val, _ = Splitter.resolve(
        train_ds, test_ds, SplitSpec(kind="kfold", k=5, split_id=0, seed=0)
    )
    assert len(train) == 80 and len(val) == 20
    assert val is not test_ds


def test_fixed_with_a_train_fraction_still_validates_on_test() -> None:
    train_ds, test_ds = _ds(100), _ds(20)
    train, val, _ = Splitter.resolve(
        train_ds, test_ds, SplitSpec(kind="fixed", train_frac=0.25)
    )
    assert len(train) == 25
    assert val is test_ds


def test_no_test_split_holds_one_out_of_train() -> None:
    """A dataset without a test split used to validate on what it trained
    on; now a fixed split holds a ``holdout`` fraction out, disjoint."""
    train_ds = _ds(100)
    train, val, _ = Splitter.resolve(train_ds, None, SplitSpec(kind="fixed"))
    assert len(train) == 80 and len(val) == 20
    assert not set(train.indices) & set(val.indices)


def test_held_out_test_is_the_same_for_every_job() -> None:
    """Fixed by the spec's seed, not the job: every executor and repetition
    evaluates on the same rows."""
    a = Splitter.resolve(_ds(100), None, SplitSpec(kind="fixed", split_id=0))
    b = Splitter.resolve(_ds(100), None, SplitSpec(kind="fixed", split_id=7))
    assert a.val.indices == b.val.indices


def test_held_out_test_composes_with_a_train_fraction() -> None:
    train, val, _ = Splitter.resolve(
        _ds(100), None, SplitSpec(kind="fixed", train_frac=0.5)
    )
    assert len(train) == 40 and len(val) == 20


class _Augmented(torch.utils.data.Dataset):
    """A dataset that, like torchvision's, reads ``transform`` per item."""

    def __init__(self, n: int, transform) -> None:
        self.data = torch.arange(n, dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        return self.transform(self.data[i]), 0


def test_validation_and_train_metrics_read_through_test_transforms() -> None:
    """CV folds and training metrics used to go through the random crops of
    training; they read the same samples through the test-time transforms."""
    train_ds = _Augmented(100, lambda x: x + 1000)  # "augmented"
    test_ds = _Augmented(20, lambda x: x)  # test-time
    train, val, train_eval = Splitter.resolve(
        train_ds, test_ds, SplitSpec(kind="kfold", k=5, split_id=0, seed=0)
    )
    assert train[0][0] >= 1000  # training keeps its augmentation
    assert all(val[i][0] < 1000 for i in range(len(val)))
    assert all(train_eval[i][0] < 1000 for i in range(len(train_eval)))
    assert [int(train_eval[i][0]) for i in range(5)] == [
        int(train[i][0]) - 1000 for i in range(5)
    ]
    assert train_ds.data is train_eval.dataset.data  # a view, not a copy


def test_fixed_train_metrics_cover_the_whole_train_set_unaugmented() -> None:
    train_ds = _Augmented(50, lambda x: x + 1000)
    test_ds = _Augmented(10, lambda x: x)
    _, val, train_eval = Splitter.resolve(train_ds, test_ds, SplitSpec(kind="fixed"))
    assert val is test_ds
    assert len(train_eval) == 50 and train_eval[3][0] == 3


def test_kfold_with_a_train_fraction_still_reads_through_test_transforms() -> None:
    """kfold + train_frac nests a Subset in a Subset; both get re-pointed."""
    train_ds = _Augmented(100, lambda x: x + 1000)
    test_ds = _Augmented(20, lambda x: x)
    train, val, train_eval = Splitter.resolve(
        train_ds,
        test_ds,
        SplitSpec(kind="kfold", k=5, split_id=1, seed=0, train_frac=0.5),
    )
    assert len(train) == 40 and len(train_eval) == 40
    assert all(train_eval[i][0] < 1000 for i in range(len(train_eval)))
    assert all(val[i][0] < 1000 for i in range(len(val)))


def test_a_dataset_hiding_its_transform_is_reported() -> None:
    base = _Augmented(10, lambda x: x + 1000)
    wrapped = torch.utils.data.Subset(base, list(range(10)))
    with pytest.warns(UserWarning):
        Splitter.resolve(wrapped, _Augmented(5, lambda x: x), SplitSpec(kind="fixed"))


def test_a_split_kind_is_lower_cased_once_where_it_is_made() -> None:
    """Kinds were registered as given and looked up lower-cased, so the
    lookup and ``same_partition_as`` could disagree on "KFold" and "kfold"."""
    spec = SplitSpec(kind="KFold", k=3)
    assert spec.kind == "kfold"
    assert spec.same_partition_as(SplitSpec(kind="kfold", k=3))
    assert SplitSpec(kind="").kind == "fixed"


def test_a_split_registered_in_capitals_is_found_lower_cased() -> None:
    from fugue.helpers import splitting

    @splitting.register_split("TailCut")
    def _tail(dataset, spec):
        return None, None

    try:
        assert "tailcut" in splitting.SPLITS.names()
        train, val = Splitter.make_split(_ds(10), SplitSpec(kind="TAILCUT"))
        assert train is None and val is None
    finally:
        splitting.SPLITS.unregister("tailcut")
