"""
Data splitting utilities for cross-validation and holdout experiments.

Provides deterministic, reproducible data splits for:
- K-fold cross validation (kfold)
- Train/validation holdout (holdout)
- Fixed splits (fixed) - uses default dataset train/test split

Registered by ``kind`` like everything else the tool can be extended with, so a
workload from a plugin can bring the split it needs — stratified, temporal,
grouped — instead of editing this file. See :func:`register_split`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
from torch.utils.data import Subset


@dataclass(frozen=True)
class SplitSpec:
    """
    Specification for how to split a dataset.

    Two independent axes, which is why ``train_frac`` is not another ``kind``:

    * ``kind`` is how the data is *partitioned* — the three are alternatives,
      you pick one.
    * ``train_frac`` is how much of the resulting training side is *used*. It
      composes with every kind, so a learning curve can be drawn over a fixed
      split, over a holdout or over each fold of a k-fold.

    Attributes:
        kind: Split strategy - 'fixed', 'kfold', or 'holdout'
        split_id: Fold index (kfold) or trial id (holdout) for reproducibility
        seed: Random seed for deterministic shuffling
        k: Number of folds (only for kfold)
        holdout: Fraction of data for validation (only for holdout)
        train_frac: Fraction of the training side actually trained on, after
            the split. 1.0 is all of it. Expressing "train on a quarter of the
            data" as ``holdout=0.75`` would say it with the field that means
            *validation*, and could not be combined with a real holdout.
    """

    kind: str = "fixed"  # "fixed" | "kfold" | "holdout"
    split_id: int = 0  # fold_id o trial_id
    seed: int = 0  # to reproduce the split
    k: int = 5  # only for kfold
    holdout: float = 0.2  # only for holdout, fraction for validation
    train_frac: float = 1.0  # any kind: how much of the train side to use

    def same_partition_as(self, other: SplitSpec) -> bool:
        """Whether both specs cut the dataset the same way.

        Not ``==``: ``split_id`` is a fold index for kfold and a bare
        identifier for the kinds that ignore it, and workloads mint one per job
        regardless — HPO gives every trial its own. Comparing whole specs
        therefore answered "different partition" for K trials that share one,
        which is how the unified model's shared-DataLoader fast path came to be
        unreachable for every HPO experiment: K loaders over identical subsets,
        K sets of worker processes, and a stack of K identical batches per step.
        """
        if self.kind != other.kind:
            return False
        if self.kind in _ID_BLIND:
            return replace(self, split_id=0) == replace(other, split_id=0)
        return self == other


class Split(NamedTuple):
    """What a split produces.

    A NamedTuple so the ``train, val = make_split(...)`` unpacking at every
    call site keeps working, while the meaning of ``None`` has somewhere to be
    written down instead of being folklore: it means "what the dataset already
    provides" — its own train/test — not "empty".
    """

    train: Subset | None
    val: Subset | None


#: What a registered split does: ``(dataset, spec) -> (train, val)``.
type SplitFn = Callable[[Any, SplitSpec], tuple]

#: Registered ways of partitioning a dataset, by the ``kind`` that names them.
_SPLITS: dict[str, SplitFn] = {}


#: Kinds whose partition does not depend on ``split_id``. Registered here
#: rather than inferred, because only the split function knows which fields it
#: reads — and a caller asking "do these two specs produce the same partition?"
#: cannot find out by comparing the specs.
_ID_BLIND: set[str] = set()


def register_split(
    kind: str, *, ignores_split_id: bool = False
) -> Callable[[SplitFn], SplitFn]:
    """Register a way of partitioning a dataset under ``kind``.

    ``ignores_split_id`` declares that this kind produces the same partition
    for every ``split_id``, which is what :meth:`SplitSpec.same_partition_as`
    reads. It matters because workloads mint a distinct ``split_id`` per job as
    an identifier — HPO gives every trial its own — so two jobs that share a
    partition can carry specs that are unequal, and a caller comparing specs
    concludes they do not.

    The last extension point that was not one. A workload decides which split
    each of its jobs gets, so a workload from a plugin needing a split this
    file does not have — stratified, temporal, grouped — had to edit this file:
    the one place the promise of "never touch the core" broke.

    The function takes ``(dataset, spec)`` and returns ``(train, val)``, either
    of which may be None to mean the dataset's own. ``train_frac`` is applied
    afterwards by :meth:`Splitter.make_split`, so a new kind does not implement
    it and cannot forget to.
    """

    def wrap(fn: SplitFn) -> SplitFn:
        if kind in _SPLITS:
            raise ValueError(f"split kind {kind!r} is already registered")
        _SPLITS[kind] = fn
        if ignores_split_id:
            _ID_BLIND.add(kind)
        return fn

    return wrap


def split_kinds() -> list[str]:
    """Every registered ``kind``, in registration order."""
    return list(_SPLITS)


def _shuffled_indices(n: int, seed: int) -> np.ndarray:
    idx = np.arange(n)
    np.random.default_rng(seed).shuffle(idx)
    return idx


@register_split("fixed", ignores_split_id=True)
def _fixed_split(dataset: Any, spec: SplitSpec) -> Split:
    """The dataset's own train/test, uncut."""
    return Split(None, None)


@register_split("holdout", ignores_split_id=True)
def _holdout_split(dataset: Any, spec: SplitSpec) -> Split:
    """A random ``holdout`` fraction for validation, the rest for training."""
    n = len(dataset)
    idx = _shuffled_indices(n, spec.seed)
    n_val = int(n * spec.holdout)
    return Split(
        Subset(dataset, idx[n_val:].tolist()), Subset(dataset, idx[:n_val].tolist())
    )


@register_split("kfold")
def _kfold_split(dataset: Any, spec: SplitSpec) -> Split:
    """Fold ``split_id`` of ``k`` for validation, the other folds for training."""
    k = int(spec.k)
    if k <= 1:
        raise ValueError("k must be >= 2 for kfold")

    n = len(dataset)
    idx = _shuffled_indices(n, spec.seed)
    fold = int(spec.split_id) % k
    fold_sizes = np.full(k, n // k, dtype=int)
    fold_sizes[: (n % k)] += 1

    # offsets
    starts = np.cumsum(np.concatenate([[0], fold_sizes[:-1]]))
    start = int(starts[fold])
    end = start + int(fold_sizes[fold])

    val_idx = idx[start:end]
    train_idx = np.concatenate([idx[:start], idx[end:]])
    return Split(Subset(dataset, train_idx.tolist()), Subset(dataset, val_idx.tolist()))


class Splitter:
    """Static utilities for creating dataset splits."""

    @staticmethod
    def resolve(train_ds, test_ds, spec: SplitSpec) -> tuple[Any, Any]:
        """``(train, val)`` a job trains and validates on, never None.

        The split decides; where it leaves a side to "what the dataset already
        provides" (``fixed``, and the validation side of any split that only
        cuts the training side), that is the dataset's own train and **test**.
        Every executor used to fill the gap with the training set instead, so
        under ``fixed`` the reported validation metrics were training metrics.
        A dataset that ships no separate test (``test_ds`` None) validates on
        what it trains on, which is the only thing left.
        """
        train, val = Splitter.make_split(train_ds, spec)
        if train is None:
            train = train_ds
        if val is None:
            val = test_ds if test_ds is not None else train
        return train, val

    @staticmethod
    def make_split(dataset, spec: SplitSpec) -> Split:
        """
        Create train and validation subsets based on the split specification.

        Args:
            dataset: PyTorch dataset to split
            spec: SplitSpec defining the split strategy and parameters

        Returns:
            :class:`Split`, which still unpacks as ``(train, val)``. ``None``
            means "use what the dataset already provides": for 'fixed' both are
            None, and a train side subsampled by ``train_frac`` still leaves
            the validation side as the dataset's own.
        """
        kind = (spec.kind or "fixed").lower()
        if kind not in _SPLITS:
            known = ", ".join(split_kinds())
            raise ValueError(
                f"Split kind not supported: {spec.kind}. Registered: {known}"
            )
        train, val = _SPLITS[kind](dataset, spec)
        # Applied here and not in the kinds: how much of the training side gets
        # used is a second axis over any of them.
        return Split(Splitter._subsample(dataset, train, spec), val)

    @staticmethod
    def _subsample(dataset, train: Subset | None, spec: SplitSpec) -> Subset | None:
        """Keep ``train_frac`` of the training side, deterministically.

        Applied after the partition, whatever the kind was: the learning-curve
        axis is orthogonal to how the data was cut, so it composes instead of
        multiplying the kinds by one variant each.

        ``None`` in and ``train_frac == 1`` out keeps the "use the dataset's
        own split" answer untouched — nothing changes for a run that does not
        ask for this.
        """
        frac = float(spec.train_frac)
        # Checked before the "nothing to do" shortcut: a spec written in
        # percentages (train_frac=25) would otherwise train on everything and
        # record 25.0 for every point of a curve that came out flat.
        if not 0.0 < frac <= 1.0:
            raise ValueError(f"train_frac must be in (0, 1], got {spec.train_frac}")
        if frac == 1.0:
            return train
        base: Subset = (
            train if train is not None else Subset(dataset, list(range(len(dataset))))
        )
        n_keep = max(1, int(len(base) * frac))
        # Drawn from the same seed as the split it sits on, so the quarter a
        # learning-curve point trains on is the same quarter on every rerun.
        rng = np.random.default_rng(spec.seed)
        keep = rng.permutation(len(base))[:n_keep]
        return Subset(base, keep.tolist())
