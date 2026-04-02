"""
Data splitting utilities for cross-validation and holdout experiments.

Provides deterministic, reproducible data splits for:
- K-fold cross validation (kfold)
- Train/validation holdout (holdout)
- Fixed splits (fixed) - uses default dataset train/test split
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from torch.utils.data import Subset


@dataclass(frozen=True)
class SplitSpec:
    """
    Specification for how to split a dataset.

    Attributes:
        kind: Split strategy - 'fixed', 'kfold', or 'holdout'
        split_id: Fold index (kfold) or trial id (holdout) for reproducibility
        seed: Random seed for deterministic shuffling
        k: Number of folds (only for kfold)
        holdout: Fraction of data for validation (only for holdout)
    """

    kind: str = "fixed"  # "fixed" | "kfold" | "holdout"
    split_id: int = 0  # fold_id o trial_id
    seed: int = 0  # to reproduce the split
    k: int = 5  # only for kfold
    holdout: float = 0.2  # only for holdout, fraction for validation


class Splitter:
    """Static utilities for creating dataset splits."""

    @staticmethod
    def make_split(dataset, spec: SplitSpec) -> tuple[Subset | None, Subset | None]:
        """
        Create train and validation subsets based on the split specification.

        Args:
            dataset: PyTorch dataset to split
            spec: SplitSpec defining the split strategy and parameters

        Returns:
            Tuple of (train_subset, val_subset). For 'fixed' returns (None, None) to use default split
        """
        kind = (spec.kind or "fixed").lower()
        if kind == "fixed":
            return None, None

        n = len(dataset)
        idx = np.arange(n)
        rng = np.random.default_rng(spec.seed)
        rng.shuffle(idx)
        match kind:
            case "holdout":
                n_val = int(n * spec.holdout)
                val_idx = idx[:n_val]
                train_idx = idx[n_val:]
                return Subset(dataset, train_idx.tolist()), Subset(
                    dataset, val_idx.tolist()
                )
            case "kfold":
                k = int(spec.k)
                if k <= 1:
                    raise ValueError("k must be >= 2 for kfold")

                fold = int(spec.split_id) % k
                fold_sizes = np.full(k, n // k, dtype=int)
                fold_sizes[: (n % k)] += 1

                # offsets
                starts = np.cumsum(np.concatenate([[0], fold_sizes[:-1]]))
                start = int(starts[fold])
                end = start + int(fold_sizes[fold])

                val_idx = idx[start:end]
                train_idx = np.concatenate([idx[:start], idx[end:]])

                return Subset(dataset, train_idx.tolist()), Subset(
                    dataset, val_idx.tolist()
                )
            case _:
                raise ValueError(f"Split kind not supported: {spec.kind}")
