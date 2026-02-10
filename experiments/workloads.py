"""Workload generators for benchmark experiments."""

from __future__ import annotations

from typing import Dict, List

from helpers.hpo import search_space
from helpers.registries import Registries
from helpers.splitting import SplitSpec
from helpers.train_core import JobSpec


def _make_job(
    exp_id: str, job_id: str, split: SplitSpec, overrides: Dict = None
) -> JobSpec:
    """
    Create a JobSpec from experiment config with optional overrides.

    Internal helper to eliminate duplication across workload functions.
    """
    cfg = Registries.RUNS[exp_id]
    overrides = overrides or {}

    return JobSpec(
        job_id=job_id,
        exp_id=exp_id,
        dataset=cfg["dataset"],
        model=cfg["model"],
        batch_size=overrides.get("batch_size", cfg["batch_size"]),
        epochs=overrides.get("epochs", cfg["epochs"]),
        lr=overrides.get("lr", cfg["lr"]),
        split=split,
        amp=overrides.get("amp", cfg["amp"]),
    )


def training_jobs(exp_id: str, repeats: int = 3, split_seed: int = 0) -> List[JobSpec]:
    """
    Generate jobs for repeated training runs.

    Each repeat uses the same fixed split (full training set).
    Used for E01, E03, E07 experiments.
    """
    return [
        _make_job(
            exp_id=exp_id,
            job_id=f"{exp_id}_train_r{r}",
            split=SplitSpec(kind="fixed", seed=split_seed),
        )
        for r in range(repeats)
    ]


def cv_jobs(exp_id: str, k: int = 5, split_seed: int = 0) -> List[JobSpec]:
    """
    Generate jobs for K-fold cross validation.

    Each fold trains on K-1 folds and validates on 1 fold.
    Used for E02, E04 experiments.
    """
    return [
        _make_job(
            exp_id=exp_id,
            job_id=f"{exp_id}_fold{fold}",
            split=SplitSpec(kind="kfold", split_id=fold, seed=split_seed, k=k),
        )
        for fold in range(k)
    ]


def hpo_jobs(
    exp_id: str,
    search_type: str = "grid",
    n_trials: int = None,
    split_seed: int = 0,
    space: Dict[str, List] = None,
) -> List[JobSpec]:
    """
    Generate jobs for hyperparameter optimization.

    Args:
        exp_id: Experiment ID (e.g., "E05")
        space: Hyperparameter search space (overrides default if provided)
        search_type: "grid" or "random"
        n_trials: Number of trials for random search (ignored for grid)
        split_seed: Seed for data splitting

    Examples:
        # Grid search (exhaustive)
        hpo_jobs("E05", search_type="grid")  # 3×2 = 6 trials

        # Random search (sample n_trials)
        hpo_jobs("E05", search_type="random", n_trials=4)  # 4 random trials

        # Manual specification (backwards compatible)
        hpo_jobs("E05", space={"lr": [1e-3, 3e-4]})
    """
    cfg = Registries.RUNS[exp_id]
    space = space or cfg.get("search_space", {})

    if not space:
        raise ValueError(f"No HPO search space defined for experiment {exp_id}")

    trials = search_space(space, mode=search_type, n_trials=n_trials, seed=split_seed)
    return [
        _make_job(
            exp_id=exp_id,
            job_id=f"{exp_id}_{search_type}_t{tid}",
            split=SplitSpec(kind="holdout", split_id=tid, seed=split_seed, holdout=0.2),
            overrides=trial,
        )
        for tid, trial in enumerate(trials)
    ]
