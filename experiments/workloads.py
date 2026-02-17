"""Workload generators for benchmark experiments."""

from __future__ import annotations

from abc import ABC, abstractmethod
import itertools
from typing import Any

from helpers.registries import Registries
from helpers.splitting import SplitSpec
from helpers.training import JobSpec


class WorkloadStrategy(ABC):
    """Abstract base class for workload generation strategies."""

    @abstractmethod
    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate a list of jobs for the given experiment.

        Args:
            exp_id: Experiment ID (e.g., "E01")
            **kwargs: Strategy-specific parameters

        Returns:
            List of JobSpec instances
        """
        ...


    @staticmethod
    def _make_job(
        exp_id: str, job_id: str, split: SplitSpec, overrides: dict = None
    ) -> JobSpec:
        """
        Create a JobSpec from experiment config with optional overrides.

        Args:
            exp_id: Experiment ID (e.g., "E01")
            job_id: Unique job identifier
            split: SplitSpec defining data split strategy
            overrides: Optional dictionary of config overrides

        Returns:
            JobSpec instance with complete training configuration
        """
        cfg = Registries.RUNS[exp_id]
        overrides = overrides or {}
        batch_size = overrides.get("batch_size", cfg.get("batch_size"))
        epochs = overrides.get("epochs", cfg.get("epochs"))
        lr = overrides.get("lr", cfg.get("lr"))
        amp = overrides.get("amp", cfg.get("amp", False))

        if not batch_size or not epochs or not lr:
            raise ValueError(
                f"Missing required training config for experiment {exp_id}. "
                f"Got batch_size={batch_size}, epochs={epochs}, lr={lr}. "
                f"Please provide these in the registry or as overrides."
            )

        return JobSpec(
            job_id=job_id,
            exp_id=exp_id,
            dataset=cfg["dataset"],
            model=cfg["model"],
            batch_size=batch_size,
            epochs=epochs,
            lr=lr,
            split=split,
            amp=amp,
        )


class TrainingWorkload(WorkloadStrategy):
    """Generate jobs for repeated training runs."""

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate jobs for repeated training runs. Each repeat uses the same fixed split (full training set).

        Args:
            exp_id: Experiment ID (e.g., "E01")

        Returns:
            List of JobSpec instances for each repeat
        """
        cfg = Registries.RUNS[exp_id]
        repeats = cfg.get("repeats")
        if not repeats:
            raise ValueError(f"Missing 'repeats' parameter for training workload in experiment {exp_id}")

        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_train_r{r}",
                split=SplitSpec(kind="fixed"),
            )
            for r in range(repeats)
        ]


class CVWorkload(WorkloadStrategy):
    """Generate jobs for K-fold cross validation."""

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate jobs for K-fold cross validation. Each fold trains on K-1 folds and validates on 1 fold.

        Args:
            exp_id: Experiment ID (e.g., "E10")
            **kwargs: Optional 'split_seed' (int, default=0)

        Returns:
            List of JobSpec instances for each fold
        """
        cfg = Registries.RUNS[exp_id]
        k = cfg.get("folds")
        if not k:
            raise ValueError(f"Missing 'folds' parameter for CV workload in experiment {exp_id}")

        split_seed = kwargs.get("split_seed", 0)
        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_fold{fold}",
                split=SplitSpec(kind="kfold", split_id=fold, seed=split_seed, k=k),
            )
            for fold in range(k)
        ]


class HPOWorkload(WorkloadStrategy):
    """Generate jobs for hyperparameter optimization."""

    @staticmethod
    def _search_space(
        space: dict[str, list[Any]],
    ) -> list[dict[str, Any]]:
        """
        Unified hyperparameter search generator using Cartesian product.

        Args:
            space: Mapping parameter names to list of possible values

        Returns:
            List of parameter dictionaries representing all combinations
        """
        keys = list(space.keys())
        values = list(space.values())
        combinations = itertools.product(*values)
        return [dict(zip(keys, comb)) for comb in combinations]

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate jobs for hyperparameter optimization.

        Args:
            exp_id: Experiment ID (e.g., "E05")
            **kwargs: Optional 'split_seed' (int, default=0)

        Returns:
            List of JobSpec instances for each hyperparameter trial
        """
        cfg = Registries.RUNS[exp_id]
        space = cfg.get("search_space")
        if not space:
            raise ValueError(f"No HPO search space defined for experiment {exp_id}")
        
        split_seed = kwargs.get("split_seed", 0)
        trials = self._search_space(space)
        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_t{tid}",
                split=SplitSpec(kind="holdout", split_id=tid, seed=split_seed, holdout=0.2),
                overrides=trial,
            )
            for tid, trial in enumerate(trials)
        ]

