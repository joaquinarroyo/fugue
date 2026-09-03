"""Workload generators for benchmark experiments.

A workload turns one experiment definition into the list of jobs that will be
run concurrently: committee members, CV folds, HPO trials, a heterogeneous
group. Which one an experiment uses is its ``type`` field, and the mapping from
that string to a class lives in the registry below rather than in a ``match``
in the runner — so a plugin can add a workload type without editing the core,
the CLI can list the types it accepts, and ``fugue validate`` can check a type
against what is actually registered.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fugue.helpers.splitting import SplitSpec
    from fugue.helpers.training import JobSpec

# Job building needs torch — through JobSpec, the model registry and the task
# kernels — but the metadata half of this module does not: job_count and
# model_dataset_pairs are what size a table and plan a layout, and figs/ reads
# them on every render. So the machinery is imported by the methods that build
# jobs, and reading a workload stays as cheap as reading its name.


_WORKLOADS: dict[str, type[WorkloadStrategy]] = {}


def register_workload(slug: str):
    """Class decorator registering a workload under the ``type`` it handles."""

    def wrap(cls: type[WorkloadStrategy]) -> type[WorkloadStrategy]:
        if slug in _WORKLOADS:
            raise ValueError(f"workload type {slug!r} is already registered")
        _WORKLOADS[slug] = cls
        return cls

    return wrap


def workload_slugs() -> list[str]:
    """The ``type`` values experiments may declare, in registration order."""
    return list(_WORKLOADS)


def scheduled_modes() -> tuple[str, ...]:
    """Workload types whose jobs are trials an executor should schedule.

    The figures partition their rows by this, because it is what decides what
    a plot series *is*: for these, an executor that schedules draws one series
    per scheduler, and for the rest the column is empty and there is nothing to
    split on. ``figs.plotter`` used to answer with two tuples written out by
    hand — so a workload registered from a plugin appeared in the comparisons
    that ask this registry and vanished from the two that did not.
    """
    return tuple(s for s in _WORKLOADS if _WORKLOADS[s].uses_trial_scheduler)


def unscheduled_modes() -> tuple[str, ...]:
    """The complement of :func:`scheduled_modes`, in registration order."""
    return tuple(s for s in _WORKLOADS if not _WORKLOADS[s].uses_trial_scheduler)


def recorded_job_columns() -> list[str]:
    """Every per-job column the registered workloads declare, in order.

    The individual half of what ``core.executors.registry.recorded_columns``
    does for groups: the schema is the union of what is registered, so a
    workload from a plugin gets its column without editing the writer.
    """
    columns: list[str] = []
    for cls in _WORKLOADS.values():
        columns += [c for c in cls.records if c not in columns]
    return columns


def workload_class(slug: str | None) -> type[WorkloadStrategy]:
    if slug not in _WORKLOADS:
        known = ", ".join(workload_slugs())
        raise ValueError(f"unknown workload type {slug!r}. Registered: {known}")
    return _WORKLOADS[slug]


def build_workload(slug: str | None) -> WorkloadStrategy:
    return workload_class(slug)()


def parse_search_space(tokens: list[str]) -> dict[str, list[Any]]:
    """``lr=0.1,0.01`` → ``{"lr": [0.1, 0.01]}``, numbers typed as numbers.

    Here rather than in the CLI because the shape of a search space is what
    HPOWorkload requires, and the workload is what builds its own config from
    the command line.
    """

    def _typed(raw: str) -> Any:
        for cast in (int, float):
            try:
                return cast(raw)
            except ValueError:
                continue
        return raw

    space: dict[str, list[Any]] = {}
    for token in tokens:
        key, sep, values = token.partition("=")
        if not sep or not values:
            raise SystemExit(
                f"fugue run: --search-space wants KEY=V1,V2, got {token!r}"
            )
        space[key] = [_typed(v) for v in values.split(",")]
    return space


class WorkloadStrategy(ABC):
    """Abstract base class for workload generation strategies."""

    #: Keys this workload needs on top of the training triple. What a workload
    #: demands at job-generation time is the workload's own business, so
    #: ``fugue validate`` asks instead of carrying a table of its own — that
    #: table went stale the moment somebody registered a fifth type.
    required_keys: tuple[str, ...] = ()

    #: Columns this workload adds to ``master_individual.csv``, filled from the
    #: ``extra`` it hands each job. Declared here for the same reason an
    #: executor declares its group columns: what distinguishes one job of a
    #: workload from another is the workload's knowledge, and without a channel
    #: for it the value survives only inside ``job_id`` as text.
    records: tuple[str, ...] = ()

    #: Whether this workload takes several models, each paired with its own
    #: dataset, rather than one of each. The CLI asks for this instead of
    #: testing for the ``multi_model`` slug.
    pairs_models_with_datasets: bool = False

    #: Whether its jobs are trials of one search, so an executor that can
    #: schedule them should. Asked instead of testing for the ``hpo`` slug,
    #: which is how one executor came to name a workload.
    uses_trial_scheduler: bool = False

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

    @classmethod
    def model_dataset_pairs(cls, cfg: dict[str, Any]) -> list[tuple[Any, Any]]:
        """The (model, dataset) pairs this experiment will train."""
        return [(cfg.get("model"), cfg.get("dataset"))]

    @classmethod
    def job_count(cls, cfg: dict[str, Any]) -> int:
        """How many jobs this experiment expands into, without building them.

        The layout simulator and the tables both need K, and neither wants to
        pay for job generation to get it. Asking the workload keeps the answer
        in one place: it was computed by hand in two others, and a workload
        added by a plugin was worth 0 in both.
        """
        raise NotImplementedError

    @classmethod
    def adhoc_config(cls, common: dict[str, Any], args: Any) -> dict[str, Any]:
        """Build a config for this workload from ``fugue run``'s flags.

        ``common`` carries what every workload shares — model, dataset and the
        training hyperparameters. This adds whatever else the workload needs,
        which is the same thing ``required_keys`` declares.

        The CLI used to do this with an if-chain over the four built-in slugs,
        so a fifth workload was accepted by ``--type`` and then handed a config
        missing its own required keys.
        """
        return dict(common)

    @classmethod
    def validate(cls, exp_id: str, cfg: dict[str, Any]) -> list[str]:
        """Problems with this experiment definition, as human-readable lines."""
        missing = [k for k in ("dataset", "model") if k not in cfg]
        missing += [k for k in cls.required_keys if not cfg.get(k)]
        # batch_size/epochs/lr may come from the top level or, for a sweep,
        # from the search space that overrides them per trial.
        space = cfg.get("search_space") or {}
        missing += [
            key
            for key in ("batch_size", "epochs", "lr")
            if not cfg.get(key) and not space.get(key)
        ]
        return [f"{exp_id}: missing {sorted(set(missing))}"] if missing else []

    @staticmethod
    def _make_job(
        exp_id: str,
        job_id: str,
        split: SplitSpec,
        overrides: dict[Any, Any] | None = None,
        compile: bool = False,
        extra: dict[str, Any] | None = None,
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
        from fugue.helpers.registries import Registries
        from fugue.helpers.tasks import get_task
        from fugue.helpers.training import JobSpec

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

        # Build optimizer_kwargs as tuple of pairs (hashable for frozen dataclass)
        opt_name = overrides.get("optimizer", cfg.get("optimizer", "adamw"))
        raw_opt_kw = overrides.get("optimizer_kwargs", cfg.get("optimizer_kwargs", {}))
        opt_kw = (
            tuple(raw_opt_kw.items())
            if isinstance(raw_opt_kw, dict)
            else tuple(raw_opt_kw)
        )
        task = overrides.get("task", cfg.get("task", "classification"))
        get_task(task)  # registered? better here than mid-training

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
            optimizer=opt_name,
            optimizer_kwargs=opt_kw,
            task=task,
            compile=compile,
            # Sorted so the same call builds the same frozen job twice, which
            # is what lets two of them compare equal.
            extra=tuple(sorted((extra or {}).items())),
        )


@register_workload("ensemble")
class EnsembleWorkload(WorkloadStrategy):
    """Generate jobs for ensemble / QBC runs."""

    required_keys = ("committee_size",)

    @classmethod
    def adhoc_config(cls, common: dict[str, Any], args: Any) -> dict[str, Any]:
        return {**common, "committee_size": args.k}

    @classmethod
    def job_count(cls, cfg: dict[str, Any]) -> int:
        return int(cfg.get("committee_size", 0))

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate jobs for ensemble committee. Each member uses the same fixed split (full training set).

        Args:
            exp_id: Experiment ID (e.g., "E01")

        Returns:
            List of JobSpec instances for each committee member
        """
        from fugue.helpers.registries import Registries
        from fugue.helpers.splitting import SplitSpec

        cfg = Registries.RUNS[exp_id]
        committee_size = cfg.get("committee_size")
        if not committee_size:
            raise ValueError(
                f"Missing 'committee_size' parameter for ensemble workload in experiment {exp_id}"
            )
        compile: bool = kwargs.get("compile", False)
        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_ens_s{s}",
                split=SplitSpec(kind="fixed"),
                compile=compile,
            )
            for s in range(committee_size)
        ]


@register_workload("cv")
class CVWorkload(WorkloadStrategy):
    """Generate jobs for K-fold cross validation."""

    required_keys = ("folds",)

    @classmethod
    def adhoc_config(cls, common: dict[str, Any], args: Any) -> dict[str, Any]:
        return {**common, "folds": args.k}

    @classmethod
    def job_count(cls, cfg: dict[str, Any]) -> int:
        return int(cfg.get("folds", 0))

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate jobs for K-fold cross validation. Each fold trains on K-1 folds and validates on 1 fold.

        Args:
            exp_id: Experiment ID (e.g., "E10")
            **kwargs: Optional 'split_seed' (int, default=0)

        Returns:
            List of JobSpec instances for each fold
        """
        from fugue.helpers.registries import Registries
        from fugue.helpers.splitting import SplitSpec

        cfg = Registries.RUNS[exp_id]
        k = cfg.get("folds")
        if not k:
            raise ValueError(
                f"Missing 'folds' parameter for CV workload in experiment {exp_id}"
            )

        split_seed = kwargs.get("split_seed", 0)
        compile: bool = kwargs.get("compile", False)
        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_fold{fold}",
                split=SplitSpec(kind="kfold", split_id=fold, seed=split_seed, k=k),
                compile=compile,
            )
            for fold in range(k)
        ]


@register_workload("multi_model")
class MultiModelWorkload(WorkloadStrategy):
    """Generate jobs for heterogeneous multi-model training.

    Replicates the multi-tenant cloud scenario from the UnifiedNN paper
    (Taki et al. 2024): a list of independent (model, dataset, hyperparameter)
    triples that share a GPU concurrently.  Each entry of ``cfg["models"]``
    becomes one ``JobSpec`` with a ``fixed`` split (full training set).
    """

    #: Its shape is a list, not the usual single (model, dataset), so both
    #: validation hooks are overridden rather than configured.
    _ENTRY_KEYS = ("name", "dataset", "batch_size", "epochs", "lr")

    @classmethod
    def job_count(cls, cfg: dict[str, Any]) -> int:
        return len(cfg.get("models") or [])

    pairs_models_with_datasets = True

    @classmethod
    def adhoc_config(cls, common: dict[str, Any], args: Any) -> dict[str, Any]:
        models, datasets = args.model, args.dataset
        if len(models) != len(datasets):
            raise SystemExit(
                "fugue run: --type multi_model pairs each --model with a "
                f"--dataset, got {len(models)} model(s) and "
                f"{len(datasets)} dataset(s)"
            )
        per_entry = {k: v for k, v in common.items() if k not in ("model", "dataset")}
        return {
            "models": [
                {"name": m, "dataset": d, **per_entry}
                for m, d in zip(models, datasets, strict=True)
            ]
        }

    @classmethod
    def model_dataset_pairs(cls, cfg: dict[str, Any]) -> list[tuple[Any, Any]]:
        return [(e.get("name"), e.get("dataset")) for e in cfg.get("models") or []]

    @classmethod
    def validate(cls, exp_id: str, cfg: dict[str, Any]) -> list[str]:
        entries = cfg.get("models") or []
        if not entries:
            return [f"{exp_id}: type 'multi_model' but no 'models' list"]
        return [
            f"{exp_id}: models[{i}] missing {key!r}"
            for i, entry in enumerate(entries)
            for key in cls._ENTRY_KEYS
            if key not in entry
        ]

    def generate_jobs(self, exp_id: str, **kwargs) -> list[JobSpec]:
        """
        Generate one JobSpec per entry of ``cfg["models"]``.

        Each model dict can override the standard hyperparameters
        (batch_size, epochs, lr, optimizer, optimizer_kwargs, task, amp).
        ``priority`` is accepted but ignored at this layer — present in the
        registry for downstream priority schedulers.
        """
        from fugue.helpers.registries import Registries
        from fugue.helpers.splitting import SplitSpec
        from fugue.helpers.training import JobSpec

        cfg = Registries.RUNS[exp_id]
        models = cfg.get("models")
        if not models:
            raise ValueError(
                f"Missing 'models' list for multi_model workload in experiment {exp_id}"
            )
        compile: bool = kwargs.get("compile", False)

        jobs: list[JobSpec] = []
        for idx, entry in enumerate(models):
            model_name = entry.get("name")
            dataset = entry.get("dataset")
            if not model_name or not dataset:
                raise ValueError(
                    f"Each entry in 'models' must specify 'name' and 'dataset' "
                    f"(experiment {exp_id}, index {idx})"
                )

            batch_size = entry.get("batch_size", cfg.get("batch_size"))
            epochs = entry.get("epochs", cfg.get("epochs"))
            lr = entry.get("lr", cfg.get("lr"))
            amp = entry.get("amp", cfg.get("amp", False))
            opt_name = entry.get("optimizer", cfg.get("optimizer", "adamw"))
            raw_opt_kw = entry.get("optimizer_kwargs", cfg.get("optimizer_kwargs", {}))
            task = entry.get("task", cfg.get("task", "classification"))

            if not batch_size or not epochs or lr is None:
                raise ValueError(
                    f"Missing batch_size/epochs/lr for entry {idx} of {exp_id}"
                )

            opt_kw = (
                tuple(raw_opt_kw.items())
                if isinstance(raw_opt_kw, dict)
                else tuple(raw_opt_kw)
            )

            jobs.append(
                JobSpec(
                    job_id=f"{exp_id}_m{idx}_{model_name}",
                    exp_id=exp_id,
                    dataset=dataset,
                    model=model_name,
                    batch_size=batch_size,
                    epochs=epochs,
                    lr=lr,
                    split=SplitSpec(kind="fixed"),
                    amp=amp,
                    optimizer=opt_name,
                    optimizer_kwargs=opt_kw,
                    task=task,
                    compile=compile,
                    # This workload builds its jobs itself — each entry brings
                    # its own model, dataset and hyperparameters, which is what
                    # ``_make_job`` cannot express. The ``extra`` channel is
                    # still wired, so a workload written from this one as a
                    # template can declare ``records`` and have it arrive.
                    extra=tuple(sorted((entry.get("extra") or {}).items())),
                )
            )
        return jobs


@register_workload("hpo")
class HPOWorkload(WorkloadStrategy):
    """Generate jobs for hyperparameter optimization."""

    required_keys = ("search_space",)
    uses_trial_scheduler = True

    @classmethod
    def adhoc_config(cls, common: dict[str, Any], args: Any) -> dict[str, Any]:
        if not args.search_space:
            raise SystemExit(
                "fugue run: --type hpo needs --search-space, e.g. "
                "--search-space lr=0.1,0.01 batch_size=64,128"
            )
        return {**common, "search_space": parse_search_space(args.search_space)}

    @classmethod
    def job_count(cls, cfg: dict[str, Any]) -> int:
        """The size of the grid: one trial per combination."""
        k = 1
        for values in (cfg.get("search_space") or {}).values():
            k *= len(values)
        return k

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
        from fugue.helpers.registries import Registries
        from fugue.helpers.splitting import SplitSpec

        cfg = Registries.RUNS[exp_id]
        space = cfg.get("search_space")
        if not space:
            raise ValueError(f"No HPO search space defined for experiment {exp_id}")

        split_seed = kwargs.get("split_seed", 0)
        compile: bool = kwargs.get("compile", False)
        trials = self._search_space(space)
        return [
            self._make_job(
                exp_id=exp_id,
                job_id=f"{exp_id}_t{tid}",
                split=SplitSpec(
                    kind="holdout", split_id=tid, seed=split_seed, holdout=0.2
                ),
                overrides=trial,
                compile=compile,
            )
            for tid, trial in enumerate(trials)
        ]
