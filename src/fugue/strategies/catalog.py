"""The strategy catalog: what each execution strategy declares about itself.

Four slugs used to be spelled out in several places — the ``--exec`` choices, a
``match`` in the runner, the campaign's "does this one take a scheduler".
Adding a fifth meant finding all of them, and missing one failed quietly.

Now a strategy declares itself once, as a class whose attributes are the
declaration:

    @register_strategy
    class Mine(Strategy):
        slug = "mine"
        label = "Mine"
        dispatcher = "my_package.mine:MineDispatcher"
        trainer = "my_package.mine:MineTrainer"

and everything else asks :data:`STRATEGIES`. Plugins loaded through
``$FUGUE_PLUGINS`` (see :mod:`helpers.registry`) register their own the same
way.

The catalog is torch-free: the code that runs a strategy is named by import
path and imported only when a run needs it, so ``fugue run --help`` and
``fugue list`` read every declaration for the price of a dict.

The slug is also the value written to the ``executor`` column of the master
CSVs. It is a data key, not a display string: renaming one orphans every run
already recorded under the old name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from fugue.helpers.registry import Registry, resolve
from fugue.helpers.safety import DEFAULT_SAFETY
from fugue.strategies.features import FeatureSet, Sweep

if TYPE_CHECKING:
    from fugue.strategies.base import Dispatcher
    from fugue.training.trainer import Trainer


class Strategy:
    """One execution strategy, declared by class attributes. Never instantiated.

    A subclass sets ``slug``, ``label``, ``dispatcher`` and ``trainer`` and
    overrides only the defaults that differ; :func:`register_strategy` checks
    the rest.

    A strategy has two roles, by composition: its *dispatcher* runs in the
    launching process and decides how a group's jobs are spread (one at a
    time, a process each, an actor pool, stacked into one model); its
    *trainer* runs wherever they train and trains them, inheriting the common
    steps of :class:`~training.trainer.Trainer`.
    """

    #: What ``--exec`` accepts and what the ``executor`` column records.
    slug: ClassVar[str] = ""
    #: What the CLI calls the strategy in its help.
    label: ClassVar[str] = ""
    #: The :class:`~strategies.base.Dispatcher` that spreads a group's jobs, or
    #: its ``"module:Class"``, resolved on first use.
    dispatcher: ClassVar[str | type] = ""
    #: The :class:`~training.trainer.Trainer` that trains them, or its
    #: ``"module:Class"``, resolved on first use (see :meth:`load_trainer`).
    trainer: ClassVar[str | type] = ""
    #: The reference the speedup is computed against. Exactly one strategy.
    baseline: ClassVar[bool] = False
    #: Runs jobs concurrently. Every strategy but the baseline; derived from
    #: ``baseline`` unless a subclass says otherwise.
    parallel: ClassVar[bool]
    #: GPU metrics come from a group-level device monitor rather than per job.
    #: False only for the strategy that runs one job at a time.
    group_gpu_metrics: ClassVar[bool] = True
    #: Each job trains in a process of its own, concurrently with the others
    #: (MPS clients, Ray actors): the group's steady-state memory is the sum of
    #: its jobs'. False where one process trains every job -- one at a time
    #: (the baseline) or all at once (the unified model) -- and the group's is
    #: the largest any job recorded.
    process_per_job: ClassVar[bool] = False
    #: Accepts ``--scheduler``; sweeping it for anything else duplicates runs.
    #: The choices themselves live in ``options["scheduler"]`` — slug to display
    #: name — so the CLI, the tables and the legend all read one list.
    supports_scheduler: ClassVar[bool] = False
    #: This strategy's :class:`~strategies.features.FeatureSet`, or its
    #: ``"module:attr"``: the flags it accepts, the signature they record, and
    #: the sweeps over them. Empty when it has no optional behaviour.
    features_target: ClassVar[str | FeatureSet] = ""
    #: Whether it declares any toggleable behaviour. Derived; costs no import.
    has_features: ClassVar[bool] = False
    #: Columns this strategy writes into ``master_groups.csv`` beyond the ones
    #: every run has. The schema is the union of what is registered — a column
    #: nobody else can produce does not belong in everybody's header.
    records: ClassVar[tuple[str, ...]] = ()
    #: Columns this strategy writes into ``master_individual.csv`` beyond the
    #: ones every job has — what its own machinery did with one job. Filled
    #: from the per-job result dict; see ``helpers.artifacts.RunRecord.job_row``.
    records_job: ClassVar[tuple[str, ...]] = ()
    options: ClassVar[dict[str, Any]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "parallel" not in cls.__dict__:
            cls.parallel = not cls.baseline
        cls.has_features = bool(cls.features_target)

    @classmethod
    def features(cls) -> FeatureSet | None:
        """This strategy's command-line surface, imported on first use."""
        if not cls.features_target:
            return None
        loaded = resolve(cls.features_target)
        assert isinstance(loaded, FeatureSet)
        return loaded

    @classmethod
    def load(cls) -> type[Dispatcher]:
        """The dispatcher class, imported on first use."""
        return resolve(cls.dispatcher)

    @classmethod
    def load_trainer(cls) -> type[Trainer]:
        """The trainer class, imported on first use, told which strategy it
        belongs to."""
        trainer: type[Trainer] = resolve(cls.trainer)
        check_reasons(trainer)
        trainer.strategy = cls
        return trainer


Strategy.parallel = True


def check_reasons(trainer: type[Trainer]) -> None:
    """Fail unless ``trainer`` says why it overrides each step it overrides.

    A departure from the common path is how the asymmetries between
    strategies went unnoticed before (a decision taken for one never reached
    the others), so one is only accepted with its reason written next to it.
    A reason for a step the trainer does not override is refused too: it
    would document a departure that does not happen.
    """
    overridden = set(trainer.overridden())
    declared = set(trainer.reasons)
    problems = []
    if missing := [s for s in trainer.STEPS if s in overridden - declared]:
        problems.append(f"overrides {missing} without a reason in `reasons`")
    if stale := sorted(declared - overridden):
        problems.append(f"gives reasons for {stale}, which it does not override")
    if problems:
        raise TypeError(f"{trainer.__qualname__} " + "; ".join(problems))


#: Every registered strategy, by slug, in registration order — the order of
#: the ``--exec`` choices.
STRATEGIES: Registry[type[Strategy]] = Registry("executor")


def register_strategy[S: type[Strategy]](cls: S) -> S:
    """Class decorator adding a :class:`Strategy` declaration to the catalog.

    Rejects a declaration missing what every strategy must say, and a slug
    that is already taken.
    """
    missing = [
        a for a in ("slug", "label", "dispatcher", "trainer") if not getattr(cls, a)
    ]
    if missing:
        raise TypeError(f"strategy {cls.__name__} does not declare {missing}")
    STRATEGIES.register(cls.slug, cls)
    return cls


def get_strategy(slug: str) -> type[Strategy]:
    """The declaration registered under ``slug``."""
    return STRATEGIES.get(slug)


def strategy_slugs() -> list[str]:
    """Registration order."""
    return STRATEGIES.names()


def slug_for(cls: type) -> str:
    """The slug a dispatcher class is registered under.

    Matched by import path, so asking costs no import of the other strategies.
    Each strategy used to spell its own slug out as the prefix of every group
    id it wrote, and the copies drifted.
    """
    target = f"{cls.__module__}:{cls.__qualname__}"
    for strategy in STRATEGIES.values():
        if strategy.dispatcher is cls or strategy.dispatcher == target:
            return strategy.slug
    return cls.__name__.lower()


def recorded_columns() -> list[str]:
    """Every extra column the registered executors write, in registry order."""
    columns: list[str] = []
    for strategy in STRATEGIES.values():
        columns += [c for c in strategy.records if c not in columns]
    return columns


def recorded_job_columns() -> list[str]:
    """Every per-job column the registered executors write, in registry order."""
    columns: list[str] = []
    for strategy in STRATEGIES.values():
        columns += [c for c in strategy.records_job if c not in columns]
    return columns


def default_scheduler(slug: str) -> str:
    """The scheduler this strategy uses when nobody names one.

    Its own first choice, not a literal: ``"fifo"`` was the default in the
    campaign, in the CLI and in every Cell, so a strategy registering
    ``{"greedy", "priority"}`` was handed a scheduler it never declared — and
    wrote it into the CSV.
    """
    strategy = get_strategy(slug)
    options = (
        strategy.options.get("scheduler", {}) if strategy.supports_scheduler else {}
    )
    return next(iter(options), "")


def scheduler_choices() -> dict[str, str]:
    """Scheduler slug → display name, across every strategy that takes one."""
    choices: dict[str, str] = {}
    for strategy in STRATEGIES.where(supports_scheduler=True):
        choices.update(strategy.options.get("scheduler", {}))
    return choices


def baseline_slug() -> str:
    """The strategy speedups are measured against."""
    for strategy in STRATEGIES.where(baseline=True):
        return strategy.slug
    raise RuntimeError("no strategy is registered as the baseline")


def parallel_slugs() -> list[str]:
    """Every strategy that runs jobs concurrently: all but the baseline."""
    return [strategy.slug for strategy in STRATEGIES.where(parallel=True)]


def feature_strategies() -> list[type[Strategy]]:
    """Every strategy that declares optional behaviour, in registry order."""
    return STRATEGIES.where(has_features=True)


def declared_sweeps(
    strategies: list[type[Strategy]] | None = None,
) -> list[tuple[type[Strategy], Sweep]]:
    """Every sweep the registered strategies declare, with the one that owns it.

    The owner is half the answer: resolving a ``--sweep`` name back to its
    declaration has to name the strategy the ladder belongs to.
    """
    declared = []
    for strategy in feature_strategies() if strategies is None else strategies:
        features = strategy.features()
        declared += [
            (strategy, sweep) for sweep in (features.sweeps if features else ())
        ]
    return declared


def sweep_names() -> list[str]:
    """Every sweep any registered strategy declares, deduplicated in order."""
    names: list[str] = []
    for _, sweep in declared_sweeps():
        if sweep.name not in names:
            names.append(sweep.name)
    return names


def build_dispatcher(
    slug: str,
    *,
    scheduler: str | None = None,
    features: Any = None,
    max_parallel: int | None = None,
    num_workers: int | None = None,
    vram_safety: float = DEFAULT_SAFETY,
    ram_safety: float = DEFAULT_SAFETY,
) -> Dispatcher:
    """Instantiate a strategy's dispatcher, passing only what it declares it takes."""
    strategy = get_strategy(slug)
    kwargs: dict[str, Any] = {
        "max_parallel": max_parallel,
        "num_workers": num_workers,
        "vram_safety": vram_safety,
        "ram_safety": ram_safety,
    }
    if strategy.supports_scheduler and scheduler is not None:
        kwargs["scheduler"] = scheduler
    if strategy.has_features and features is not None:
        kwargs["features"] = features
    dispatcher = strategy.load()(**kwargs)
    # The slug that was asked for, which is not always the one the class
    # resolves to: two declarations may share a dispatcher — a preconfigured
    # variant registered beside the strategy it wraps — and a run of the
    # variant must record its own name, not the other's.
    dispatcher._slug = strategy.slug
    return dispatcher


# ── Built-ins ────────────────────────────────────────────────────────────────
# The roles are named by import path so that reading the catalog costs
# nothing. Order matters: it is the order of the ``--exec`` choices.


@register_strategy
class Sequential(Strategy):
    slug = "seq"
    label = "Baseline"
    dispatcher = "fugue.strategies.sequential:SequentialDispatcher"
    trainer = "fugue.strategies.sequential:SequentialTrainer"
    baseline = True
    group_gpu_metrics = False


@register_strategy
class MPS(Strategy):
    slug = "mp"
    label = "MPS"
    dispatcher = "fugue.strategies.mps:MPSDispatcher"
    trainer = "fugue.strategies.mps:MPSTrainer"
    process_per_job = True


@register_strategy
class Ray(Strategy):
    slug = "ray"
    label = "Ray"
    dispatcher = "fugue.strategies.ray:RayDispatcher"
    trainer = "fugue.strategies.ray:RayTrainer"
    supports_scheduler = True
    process_per_job = True
    records = ("scheduler", "head_overhead_mb")
    options = {
        "scheduler": {
            "fifo": "FIFO",
            "asha": "ASHA",
            "median": "Median",
            "hyperband": "HB",
        },
    }


@register_strategy
class UnifiedModel(Strategy):
    slug = "unified_model"
    label = "Unified Model"
    dispatcher = "fugue.strategies.unified_model:UnifiedModelDispatcher"
    trainer = "fugue.strategies.unified_model:UnifiedModelTrainer"
    features_target = "fugue.strategies.unified_features:FEATURES"
    records = ("features",)
