"""The strategy catalog: what each concurrency strategy declares about itself.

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

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar

from fugue.core.options import Features, Flag
from fugue.helpers.registry import Registry, resolve

if TYPE_CHECKING:
    from fugue.core.options import RunOptions
    from fugue.strategies.base import Dispatcher
    from fugue.training.trainer import Trainer


class Strategy:
    """One concurrency strategy, declared by class attributes. Never instantiated.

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
    #: The switches this strategy exposes through ``--features``, in the
    #: order its signature lists them. Empty when it has no optional behaviour.
    features: ClassVar[tuple[Flag, ...]] = ()
    #: Columns this strategy writes into ``master_groups.csv`` beyond the ones
    #: every run has. The schema is the union of what is registered — a column
    #: nobody else can produce does not belong in everybody's header.
    records: ClassVar[tuple[str, ...]] = ()
    #: Columns this strategy writes into ``master_individual.csv`` beyond the
    #: ones every job has — what its own machinery did with one job. Filled
    #: from the per-job result dict; see ``helpers.artifacts.RunRecord.job_row``.
    records_job: ClassVar[tuple[str, ...]] = ()
    #: Choices of the options this strategy takes, by option: for
    #: ``"scheduler"``, slug to display name, so the CLI, the tables and the
    #: legend all read one list. A strategy that does not list an option does
    #: not take it: sweeping ``--scheduler`` for it would duplicate runs.
    options: ClassVar[dict[str, Any]] = {}
    #: ``"module:function"`` (or the function) that records, once before a
    #: campaign starts, whatever :attr:`teardown` will need to put back:
    #: ``prepare(gpu_index) -> state``. The state is opaque to the campaign,
    #: kept by slug and handed back. Empty when the teardown needs nothing.
    prepare: ClassVar[str | Callable[..., Any]] = ""
    #: ``"module:function"`` (or the function) that undoes what a run of this
    #: strategy leaves on the machine when its cell is killed before it can
    #: clean up: ``teardown(gpu_index, state)``, with what :attr:`prepare`
    #: returned (None without one). It must be a no-op when there is nothing
    #: to undo — the campaign calls every declared one after a killed cell.
    #: Empty when nothing outlives a run (MPS's daemon and compute mode do).
    teardown: ClassVar[str | Callable[..., None]] = ""
    #: ``"module:function"`` (or the function) that ``fugue profile`` calls to
    #: measure what this strategy costs beyond a plain training process, as
    #: ``measure(configs, args, profiles, host, with_margin)``, writing the
    #: fields its dispatcher reads into ``profiles`` and ``host``. Empty when
    #: the shared per-process measurements are all it reads.
    measure: ClassVar[str | Callable[..., None]] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "parallel" not in cls.__dict__:
            cls.parallel = not cls.baseline

    @classmethod
    def takes(cls, option: str) -> bool:
        """Whether this strategy takes ``option`` (it lists its choices)."""
        return bool(cls.options.get(option))

    @classmethod
    def effective(cls, opts: RunOptions) -> Features:
        """This strategy's switches as a run with ``opts`` uses them.

        The one normalisation: what was asked for (``opts.features``), the
        declared default for every key left out, then :meth:`normalise`. The
        signature the run records and the one ``--resume`` looks for are both
        read off this, so they cannot disagree.
        """
        values = {
            flag.key: bool(opts.features.get(flag.key, flag.default))
            for flag in cls.features
        }
        values = cls.normalise(values, opts)
        return Features(tuple((flag.key, values[flag.key]) for flag in cls.features))

    @classmethod
    def normalise(cls, values: dict[str, bool], opts: RunOptions) -> dict[str, bool]:
        """Settle switches that depend on each other or on the run (e.g. one
        that cannot be combined with compiling). Identity by default."""
        return values

    @classmethod
    def load(cls) -> type[Dispatcher]:
        """The dispatcher class, imported on first use."""
        return resolve(cls.dispatcher)

    @classmethod
    def load_trainer(cls) -> type[Trainer]:
        """The trainer class, imported on first use, its overrides checked."""
        trainer: type[Trainer] = resolve(cls.trainer)
        check_reasons(trainer)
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
#: Matched exactly, not lower-cased: a slug is the ``executor`` column and
#: ``--resume`` compares it as written.
STRATEGIES: Registry[type[Strategy]] = Registry("strategy", normalize=str)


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
    return STRATEGIES.union("records")


def recorded_job_columns() -> list[str]:
    """Every per-job column the registered executors write, in registry order."""
    return STRATEGIES.union("records_job")


def default_scheduler(slug: str) -> str:
    """The scheduler this strategy uses when nobody names one.

    Its own first choice, not a literal: ``"fifo"`` was the default in the
    campaign, in the CLI and in every cell, so a strategy registering
    ``{"greedy", "priority"}`` was handed a scheduler it never declared — and
    wrote it into the CSV.
    """
    strategy = get_strategy(slug)
    return next(iter(strategy.options.get("scheduler", {})), "")


def scheduler_choices() -> dict[str, str]:
    """Scheduler slug → display name, across every strategy that takes one."""
    choices: dict[str, str] = {}
    for strategy in STRATEGIES.values():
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
    return [s for s in STRATEGIES.values() if s.features]


def prepare_gpu(gpu_index: int) -> dict[str, Any]:
    """Run every declared :attr:`Strategy.prepare`, once before a campaign:
    each strategy's state, by slug, for :func:`release_gpu` to hand back."""
    return {
        strategy.slug: resolve(strategy.prepare)(gpu_index)
        for strategy in STRATEGIES.values()
        if strategy.prepare
    }


def release_gpu(gpu_index: int, states: Mapping[str, Any] | None = None) -> None:
    """Run every declared :attr:`Strategy.teardown`: what the campaign calls
    after a cell it had to kill, which could not clean up after itself."""
    for strategy in STRATEGIES.values():
        if strategy.teardown:
            resolve(strategy.teardown)(gpu_index, (states or {}).get(strategy.slug))


def build_dispatcher(slug: str, opts: RunOptions | None = None) -> Dispatcher:
    """Instantiate a strategy's dispatcher for a run with ``opts``, passing
    only what the strategy declares it takes."""
    from fugue.core.options import RunOptions

    strategy = get_strategy(slug)
    opts = opts or RunOptions(executor=slug)
    kwargs: dict[str, Any] = {
        "max_parallel": opts.max_parallel,
        "num_workers": opts.num_workers,
        "vram_safety": opts.vram_safety,
        "ram_safety": opts.ram_safety,
    }
    if strategy.takes("scheduler"):
        kwargs["scheduler"] = opts.scheduler or default_scheduler(slug)
    if strategy.features:
        kwargs["features"] = opts.replace(executor=slug).effective_features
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
    prepare = "fugue.strategies.mps:gpu_state"
    teardown = "fugue.strategies.mps:release_gpu"


@register_strategy
class Ray(Strategy):
    slug = "ray"
    label = "Ray"
    dispatcher = "fugue.strategies.ray:RayDispatcher"
    trainer = "fugue.strategies.ray:RayTrainer"
    process_per_job = True
    measure = "fugue.strategies.ray:measure"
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
    records = ("features",)
    #: Each switch toggles one extension over the paper-equivalent baseline
    #: (Taki et al. 2024); all on is the default, all off the baseline.
    #: Inter-bucket scheduling is fixed to per-epoch round-robin, and dataset
    #: sharing across sub-models is core to the approach: neither toggles.
    features = (
        Flag(
            "vf",
            "vectorized forward",
            help="torch.vmap + functional_call: one batched kernel for K>1 "
            "homogeneous sub-models instead of K sequential calls",
        ),
        Flag(
            "s",
            "streams",
            help="one ambient CUDA stream per bucket, so different buckets "
            "overlap on the GPU (off whenever the run compiles)",
        ),
        Flag(
            "fl",
            "fused loss",
            help="one fused CE/MSE kernel over (K*B, C) instead of K separate losses",
        ),
    )

    @classmethod
    def normalise(cls, values: dict[str, bool], opts: RunOptions) -> dict[str, bool]:
        # Streams and CUDA Graph capture are mutually exclusive, so a compiled
        # run trains without streams — and records s:0, the signature of what
        # ran. Recording the s:1 that was asked for gave one behaviour two
        # signatures, and --resume looks for the string.
        return {**values, "s": values["s"] and not opts.compile}
