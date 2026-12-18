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
        implementation = "my_package.mine:MineStrategy"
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

from fugue.core.options import Flag
from fugue.helpers.registry import Registry, resolve
from fugue.strategies.base import Strategy

if TYPE_CHECKING:
    from fugue.core.options import RunOptions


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
    missing = [a for a in ("slug", "label") if not getattr(cls, a)]
    if cls.implementation and cls.trainer is Strategy.trainer:
        # A declaration that runs on another class says how it trains, too:
        # left to the default, a variant on another strategy's implementation
        # would train with the common trainer rather than that strategy's.
        missing.append("trainer")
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


def build_strategy(slug: str, opts: RunOptions | None = None) -> Strategy:
    """Instantiate the strategy registered under ``slug`` for a run with
    ``opts``, passing only what it declares it takes."""
    from fugue.core.options import RunOptions

    declared = get_strategy(slug)
    opts = opts or RunOptions(executor=slug)
    kwargs: dict[str, Any] = {
        "max_parallel": opts.max_parallel,
        "num_workers": opts.num_workers,
        "vram_safety": opts.vram_safety,
        "ram_safety": opts.ram_safety,
    }
    if declared.takes("scheduler"):
        kwargs["scheduler"] = opts.scheduler or default_scheduler(slug)
    if declared.features:
        kwargs["features"] = opts.replace(executor=slug).effective_features
    return _runnable(declared)(**kwargs)


def _runnable(declared: type[Strategy]) -> type[Strategy]:
    """The class a run of ``declared`` instantiates: its implementation, which
    normally subclasses it. A preconfigured variant may name another
    strategy's implementation instead — and a run of the variant must still
    record its own slug and options, so the two are combined, the variant's
    declaration first."""
    impl = declared.load()
    if issubclass(impl, declared):
        return impl
    return type(
        declared.__name__,
        (declared, impl),
        {"__module__": declared.__module__, "__qualname__": declared.__qualname__},
    )


# ── Built-ins ────────────────────────────────────────────────────────────────
# The roles are named by import path so that reading the catalog costs
# nothing. Order matters: it is the order of the ``--exec`` choices.


def _side_by_side(per_job: list[float], units: int | None) -> float:
    """Steady memory of jobs that each train in a process of their own: the
    ``units`` largest add up (an upper bound when a layout capped below K runs
    jobs of different sizes in waves)."""
    return sum(sorted(per_job, reverse=True)[: units or len(per_job)])


@register_strategy
class Sequential(Strategy):
    slug = "seq"
    label = "Baseline"
    implementation = "fugue.strategies.sequential:SequentialStrategy"
    trainer = "fugue.strategies.sequential:SequentialTrainer"
    baseline = True


@register_strategy
class MPS(Strategy):
    slug = "mp"
    label = "MPS"
    implementation = "fugue.strategies.mps:MPSStrategy"
    trainer = "fugue.strategies.mps:MPSTrainer"
    prepare = "fugue.strategies.mps:gpu_state"
    teardown = "fugue.strategies.mps:release_gpu"

    @classmethod
    def group_vram(cls, per_job: list[float], units: int | None) -> float:
        return _side_by_side(per_job, units)


@register_strategy
class Ray(Strategy):
    slug = "ray"
    label = "Ray"
    implementation = "fugue.strategies.ray:RayStrategy"
    trainer = "fugue.strategies.ray:RayTrainer"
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

    @classmethod
    def group_vram(cls, per_job: list[float], units: int | None) -> float:
        return _side_by_side(per_job, units)


@register_strategy
class UnifiedModel(Strategy):
    slug = "unified_model"
    label = "Unified Model"
    implementation = "fugue.strategies.unified_model:UnifiedModelStrategy"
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

    #: The stacked form of each optimizer, over K sub-models' parameters at
    #: once, by optimizer slug: ``build(*, name, params, lr, vec,
    #: kwargs_per_job, device, dtype, **_) -> Optimizer``. The per-job form is
    #: in the optimizer registry; one missing here is refused by name (see
    #: ``strategies/stacked_optim.py``). Built-ins by import path, so reading
    #: it costs no torch.
    stacked_optimizers: ClassVar[Registry[Callable[..., Any]]] = Registry(
        "stacked optimizer",
        hint="The unified model cannot train K sub-models with it: use another "
        "strategy, or register one in UnifiedModel.stacked_optimizers.",
    )

    @classmethod
    def normalise(cls, values: dict[str, bool], opts: RunOptions) -> dict[str, bool]:
        # Streams and CUDA Graph capture are mutually exclusive, so a compiled
        # run trains without streams — and records s:0, the signature of what
        # ran. Recording the s:1 that was asked for gave one behaviour two
        # signatures, and --resume looks for the string.
        return {**values, "s": values["s"] and not opts.compile}


for _slug, _builder in (
    ("sgd", "build_stacked_sgd"),
    ("adam", "build_stacked_adam"),
    ("adamw", "build_stacked_adam"),
):
    UnifiedModel.stacked_optimizers.register(
        _slug, f"fugue.strategies.stacked_optim:{_builder}"
    )
