"""The executor registry: slug → how to build it, and how to show it.

Four slugs used to be spelled out in a dozen places — the ``--exec`` choices, a
``match`` in the runner, the campaign's "does this one take a scheduler", the
colour and label maps in ``figs/``, the executor lists of every table. Adding a
fifth meant finding all of them, and missing one failed quietly: an executor
that runs but never appears in a figure, or a legend entry with no colour.

Now an executor declares itself once:

    @register_executor("mine", label="Mine", color="#8172B2")
    class MyExecutor(ExecutionStrategy):
        ...

and everything else asks this module. Plugins loaded through ``$FUGUE_PLUGINS``
(see ``helpers.extensions``) can register their own the same way.

Built-ins are registered lazily, by import path: reading the table must not
import torch, so that ``fugue plots`` and ``fugue list`` stay cheap.

The slug is also the value written to the ``executor`` column of the master
CSVs. It is a data key, not a display string: renaming one orphans every run
already recorded under the old name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from fugue.core.executors.features import FeatureSet, Sweep
from fugue.helpers.targets import resolve

if TYPE_CHECKING:
    from fugue.core.executors.base import ExecutionStrategy

_UNKNOWN_COLOR = "#7F7F7F"


@dataclass(frozen=True)
class ExecutorSpec:
    """Everything the rest of the project needs to know about an executor."""

    slug: str
    label: str
    color: str = _UNKNOWN_COLOR
    #: Matplotlib marker for the scatters. Colour alone identifies a series in
    #: a bar chart, where the fixed order rescues it, but not in a cloud of
    #: overlapping points on a page that gets printed and photocopied. Shape
    #: survives both.
    marker: str = "o"
    #: ``"module:Class"``, resolved on first use. Empty when a class was given.
    target: str = ""
    cls: type | None = None
    #: The reference the speedup is computed against. Exactly one executor.
    baseline: bool = False
    #: GPU metrics come from a group-level device monitor rather than per job.
    #: False only for the executor that runs one job at a time.
    group_gpu_metrics: bool = True
    #: Accepts ``--scheduler``; sweeping it for anything else duplicates runs.
    #: The choices themselves live in ``options["scheduler"]`` — slug to display
    #: name — so the CLI, the tables and the legend all read one list.
    supports_scheduler: bool = False
    #: ``"module:attr"`` of this executor's :class:`~core.executors.features.
    #: FeatureSet`: the flags it accepts, the signature they record, and the
    #: sweeps over them. Empty when the executor has no optional behaviour.
    #: Resolved only when someone asks for it, so building the table stays as
    #: cheap as reading a label. The FeatureSet itself is accepted too, for a
    #: plugin that has it in hand and pays no import to say so.
    features_target: str | FeatureSet = ""
    #: Columns this executor writes into ``master_groups.csv`` beyond the ones
    #: every run has. Declared here so the schema is the union of what the
    #: registered executors record — ``scheduler`` and the feature signature
    #: used to be written out by hand in ``helpers.artifacts``, which is how a
    #: column nobody else can produce ends up in everybody's header.
    records: tuple[str, ...] = ()
    #: Columns this executor writes into ``master_individual.csv`` beyond the
    #: ones every job has — what its own machinery did with one job, which the
    #: workload that built the job cannot know. Filled from the per-job result
    #: dict; see ``helpers.artifacts.append_individual``.
    records_job: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def has_features(self) -> bool:
        """Whether this executor declares any toggleable behaviour.

        A cheap check that costs no import — which matters because the answer
        is needed while expanding a matrix and while building an argv, long
        before anything wants the executor itself.
        """
        return bool(self.features_target)

    def features(self) -> FeatureSet | None:
        """This executor's command-line surface, imported on first use."""
        if not self.features_target:
            return None
        loaded = resolve(self.features_target)
        assert isinstance(loaded, FeatureSet)
        return loaded

    def load(self) -> type[ExecutionStrategy]:
        """The executor class, imported on first use."""
        if self.cls is not None:
            return self.cls
        return resolve(self.target)


_REGISTRY: dict[str, ExecutorSpec] = {}


def register_spec(spec: ExecutorSpec) -> ExecutorSpec:
    """Add a spec to the registry, rejecting a slug that is already taken."""
    if spec.slug in _REGISTRY:
        raise ValueError(f"executor slug {spec.slug!r} is already registered")
    _REGISTRY[spec.slug] = spec
    return spec


def register_executor(slug: str, *, label: str, color: str = _UNKNOWN_COLOR, **flags):
    """Class decorator registering an executor under ``slug``.

    The slug is what ``--exec`` accepts and what lands in the ``executor``
    column of the results.
    """

    def wrap(cls: type) -> type:
        register_spec(
            ExecutorSpec(slug=slug, label=label, color=color, cls=cls, **flags)
        )
        return cls

    return wrap


def get_executor(slug: str) -> ExecutorSpec:
    if slug not in _REGISTRY:
        known = ", ".join(executor_slugs())
        raise ValueError(f"unknown executor {slug!r}. Registered: {known}")
    return _REGISTRY[slug]


def executor_slugs() -> list[str]:
    """Registration order — which is also the order figures draw series in."""
    return list(_REGISTRY)


def executor_specs() -> list[ExecutorSpec]:
    return list(_REGISTRY.values())


def executor_labels() -> dict[str, str]:
    return {slug: spec.label for slug, spec in _REGISTRY.items()}


def executor_colors() -> dict[str, str]:
    return {slug: spec.color for slug, spec in _REGISTRY.items()}


def executor_markers() -> dict[str, str]:
    return {slug: spec.marker for slug, spec in _REGISTRY.items()}


def slug_for(cls: type) -> str:
    """The slug an executor class is registered under.

    Matched by import path, so asking costs no import of the other executors.
    Each executor used to spell its own slug out as the prefix of every group
    id it wrote, and the copies drifted: the unified model still wrote "unn_",
    the name it had before the rename.
    """
    target = f"{cls.__module__}:{cls.__qualname__}"
    for slug, spec in _REGISTRY.items():
        if spec.cls is cls or spec.target == target:
            return slug
    return cls.__name__.lower()


def slugs_for(cls: type) -> list[str]:
    """Every slug registered against this class. More than one is legitimate:
    a preconfigured variant shares the executor it wraps."""
    target = f"{cls.__module__}:{cls.__qualname__}"
    return [
        slug
        for slug, spec in _REGISTRY.items()
        if spec.cls is cls or spec.target == target
    ]


def recorded_columns() -> list[str]:
    """Every extra column the registered executors write, in registry order."""
    columns: list[str] = []
    for spec in _REGISTRY.values():
        columns += [c for c in spec.records if c not in columns]
    return columns


def recorded_job_columns() -> list[str]:
    """Every per-job column the registered executors write, in registry order."""
    columns: list[str] = []
    for spec in _REGISTRY.values():
        columns += [c for c in spec.records_job if c not in columns]
    return columns


def scheduled_slugs() -> set[str]:
    """Executors that pick a scheduler, so a run of theirs carries one.

    Asked instead of testing for ``"ray"``: the figures had three places
    meaning "this executor has schedulers" and spelling it as one slug.
    """
    return {slug for slug, spec in _REGISTRY.items() if spec.supports_scheduler}


def default_scheduler(slug: str) -> str:
    """The scheduler this executor uses when nobody names one.

    Its own first choice, not a literal: ``"fifo"`` was the default in the
    campaign, in the CLI and in every Cell, so an executor registering
    ``{"greedy", "priority"}`` was handed a scheduler it never declared — and
    wrote it into the CSV.
    """
    spec = get_executor(slug)
    options = spec.options.get("scheduler", {}) if spec.supports_scheduler else {}
    return next(iter(options), "")


def scheduler_choices() -> dict[str, str]:
    """Scheduler slug → display name, across every executor that takes one."""
    choices: dict[str, str] = {}
    for spec in _REGISTRY.values():
        if spec.supports_scheduler:
            choices.update(spec.options.get("scheduler", {}))
    return choices


def pruning_schedulers() -> set[str]:
    """Schedulers that stop a trial before it has trained to the end.

    Declared by the executor, because only it knows what its schedulers do.
    A comparison that has to be equal-work — the quality figures, where the
    question is whether concurrency changes what is learnt — drops these runs;
    one about time keeps them, since trading accuracy for time is the whole
    point of a pruning scheduler. The alternative in the figures was
    ``executor != "ray" or scheduler == "fifo"``, which is that knowledge
    spelled as two literals somewhere the executor cannot correct.
    """
    pruning: set[str] = set()
    for spec in _REGISTRY.values():
        if spec.supports_scheduler:
            pruning.update(spec.options.get("prunes", ()))
    return pruning


def baseline_slug() -> str:
    """The executor speedups are measured against."""
    for spec in _REGISTRY.values():
        if spec.baseline:
            return spec.slug
    raise RuntimeError("no executor is registered as the baseline")


def parallel_slugs() -> list[str]:
    """Every executor except the baseline."""
    return [slug for slug, spec in _REGISTRY.items() if not spec.baseline]


def feature_specs() -> list[ExecutorSpec]:
    """Every executor that declares optional behaviour, in registry order."""
    return [spec for spec in _REGISTRY.values() if spec.has_features]


def declared_sweeps(
    specs: list[ExecutorSpec] | None = None,
) -> list[tuple[ExecutorSpec, Sweep]]:
    """Every sweep the registered executors declare, with the one that owns it.

    The owner is half the answer: ``fugue plots`` draws a figure per sweep and
    has to name the executor the ladder belongs to, and three callers had each
    written this walk out — one to list the names for ``--sweep``, one to
    register the comparisons, one to resolve a name back to its declaration.
    """
    declared = []
    for spec in feature_specs() if specs is None else specs:
        features = spec.features()
        declared += [(spec, sweep) for sweep in (features.sweeps if features else ())]
    return declared


def sweep_names() -> list[str]:
    """Every sweep any registered executor declares, deduplicated in order."""
    names: list[str] = []
    for _, sweep in declared_sweeps():
        if sweep.name not in names:
            names.append(sweep.name)
    return names


def group_metric_slugs() -> set[str]:
    """Executors whose GPU metrics are sampled per group, not per job."""
    return {slug for slug, spec in _REGISTRY.items() if spec.group_gpu_metrics}


def build_executor(
    slug: str,
    *,
    scheduler: str | None = None,
    features: Any = None,
    max_parallel: int | None = None,
    num_workers: int | None = None,
) -> ExecutionStrategy:
    """Instantiate an executor, passing only what its spec says it takes."""
    spec = get_executor(slug)
    kwargs: dict[str, Any] = {
        "max_parallel": max_parallel,
        "num_workers": num_workers,
    }
    if spec.supports_scheduler and scheduler is not None:
        kwargs["scheduler"] = scheduler
    if spec.has_features and features is not None:
        kwargs["features"] = features
    executor = spec.load()(**kwargs)
    # The slug that was asked for, which is not always the one the class
    # resolves to: two specs may share a class — a preconfigured variant
    # registered beside the executor it wraps — and a run of the variant must
    # record its own name, not the other's.
    executor._slug = spec.slug
    return executor


# ── Built-ins ────────────────────────────────────────────────────────────────
# Registered by import path so that reading the table costs nothing. Order
# matters: it is the order series appear in every figure and table.
#
# The four colours are separated by *luminance* and not only by hue, because the
# document they end up in is printed. Measured on the rendered page, the old
# palette put Baseline and Ray three per cent of the range apart and MPS and the
# unified model one per cent: in greyscale they were the same tone, and the
# scatters — where the series overlap in a cloud and no bar order rescues them —
# lost exactly the comparison the chapter is about. These sit at roughly 64,
# 104, 136 and 176 of 255, so the smallest gap between any two is thirty-one
# points instead of four.

register_spec(
    ExecutorSpec(
        slug="seq",
        label="Baseline",
        color="#26456E",
        marker="o",
        target="fugue.core.executors.seq:SequentialExecutor",
        baseline=True,
        group_gpu_metrics=False,
    )
)
register_spec(
    ExecutorSpec(
        slug="mp",
        label="MPS",
        color="#55A868",
        marker="s",
        target="fugue.core.executors.mps:MPSExecutor",
    )
)
register_spec(
    ExecutorSpec(
        slug="ray",
        label="Ray",
        color="#BA4549",
        marker="^",
        target="fugue.core.executors.ray:RayExecutor",
        supports_scheduler=True,
        records=("scheduler", "head_overhead_mb"),
        options={
            "scheduler": {
                "fifo": "FIFO",
                "asha": "ASHA",
                "median": "Median",
                "hyperband": "HB",
            },
            # Of those, the ones that stop a trial early. FIFO is absent
            # because it trains every trial to the end, which is what makes it
            # the entry an equal-work comparison can use.
            "prunes": ("asha", "median", "hyperband"),
        },
    )
)
register_spec(
    ExecutorSpec(
        slug="unified_model",
        label="Unified Model",
        color="#F0A05A",
        marker="D",
        target="fugue.core.executors.unified:UnifiedModelExecutor",
        features_target="fugue.core.executors.unified_features:FEATURES",
        records=("features",),
    )
)
