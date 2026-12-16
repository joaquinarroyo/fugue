"""What ``fugue run`` can be asked for, declared once.

Each option used to be written out four times: as a flag in the parser, as a
copy in the argv each matrix cell is spawned with, as a field of the campaign's
``Cell``, and as a comparison in ``--resume``. A flag added to the first and
missed in the second ran the cell with the default — silently, since the child
accepted the shorter command line as readily as the full one.

Here an option is one :class:`OptionSpec` in :data:`OPTIONS`, and the four are
derived from it:

* the parser (:func:`add_options`),
* the argv a cell's child process gets (:meth:`RunOptions.argv`),
* the options of one cell (:class:`RunOptions`),
* the identity ``--resume`` compares against the CSV
  (:meth:`RunOptions.identity`).

A strategy's own switches are :class:`Flag` declarations on its catalog entry,
asked for with the generic ``--features vf:1,s:0,fl:1`` — the same format the
``features`` column records — and read back with :meth:`RunOptions.enabled`.

:func:`validate_inputs` checks what was typed against the catalog and these
declarations, and returns every problem at once.

Torch-free, like everything ``fugue run --help`` imports. The catalog and the
other registries are imported inside the functions that read them: the catalog
imports :class:`Flag` from here.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fugue.helpers.compiling import (
    COMPILE_MODES,
    DEFAULT_COMPILE_MODE,
    recorded_compile_mode,
)
from fugue.helpers.safety import DEFAULT_SAFETY

#: Also what resume takes a row without the columns to have run with.
DEFAULT_SEED = 42
DEFAULT_SPLIT_SEED = 0


# ── A strategy's own switches ────────────────────────────────────────────────


@dataclass(frozen=True)
class Flag:
    """One switch a strategy exposes, asked for through ``--features``.

    ``key`` is its token in the recorded signature, e.g. ``vf`` in
    ``vf:1,s:1,fl:0``. A data key: every recorded run is filtered by it, so
    renaming one orphans the rows already written under it.
    """

    key: str
    label: str
    default: bool = True
    help: str = ""


@dataclass(frozen=True)
class Features:
    """A strategy's switches as one run uses them: every declared key, in
    declaration order, after the strategy normalised them
    (:meth:`~strategies.catalog.Strategy.effective`)."""

    values: tuple[tuple[str, bool], ...] = ()

    def _value(self, key: str) -> bool:
        for name, value in self.values:
            if name == key:
                return value
        declared = ", ".join(name for name, _ in self.values) or "none"
        raise ValueError(f"unknown feature {key!r} (declared: {declared})")

    def enabled(self, *keys: str) -> bool:
        """Whether every one of ``keys`` is on."""
        return all([self._value(key) for key in keys])

    def any_enabled(self, *keys: str) -> bool:
        """Whether at least one of ``keys`` is on."""
        return any([self._value(key) for key in keys])

    def as_dict(self) -> dict[str, bool]:
        return dict(self.values)

    def csv(self) -> str:
        """What the ``features`` column records: ``vf:1,s:0,fl:1``, or blank
        for a strategy that declares nothing."""
        return format_features(self.as_dict())


def _feature_parts(token: str) -> Iterator[tuple[str | None, bool | None, str | None]]:
    """Each part of a ``--features`` token as ``(key, value, problem)``.

    ``key`` is None when the part is malformed or repeats a key (nothing more
    to say about it); ``value`` is None when it is not 0 or 1. One reader for
    :func:`parse_features`, which stops at the first problem, and
    :func:`validate_inputs`, which reports every one.
    """
    seen: set[str] = set()
    for part in filter(None, (p.strip() for p in token.split(","))):
        key, sep, raw = (x.strip() for x in part.partition(":"))
        if not sep or not key:
            yield None, None, f"--features: {part!r} is not KEY:0 or KEY:1"
        elif key in seen:
            yield None, None, f"--features: {key!r} is given twice in {token!r}"
        else:
            seen.add(key)
            if raw in ("0", "1"):
                yield key, raw == "1", None
            else:
                yield key, None, f"--features: {key}:{raw} must be 0 or 1"


def parse_features(token: str) -> dict[str, bool]:
    """``"vf:1,s:0"`` → ``{"vf": True, "s": False}``. Raises ``ValueError``
    naming what is wrong with a malformed token."""
    values: dict[str, bool] = {}
    for key, value, problem in _feature_parts(token):
        if problem:
            raise ValueError(problem)
        assert key is not None and value is not None
        values[key] = value
    return values


def format_features(values: Mapping[str, bool]) -> str:
    """The inverse of :func:`parse_features`, in the mapping's order."""
    return ",".join(f"{key}:{int(value)}" for key, value in values.items())


# ── Options ──────────────────────────────────────────────────────────────────

#: Where an option's value lives.
#:
#: * ``axis``: a matrix axis. The command line takes several values, and each
#:   cell carries one; the cell's argv names it.
#: * ``cell``: the same for every cell, handed to each one's child process.
#: * ``adhoc``: describes an ad-hoc experiment; handed on like ``cell``, so the
#:   child rebuilds the same definition.
#: * ``campaign``: how the matrix is run (passes, retries, resume). Read by the
#:   launching process and never by a cell.
SCOPES = ("axis", "cell", "adhoc", "campaign")


@dataclass(frozen=True)
class OptionSpec:
    """One option of ``fugue run``: its flag, and everything derived from it."""

    flag: str
    dest: str = ""
    default: Any = None
    #: Computes the default when the parser is built, for one read off a
    #: registry (the baseline strategy).
    default_factory: Callable[[], Any] | None = None
    help: str = ""
    type: Callable[[str], Any] | None = None
    #: Computed when the parser is built, so a registry is read only then.
    choices: Callable[[], Sequence[str]] | None = None
    #: Like ``choices``, but only listed in the help: the value is checked by
    #: :func:`validate_inputs`, which reports it with every other problem.
    listed: Callable[[], Sequence[str]] | None = None
    nargs: str | None = None
    action: str | None = None
    const: Any = None
    metavar: str | None = None
    #: ``"adhoc"`` puts the flag under the parser's ad-hoc group.
    group: str = ""
    scope: str = "cell"
    #: An axis's value in one cell, where the command line holds a list.
    cell_default: Any = None
    #: ``value -> problem or None``, for :func:`validate_inputs`. Applied to
    #: each value of a multi-valued option.
    check: Callable[[Any], str | None] | None = None
    #: The ``master_groups.csv`` column ``--resume`` compares this option
    #: against; blank when it is not part of what identifies a run.
    resume: str = ""
    #: ``opts -> the value that column will hold`` (None: not compared for
    #: this run). Defaults to the option's own value.
    recorded: Callable[[RunOptions], Any] | None = None
    #: ``exact`` (as text), ``number`` ("8" == "8.0"), or ``seed`` (a number,
    #: and a blank cell — a row from before the column — reads as the default).
    compare: str = "exact"
    #: ``opts -> argv``, for an option whose flag is not ``flag value``.
    to_argv: Callable[[RunOptions], list[str]] | None = None

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise ValueError(f"{self.flag}: scope {self.scope!r} not in {SCOPES}")
        if not self.dest:
            object.__setattr__(self, "dest", self.flag.lstrip("-").replace("-", "_"))

    # ── The parser ───────────────────────────────────────────────────────────

    def parser_default(self) -> Any:
        return self.default_factory() if self.default_factory else self.default

    def add_to(self, parser: Any, *, strict: bool = False) -> None:
        """Register the flag. ``strict`` makes argparse itself refuse a value
        the check rejects — for a parser that does not run
        :func:`validate_inputs` (``fugue simulate``)."""
        help_text = self.help
        if self.listed is not None:
            help_text = f"{help_text}. Registered: {', '.join(self.listed())}"
        kwargs: dict[str, Any] = {"dest": self.dest, "help": help_text}
        if self.action:
            kwargs["action"] = self.action
        else:
            kwargs["type"] = self._strict_type() if strict else self.type
            if self.nargs:
                kwargs["nargs"] = self.nargs
            if self.const is not None:
                kwargs["const"] = self.const
            if self.metavar:
                kwargs["metavar"] = self.metavar
            if self.choices:
                kwargs["choices"] = list(self.choices())
        kwargs["default"] = self.parser_default()
        parser.add_argument(self.flag, **kwargs)

    def _strict_type(self) -> Callable[[str], Any] | None:
        if self.check is None:
            return self.type
        convert = self.type or str
        check = self.check

        def checked(raw: str) -> Any:
            value = convert(raw)
            if problem := check(value):
                raise argparse.ArgumentTypeError(problem)
            return value

        checked.__name__ = getattr(convert, "__name__", "value")
        return checked

    # ── A cell's child ───────────────────────────────────────────────────────

    def argv(self, opts: RunOptions) -> list[str]:
        """What reproduces this option's value in a cell's child process.
        Nothing when the value is the default: the child has it already."""
        if self.to_argv is not None:
            return self.to_argv(opts)
        value = getattr(opts, self.dest)
        if value == self.default:
            return []
        if self.action == "store_true":
            return [self.flag] if value else []
        if isinstance(value, list | tuple):
            return [self.flag, *map(str, value)]
        return [self.flag, str(value)]

    # ── Resume ───────────────────────────────────────────────────────────────

    def wanted(self, opts: RunOptions) -> Any:
        """The value this run will record in :attr:`resume`, or None."""
        if self.recorded is not None:
            return self.recorded(opts)
        return getattr(opts, self.dest)

    def matches(self, row: Mapping[str, str], opts: RunOptions) -> bool:
        """Whether ``row`` recorded what this run will for this option."""
        return self.recorded_as(row, self.wanted(opts))

    def recorded_as(self, row: Mapping[str, str], wanted: Any) -> bool:
        """Whether ``row`` recorded ``wanted`` (a :meth:`wanted` value)."""
        if wanted is None:
            return True
        recorded = row.get(self.resume) or ""
        if self.compare == "exact":
            return recorded == str(wanted)
        if self.compare == "seed":
            recorded = recorded or str(self.default)
        try:
            return float(recorded or "nan") == float(wanted)
        except ValueError:
            return False


def _positive(value: Any) -> str | None:
    return None if value is None or value >= 1 else f"must be at least 1, got {value}"


def _non_negative(value: Any) -> str | None:
    return None if value is None or value >= 0 else f"must be 0 or more, got {value}"


def _fraction(value: Any) -> str | None:
    return None if 0 < value <= 1 else f"must be in (0, 1], got {value}"


def _baseline_slug() -> list[str]:
    from fugue.strategies import baseline_slug

    return [baseline_slug()]


def _strategy_slugs() -> list[str]:
    from fugue.strategies.catalog import STRATEGIES

    return STRATEGIES.names()


def _scheduler_choices() -> list[str]:
    from fugue.strategies import scheduler_choices

    return list(scheduler_choices())


def _feature_keys() -> list[str]:
    from fugue.strategies import feature_strategies

    return [
        f"{s.slug} ({' '.join(f.key for f in s.features)})"
        for s in feature_strategies()
    ]


def _workload_slugs() -> list[str]:
    from fugue.core.workloads import WORKLOADS

    return WORKLOADS.names()


def _task_slugs() -> list[str]:
    from fugue.helpers.tasks import task_slugs

    return task_slugs()


def _scheduled(opts: RunOptions) -> str | None:
    """A cell's scheduler, compared only for a strategy that records one."""
    from fugue.strategies import get_strategy

    return opts.scheduler if get_strategy(opts.executor).takes("scheduler") else None


def _scheduler_argv(opts: RunOptions) -> list[str]:
    scheduled = _scheduled(opts)
    return ["--scheduler", scheduled] if scheduled else []


def _features_argv(opts: RunOptions) -> list[str]:
    return ["--features", format_features(opts.features)] if opts.features else []


def _safety(flag: str, what: str) -> OptionSpec:
    return OptionSpec(
        flag,
        type=float,
        default=DEFAULT_SAFETY,
        metavar="F",
        check=_fraction,
        help=f"Fraction of the {what} the concurrency estimate may fill, "
        f"in (0, 1] (default: {DEFAULT_SAFETY})",
    )


#: Every option of ``fugue run``, in the order ``--help`` lists them.
OPTIONS: dict[str, OptionSpec] = {
    spec.dest: spec
    for spec in (
        # ── Matrix axes ──────────────────────────────────────────────────────
        OptionSpec(
            "--exp",
            nargs="+",
            metavar="SELECTION",
            scope="axis",
            cell_default="",
            resume="exp_id",
            to_argv=lambda o: ["--exp", o.exp],
            help="Experiments: ids as `fugue list` shows them (demo-ensemble "
            "demo-cv), a comma list, an inclusive range in that order "
            "(demo-ensemble:demo-hpo, demo-cv:), or all",
        ),
        OptionSpec(
            "--exec",
            dest="executor",
            nargs="+",
            metavar="STRATEGY",
            default_factory=_baseline_slug,
            scope="axis",
            cell_default="",
            resume="executor",
            to_argv=lambda o: ["--exec", o.executor],
            listed=_strategy_slugs,
            help="Execution strategies to run (default: the baseline)",
        ),
        OptionSpec(
            "--compile",
            nargs="?",
            const="on",
            default="off",
            choices=lambda: ["off", "on", "both"],
            scope="axis",
            cell_default=False,
            resume="compile",
            to_argv=lambda o: ["--compile"] if o.compile else [],
            help="torch.compile: off (default), on, or both — 'both' runs "
            "each cell twice",
        ),
        OptionSpec(
            "--scheduler",
            nargs="+",
            scope="axis",
            cell_default="",
            resume="scheduler",
            recorded=_scheduled,
            to_argv=_scheduler_argv,
            listed=_scheduler_choices,
            help="Trial schedulers, for strategies that take one (default: "
            "the strategy's first)",
        ),
        OptionSpec(
            "--features",
            nargs="+",
            metavar="KEY:0|1,...",
            scope="axis",
            cell_default={},
            resume="features",
            recorded=lambda o: o.features_csv,
            to_argv=_features_argv,
            listed=_feature_keys,
            help="A strategy's own switches, in the format of the features "
            "column (e.g. vf:1,s:0,fl:1). Keys left out keep their default; "
            "several values run one cell each",
        ),
        # ── An ad-hoc experiment ─────────────────────────────────────────────
        OptionSpec(
            "--model",
            nargs="+",
            metavar="NAME",
            group="adhoc",
            scope="adhoc",
            help="Model(s) to train",
        ),
        OptionSpec(
            "--dataset",
            nargs="+",
            metavar="NAME",
            group="adhoc",
            scope="adhoc",
            help="Dataset(s)",
        ),
        OptionSpec(
            "--type",
            dest="workload",
            default="ensemble",
            choices=_workload_slugs,
            group="adhoc",
            scope="adhoc",
            help="Workload type for the ad-hoc experiment (default: ensemble)",
        ),
        OptionSpec(
            "--k",
            type=int,
            default=3,
            metavar="N",
            check=_positive,
            group="adhoc",
            scope="adhoc",
            help="Committee members / CV folds (HPO takes its count from the "
            "search space)",
        ),
        OptionSpec(
            "--task",
            default="classification",
            choices=_task_slugs,
            group="adhoc",
            scope="adhoc",
            help="What the model learns: decides the loss and what 'accuracy' means",
        ),
        OptionSpec(
            "--epochs",
            type=int,
            default=5,
            metavar="N",
            check=_positive,
            group="adhoc",
            scope="adhoc",
        ),
        OptionSpec(
            "--batch-size",
            type=int,
            default=128,
            metavar="N",
            check=_positive,
            group="adhoc",
            scope="adhoc",
        ),
        OptionSpec(
            "--lr", type=float, default=0.01, metavar="F", group="adhoc", scope="adhoc"
        ),
        OptionSpec(
            "--optimizer", default="adamw", metavar="NAME", group="adhoc", scope="adhoc"
        ),
        OptionSpec(
            "--search-space",
            nargs="+",
            metavar="KEY=V1,V2",
            group="adhoc",
            scope="adhoc",
            help="HPO grid, e.g. --search-space lr=0.1,0.01 batch_size=64,128",
        ),
        OptionSpec(
            "--name",
            default="adhoc",
            metavar="ID",
            group="adhoc",
            scope="adhoc",
            help="Experiment id recorded for the ad-hoc run (default: adhoc)",
        ),
        # ── The same for every cell ──────────────────────────────────────────
        OptionSpec(
            "--seed",
            type=int,
            default=DEFAULT_SEED,
            resume="seed",
            compare="seed",
            help="Random seed for reproducibility",
        ),
        OptionSpec("--gpu", type=int, default=0, help="GPU ID to use (default: 0)"),
        OptionSpec(
            "--deterministic",
            action="store_true",
            default=False,
            help="Reproducible kernels instead of cudnn benchmark mode. Costs "
            "throughput, so it is off for wall-clock measurements; turn it on "
            "when what is being compared across strategies is the model's "
            "output rather than its speed. Either way the mode is recorded in "
            "the results",
        ),
        OptionSpec(
            "--split-seed",
            type=int,
            default=DEFAULT_SPLIT_SEED,
            resume="split_seed",
            compare="seed",
            help="Seed for data splitting",
        ),
        # Manual layout. Without a RAM/VRAM profile the estimator has nothing
        # to divide by and runs everything at once; these two are how you walk
        # the group size down until it fits, instead of profiling first.
        OptionSpec(
            "--max-parallel",
            type=int,
            metavar="N",
            check=_positive,
            help="Cap concurrent jobs (sub-models for unified_model). "
            "Default: estimated from the profile, or all at once when there "
            "is none",
        ),
        OptionSpec(
            "--num-workers",
            type=int,
            metavar="N",
            check=_non_negative,
            # A row with other workers pinned is not this cell having run.
            # (--max-parallel is not compared: seq records none and the
            # unified model records the chunk it ran, not the flag.)
            resume="num_workers",
            compare="number",
            help="DataLoader workers per job. Default: estimated",
        ),
        _safety("--vram-safety", "free VRAM"),
        _safety("--ram-safety", "available RAM"),
        OptionSpec(
            "--no-save-results",
            action="store_true",
            default=False,
            help="Whether to save results to disk",
        ),
        OptionSpec(
            "--compile-mode",
            default=DEFAULT_COMPILE_MODE,
            choices=lambda: COMPILE_MODES,
            resume="compile_mode",
            # Blank when nothing compiles, and in every row from before the
            # column: a compiled cell never counts a run whose mode nobody
            # recorded.
            recorded=lambda o: recorded_compile_mode(o.compile, o.compile_mode),
            help="torch.compile mode, the same for every strategy (default: "
            f"{DEFAULT_COMPILE_MODE})",
        ),
        OptionSpec(
            "--keep-last-batch",
            action="store_true",
            default=False,
            # Blank in rows from before the column, which ran under another
            # rule: never counted as this cell.
            resume="drop_last",
            recorded=lambda o: str(not o.keep_last_batch),
            help="Keep the short last training batch, for every strategy "
            "(default: dropped, so every step has the same shape)",
        ),
        # ── How the matrix runs ──────────────────────────────────────────────
        OptionSpec(
            "--passes",
            type=int,
            default=1,
            metavar="N",
            check=_positive,
            scope="campaign",
            help="Repeat the whole matrix N times (default: 1)",
        ),
        OptionSpec(
            "--retries",
            type=int,
            default=1,
            metavar="N",
            check=_positive,
            scope="campaign",
            help="Attempts per cell before giving up on it (default: 1)",
        ),
        OptionSpec(
            "--resume",
            action="store_true",
            default=False,
            scope="campaign",
            help="Skip cells already recorded in master_groups.csv (per pass)",
        ),
        OptionSpec(
            "--since",
            default="",
            metavar="TIMESTAMP",
            scope="campaign",
            help="With --resume, only rows at or after this timestamp count as "
            "done (e.g. 20260812_120000)",
        ),
    )
}

#: The options one cell holds: everything but the campaign's own.
_CELL_DESTS = tuple(d for d, s in OPTIONS.items() if s.scope != "campaign")


def add_options(parser: argparse.ArgumentParser, *, strict: bool = False) -> None:
    """Every option, onto ``parser``; the ad-hoc ones in their own group."""
    adhoc = parser.add_argument_group(
        "ad-hoc experiment", "Describe a run instead of picking one with --exp"
    )
    for spec in OPTIONS.values():
        spec.add_to(adhoc if spec.group == "adhoc" else parser, strict=strict)


def add_safety_arguments(parser: argparse.ArgumentParser) -> None:
    """``--vram-safety`` / ``--ram-safety`` alone, refusing a bad value
    themselves. Shared with ``fugue simulate``, which runs the same estimator
    and no :func:`validate_inputs`."""
    for dest in ("vram_safety", "ram_safety"):
        OPTIONS[dest].add_to(parser, strict=True)


# ── One cell ─────────────────────────────────────────────────────────────────


class RunOptions:
    """The options of one run — one cell of a matrix — with every default
    filled in. Immutable; :meth:`replace` makes a changed copy.

    Attributes are the options' ``dest`` names (``opts.seed``,
    ``opts.executor``), read off :data:`OPTIONS`, so an option exists here the
    moment it is declared there. An axis holds the one value of this cell: a
    string for ``exp``, a bool for ``compile``, a mapping for ``features``
    (what was asked for; :attr:`effective_features` is what runs).
    """

    __slots__ = ("_values",)

    def __init__(self, **values: Any) -> None:
        unknown = set(values) - set(_CELL_DESTS)
        if unknown:
            raise TypeError(f"RunOptions: unknown option(s) {sorted(unknown)}")
        filled: dict[str, Any] = {}
        for dest in _CELL_DESTS:
            spec = OPTIONS[dest]
            default = spec.cell_default if spec.scope == "axis" else spec.default
            filled[dest] = values.get(dest, default)
        filled["features"] = dict(filled["features"] or {})
        object.__setattr__(self, "_values", filled)

    @classmethod
    def from_args(cls, args: argparse.Namespace, **axes: Any) -> RunOptions:
        """The non-axis options of a parsed command line, plus ``axes``.

        A namespace built by hand may carry only some options; the rest take
        their defaults.
        """
        values = {
            dest: getattr(args, dest)
            for dest in _CELL_DESTS
            if OPTIONS[dest].scope != "axis" and hasattr(args, dest)
        }
        return cls(**values, **axes)

    def __getattr__(self, name: str) -> Any:
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RunOptions is immutable; use replace()")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, RunOptions) and self._values == other._values

    def __hash__(self) -> int:
        return hash(tuple(self.argv()))

    def __repr__(self) -> str:
        return f"RunOptions({self.describe()})"

    def __reduce__(self) -> tuple[Any, ...]:
        # Pickled by value: the default protocol restores slots through
        # __setattr__, which an immutable object refuses.
        return (_rebuild, (dict(self._values),))

    def replace(self, **changes: Any) -> RunOptions:
        return RunOptions(**{**self._values, **changes})

    # ── Derived ──────────────────────────────────────────────────────────────

    @property
    def drop_last(self) -> bool:
        return not self.keep_last_batch

    @property
    def adhoc(self) -> bool:
        """Whether the run describes its experiment instead of naming one."""
        return bool(self.model or self.dataset)

    @property
    def effective_features(self) -> Features:
        """This run's switches as its strategy will use them."""
        from fugue.strategies import get_strategy

        return get_strategy(self.executor).effective(self)

    @property
    def features_csv(self) -> str:
        """What this run will write to ``features``: blank for a strategy that
        declares no switches."""
        return self.effective_features.csv()

    def enabled(self, *keys: str) -> bool:
        """Whether every one of ``keys`` is on for this run. Raises on a key
        its strategy does not declare."""
        return self.effective_features.enabled(*keys)

    def any_enabled(self, *keys: str) -> bool:
        """Whether at least one of ``keys`` is on for this run."""
        return self.effective_features.any_enabled(*keys)

    def argv(self) -> list[str]:
        """The command line of a child process running exactly this cell:
        its axes, then every other option that differs from its default."""
        argv: list[str] = []
        for dest in _CELL_DESTS:
            argv += OPTIONS[dest].argv(self)
        return argv

    def identity(self) -> list[OptionSpec]:
        """The options ``--resume`` compares against a recorded row."""
        return [OPTIONS[d] for d in _CELL_DESTS if OPTIONS[d].resume]

    def resume_key(self) -> list[tuple[OptionSpec, Any]]:
        """Each compared option with the value this run will record, worked
        out once: a resume check compares it against every recorded row."""
        return [(spec, spec.wanted(self)) for spec in self.identity()]

    def matches(self, row: Mapping[str, str]) -> bool:
        """Whether ``row`` records a run of exactly these options."""
        return all(spec.recorded_as(row, wanted) for spec, wanted in self.resume_key())

    def describe(self) -> str:
        bits = [str(self.exp), str(self.executor)]
        if self.compile:
            bits.append(f"compile:{self.compile_mode}")
        if scheduled := _scheduled(self) if self.executor else None:
            bits.append(scheduled)
        if self.executor and (signature := self.features_csv):
            bits.append(signature)
        return "  ".join(bits)


def _rebuild(values: dict[str, Any]) -> RunOptions:
    return RunOptions(**values)


# ── Validation ───────────────────────────────────────────────────────────────


def validate_inputs(args: argparse.Namespace) -> list[str]:
    """Every problem with what was typed, checked against the catalog and
    :data:`OPTIONS`. Empty when the command line is good.

    Generic on purpose: a strategy declares its switches and whether it takes
    a scheduler, an option declares its range, and this reads both — so a new
    strategy or option is covered without a line here.
    """
    from fugue.strategies import STRATEGIES

    errors: list[str] = []

    # Each option's own range.
    for dest, spec in OPTIONS.items():
        if spec.check is None or not hasattr(args, dest):
            continue
        value = getattr(args, dest)
        for item in value if isinstance(value, list) else [value]:
            if problem := spec.check(item):
                errors.append(f"{spec.flag}: {problem}")

    # Strategies, and what each one accepts.
    slugs = list(getattr(args, "executor", None) or [])
    selected = []
    for slug in slugs:
        if slug in STRATEGIES:
            selected.append(STRATEGIES.get(slug))
        else:
            errors.append(
                f"--exec: unknown strategy {slug!r} "
                f"(registered: {', '.join(STRATEGIES.names())})"
            )

    declared = {flag.key for strategy in selected for flag in strategy.features}
    for token in getattr(args, "features", None) or []:
        for key, _, problem in _feature_parts(token):
            if problem:
                errors.append(problem)
            if key is not None and key not in declared:
                errors.append(
                    f"--features: {key!r} is not a switch of "
                    f"{', '.join(slugs) or 'the selected strategies'} "
                    f"(declared: {', '.join(sorted(declared)) or 'none'})"
                )

    schedulers = getattr(args, "scheduler", None) or []
    if schedulers:
        taking = [s for s in selected if s.takes("scheduler")]
        offered = {name for s in taking for name in s.options.get("scheduler", {})}
        if not taking and selected:
            errors.append(f"--scheduler: none of {', '.join(slugs)} takes a scheduler")
        for name in schedulers:
            if taking and name not in offered:
                errors.append(
                    f"--scheduler: unknown scheduler {name!r} "
                    f"(offered: {', '.join(sorted(offered))})"
                )

    # Experiments: a selection resolves against the registry. An ad-hoc run's
    # id is defined after parsing, so there is nothing to look up yet.
    selection = getattr(args, "exp", None)
    if selection and not (
        getattr(args, "model", None) or getattr(args, "dataset", None)
    ):
        from fugue.core.campaign import parse_selection
        from fugue.helpers.registries import Registries

        try:
            parse_selection(selection, list(Registries.RUNS))
        except SystemExit as exc:
            errors.append(str(exc).removeprefix("fugue run: "))

    return errors
