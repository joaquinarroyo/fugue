"""What an executor lets you turn on, and how that reaches the command line.

An executor's optional behaviour is its own business. Until now the unified
model's three extension flags were spelled out in four places that have
nothing to do with it: the shared ``fugue run`` parser, the campaign's argv
builder for child processes, the campaign's resume signature, and the six-rung
ladder ``--ablation`` walked. A second executor with knobs of its own meant
editing all four — and "ablation" is not a generic idea for generic code to be
naming.

Here an executor declares its features once: the flag each is spelled with,
the token each writes into the recorded CSV signature, and any named sweeps
over them. Generic code walks the declaration without knowing what a
"vectorized forward" is.

The declaration lives next to the executor it belongs to (see
``core.executors.unified``) and is loaded only when ``fugue run`` builds its
parser, so reading the executor table — labels, colours, slugs, which every
figure and ``fugue list`` do — still costs no import of the executor itself.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fugue.helpers.targets import resolve


@dataclass(frozen=True)
class Feature:
    """One switch an executor exposes on the command line."""

    #: Constructor keyword, e.g. ``vectorized_fwd``.
    name: str
    #: How it is spelled on the command line, e.g. ``--enable-vectorized-fwd``.
    #: Unique across executors; ``register_spec`` rejects a collision.
    flag: str
    #: Its token in the recorded signature, e.g. ``vf`` in ``vf:1,s:1,fl:0``.
    #: A data key: it is what every run already recorded is keyed under, and
    #: what an analysis of the results matches rungs by.
    key: str
    help: str
    default: bool = True

    @property
    def dest(self) -> str:
        """The argparse destination this flag parses into."""
        return self.flag.lstrip("-").replace("-", "_")


@dataclass(frozen=True)
class Rung:
    """One step of a sweep: which features are on, and whether it compiles."""

    label: str
    compile: bool
    enabled: tuple[str, ...]
    #: What a figure or a table calls this rung — a word, where ``label`` is a
    #: sentence. Declared by the executor so an analysis does not keep a
    #: positional list of names that a seventh rung would shift.
    short: str = ""

    @property
    def name(self) -> str:
        """The short name, or the id its label starts with when none is given.

        ``"C+FL: +streams +fused_loss"`` names itself ``C+FL`` — enough for a
        rung somebody registered without thinking about figures.
        """
        return self.short or self.label.split(":")[0].strip()


@dataclass(frozen=True)
class Sweep:
    """A named ladder of feature settings, run as one cell each.

    ``fugue run --sweep <name>`` walks it. What the rungs are is the
    executor's knowledge; that a sweep produces one cell per rung is the
    campaign's.
    """

    name: str
    help: str
    rungs: tuple[Rung, ...]


@dataclass(frozen=True)
class FeatureSet:
    """An executor's whole command-line surface for its optional behaviour.

    ``build_target`` is the callable that turns ``{feature name: bool}`` into
    whatever the executor's constructor takes — the callable itself, or the
    ``"module:attr"`` path of one when importing it early would cost something.

    The recorded signature is computed here, from this declaration
    (:meth:`csv_str`), so the string a campaign matches on resume is by
    construction the string the run will write, and an executor does not
    reimplement the format to get one.
    """

    features: tuple[Feature, ...] = ()
    #: Flag that turns every feature off at once, e.g. the paper-equivalent
    #: baseline. Empty when the executor has no such notion.
    baseline_flag: str = ""
    baseline_help: str = ""
    sweeps: tuple[Sweep, ...] = ()
    #: The callable, or ``"module:callable"`` resolved on first use.
    build_target: str | Callable[..., Any] = ""

    # ── Parsing ──────────────────────────────────────────────────────────────

    def add_arguments(self, parser: Any) -> None:
        """Register this executor's flags on ``parser``.

        Every feature defaults to ``None`` rather than to its own default, so
        "the user did not pass it" stays distinguishable from "the user asked
        for the default" — which is what lets the baseline switch flip them
        while an explicit flag still wins.
        """
        if self.baseline_flag:
            parser.add_argument(
                self.baseline_flag,
                action="store_true",
                default=False,
                help=self.baseline_help,
            )
        for feature in self.features:
            parser.add_argument(
                feature.flag,
                action=argparse.BooleanOptionalAction,
                default=None,
                dest=feature.dest,
                help=feature.help,
            )

    def values(self, args: argparse.Namespace) -> dict[str, bool]:
        """``{feature name: bool}`` this invocation asks for."""
        baseline = bool(self.baseline_dest and getattr(args, self.baseline_dest, False))
        resolved = {}
        for feature in self.features:
            passed = getattr(args, feature.dest, None)
            if passed is not None:
                resolved[feature.name] = passed
            else:
                resolved[feature.name] = False if baseline else feature.default
        return resolved

    @property
    def baseline_dest(self) -> str:
        return self.baseline_flag.lstrip("-").replace("-", "_")

    # ── The other direction ──────────────────────────────────────────────────

    def argv(self, values: dict[str, bool]) -> list[str]:
        """Flags that reproduce ``values`` in a child process.

        Spelled as the baseline switch plus the features that are on, which is
        shorter than one flag per feature and reads the way the ladder does.
        """
        argv = [self.baseline_flag] if self.baseline_flag else []
        argv += [f.flag for f in self.features if values.get(f.name)]
        if not self.baseline_flag:
            argv += [
                f"--no-{f.flag.lstrip('-')}"
                for f in self.features
                if not values.get(f.name)
            ]
        return argv

    def argv_as_passed(self, args: argparse.Namespace) -> list[str]:
        """The flags the user actually typed, for a child cell to inherit."""
        argv = []
        if self.baseline_dest and getattr(args, self.baseline_dest, False):
            argv.append(self.baseline_flag)
        for feature in self.features:
            passed = getattr(args, feature.dest, None)
            if passed is None:
                continue
            argv.append(feature.flag if passed else f"--no-{feature.flag.lstrip('-')}")
        return argv

    # ── What the run becomes ─────────────────────────────────────────────────

    def build(self, values: dict[str, bool]) -> Any:
        """The object the executor's constructor takes."""
        return resolve(self.build_target)(**values)

    def csv_str(self, features: Any) -> str:
        """The signature of a built features object.

        Here rather than on each executor's features dataclass, which is where
        it used to be written out: the format is the declaration's business,
        and two copies of it are two chances for a resume to match a row the
        run will not write.

        Read off the object, which is why ``build_target`` must return one that
        exposes every feature under its declared ``name`` — a frozen dataclass
        with those fields being the obvious shape. Reading the values passed in
        instead would record what was *asked for* rather than what the executor
        settled on, and a features object that turns one flag off because
        another is on would then write a signature no resume can match.
        """
        tokens = []
        for feature in self.features:
            try:
                value = getattr(features, feature.name)
            except AttributeError:
                raise TypeError(
                    f"{type(features).__name__} does not expose {feature.name!r}, "
                    f"so the signature of this run cannot be read back from it. "
                    f"What {self.build_target!r} returns has to carry every "
                    f"declared feature as an attribute of that name."
                ) from None
            tokens.append(f"{feature.key}:{int(value)}")
        return ",".join(tokens)

    def signature(self, values: dict[str, bool], compiled: bool = False) -> str:
        """What a run with these settings records in the CSV.

        Built and then read back, rather than formatted off ``values``: a
        features object that normalises its own flags — one that turns streams
        off when compiling, say — must record the string it settled on, and
        that is the string ``--resume`` has to look for. Whether the run
        compiles is part of that: the executor applies ``for_compile`` before
        recording, so the expected string has to as well. Without it a compiled
        unified-model cell looked for ``s:1`` against rows that say ``s:0``,
        never counted them, and re-ran every pass.
        """
        built = self.build(values)
        normalise = getattr(built, "for_compile", None)
        if callable(normalise):
            built = normalise(compiled)
        return self.csv_str(built)

    def values_for(self, enabled: tuple[str, ...]) -> dict[str, bool]:
        """``{feature name: bool}`` for a rung's set of enabled features.

        The join between a sweep rung and both the recorded signature and the
        child argv, so it exists once: the two have to agree or ``--resume``
        matches a row the run will not write.
        """
        return {f.name: f.name in enabled for f in self.features}

    def sweep(self, name: str) -> Sweep | None:
        """The named sweep, or None when this executor does not declare it."""
        return next((s for s in self.sweeps if s.name == name), None)
