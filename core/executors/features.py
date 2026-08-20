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
from dataclasses import dataclass
from pkgutil import resolve_name
from typing import Any


@dataclass(frozen=True)
class Feature:
    """One switch an executor exposes on the command line."""

    #: Constructor keyword, e.g. ``vectorized_fwd``.
    name: str
    #: How it is spelled on the command line, e.g. ``--enable-vectorized-fwd``.
    #: Unique across executors; ``register_spec`` rejects a collision.
    flag: str
    #: Its token in the recorded signature, e.g. ``vf`` in ``vf:1,s:1,fl:0``.
    #: A data key: it is what ``figs`` matches rungs by, and what every run
    #: already recorded is keyed under.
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

    ``build_target`` names the callable that turns ``{feature name: bool}``
    into whatever the executor's constructor takes. That object must expose
    ``to_csv_str()``: it is the single implementation of the recorded
    signature, so the string a campaign matches on resume is by construction
    the string the run will write.
    """

    features: tuple[Feature, ...] = ()
    #: Flag that turns every feature off at once, e.g. the paper-equivalent
    #: baseline. Empty when the executor has no such notion.
    baseline_flag: str = ""
    baseline_help: str = ""
    sweeps: tuple[Sweep, ...] = ()
    #: ``"module:callable"``, resolved on first use.
    build_target: str = ""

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
        return resolve_name(self.build_target)(**values)

    def signature(self, values: dict[str, bool]) -> str:
        """What a run with these settings records in the CSV."""
        return str(self.build(values).to_csv_str())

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
