"""What ``fugue plots`` can draw, and where each drawing gets its rows.

``gen_all_plots`` used to name its four comparisons in an if-chain, each with a
call signature of its own, a ``--<name>-gpu`` flag written out by hand, and — in
the ablation's case — its row filter spelled out in the driver, which meant the
generic entry point knew what a ``features`` signature was. A fifth
comparison meant editing the parser, the chain and the filter block.

A comparison declares itself here instead:

* ``generate(ctx)`` draws it, taking one context rather than a bespoke
  signature;
* ``rows(groups)`` says which rows it draws from, which is what ``--<slug>-gpu
  auto`` resolves against — so knowing that the ablation lives in a particular
  column belongs to the ablation, not to the driver;
Nothing declares whether it is drawn: a comparison whose ``rows`` select
nothing is skipped, so a campaign without a sweep grows no ablation figures and
one without scheduled workloads grows no HPO ones. That used to be a ``default``
flag, which stood in for "we cannot tell from the data" — but ``rows`` can tell,
and the flag made a plugin's own study invisible until somebody guessed its
name.

Both targets are import paths, resolved on first use, so listing what can be
drawn costs nothing.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fugue.helpers.targets import resolve


@dataclass(frozen=True)
class Context:
    """Everything a comparison needs to draw itself.

    One object rather than eight positional arguments per comparison: what the
    driver has to offer is the same for all of them, and each takes what it
    uses.
    """

    groups: pd.DataFrame
    individual: pd.DataFrame
    out_dir: Path
    gpu_filter: str | None = None
    executors: list[str] | None = None
    experiments: list[str] | None = None
    no_summary: bool = False


@dataclass(frozen=True)
class Comparison:
    """One thing ``fugue plots`` knows how to draw."""

    slug: str
    help: str
    #: Offers ``--<slug>-executors``; false for a comparison whose series are
    #: not executors.
    selectable_executors: bool = True
    #: ``generate(ctx) -> None``, or the ``"module:attr"`` path of one.
    target: str | Callable[[Context], None] = ""
    #: ``rows(groups) -> Series[bool]``, or the ``"module:attr"`` path of one.
    #: Absent means every row, which is the right answer for a comparison that
    #: filters nothing out.
    rows_target: str | Callable[[pd.DataFrame], Any] = ""

    def generate(self, ctx: Context) -> None:
        resolve(self.target)(ctx)

    def rows(self, groups: pd.DataFrame) -> Any:
        """Mask of the rows this comparison draws from."""
        if not self.rows_target:
            return pd.Series(True, index=groups.index)
        return resolve(self.rows_target)(groups)


_REGISTRY: dict[str, Comparison] = {}


def register_comparison(spec: Comparison) -> Comparison:
    """Add a comparison, rejecting a slug that is already taken."""
    if spec.slug in _REGISTRY:
        raise ValueError(f"comparison {spec.slug!r} is already registered")
    _REGISTRY[spec.slug] = spec
    return spec


def get_comparison(slug: str) -> Comparison:
    if slug not in _REGISTRY:
        known = ", ".join(_REGISTRY)
        raise ValueError(f"unknown comparison {slug!r}. Registered: {known}")
    return _REGISTRY[slug]


def comparisons() -> list[Comparison]:
    """Every registered comparison, in registration order."""
    return list(_REGISTRY.values())


def comparison_slugs() -> list[str]:
    return list(_REGISTRY)


# ── Built-ins ────────────────────────────────────────────────────────────────
# Registered by import path so that listing what can be drawn does not import
# matplotlib. Order is the order they are drawn in.

register_comparison(
    Comparison(
        slug="base",
        help="executors on ensemble / CV / multi-model runs",
        target="fugue.figs.gen_comparison:generate_base",
        rows_target="fugue.figs.gen_comparison:rows_base",
    )
)

register_comparison(
    Comparison(
        slug="hpo",
        help="executors and schedulers on hyperparameter sweeps",
        target="fugue.figs.gen_comparison:generate_hpo",
        rows_target="fugue.figs.gen_comparison:rows_hpo",
    )
)

register_comparison(
    Comparison(
        slug="workload",
        help="executors on every run, one figure per workload type",
        target="fugue.figs.gen_comparison:generate_workload",
        rows_target="fugue.figs.gen_comparison:rows_workload",
    )
)

register_comparison(
    Comparison(
        slug="interaction",
        help="what compiling did to each strategy, as one ratio per experiment",
        target="fugue.figs.interaction:generate",
        rows_target="fugue.figs.interaction:rows",
    )
)

register_comparison(
    Comparison(
        slug="tradeoffs",
        help="what concurrency costs, on the axes where the cost varies",
        target="fugue.figs.tradeoffs:generate",
        rows_target="fugue.figs.tradeoffs:rows",
    )
)
register_comparison(
    Comparison(
        slug="quality",
        help="what the concurrency cost in accuracy and loss",
        selectable_executors=False,
        target="fugue.figs.gen_quality:generate_comparison",
    )
)

register_comparison(
    Comparison(
        slug="ablation",
        help="the unified model's feature ladder, rung by rung",
        selectable_executors=False,
        target="fugue.figs.studies.ablation:generate_comparison",
        rows_target="fugue.figs.studies.ablation:rows",
    )
)
