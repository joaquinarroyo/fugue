"""What compiling does to each strategy, against how long there is to amortise it.

Every other comparison in this package draws the campaign twice — once without
``torch.compile`` and once with. That reports *within* each configuration and
says nothing about the difference between them, which is what this figure is
for. Comparing the conclusions of two separately-reported analyses instead is a
mistake with a literature of its own: Gelman and Stern (2006), *The American
Statistician* 60:328; Nieuwenhuis et al. (2011), *Nature Neuroscience* 14:1105.

**The response** is one ratio per (experiment, strategy): the mean time with
compilation over the mean time without, each strategy against itself. The
sequential baseline plays no part in it — MPS on E05 is compared with MPS on
E05.

**The predictor** is how long the experiment is, and the figure exists because
that is what the effect turns out to depend on. Compilation is a fixed cost
paid up front and repaid over the run, so what decides whether it is worth
paying is how much run there is. Over E01–E15 the fit explains 46 % of the
variance in the log ratio, against 21 % for the strategy and 19 % for the size
class — the two the chapter used to attribute it to.

**Why the ruler is the sequential run and not each cell's own denominator.**
The natural predictor for "how long is this" is the time without compiling, and
that is exactly the denominator of the ratio. Regressing ``log(T_on / T_off)``
on ``log(T_off)`` puts the same measurement on both sides: noise in ``T_off``
alone drives the correlation negative with no effect present at all. So the
ruler is a *different* measurement of the same quantity — the experiment's
sequential run without compilation, one number per experiment for all four
strategies. For the three concurrent strategies it shares no noise with their
own ratio, and dropping the sequential rows, which are the ones it does share
noise with, leaves the fit standing (R² = 43 %, p < 0.0001).

**What the figure shows.** Four fits of the same slope, about -0.17: ten times
the training length takes the ratio to two thirds, whatever the strategy.
Letting each strategy keep its own slope buys 0.9 points of R² and F(3,52) =
0.49, so they are drawn as what they are. What separates the strategies is the
offset — the fixed cost — and the key names it where it can be read: the
training length at which compiling starts to pay.

**The caveat that belongs with the unified model's number.** For that strategy
``compile=True`` also drops the ambient streams, because CUDA Graph capture is
incompatible with them, so its break-even mixes ``+compile`` with ``-streams``.
The ablation bounds the second term at between -1 and +1.3 % on E01, E06, E12
and E15. The document says so where it reports the number.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fugue.core.executors import baseline_slug, executor_slugs
from fugue.figs.comparisons import Context
from fugue.figs.plotter import (
    EXECUTOR_COLORS,
    EXECUTOR_LABELS,
    EXECUTOR_MARKERS,
    FIG_HEIGHT_IN,
    FIG_WIDTH_IN,
    SUMMARY_SIZE,
    _save,
    _worth_naming,
    executor_label,
    extract_gpu_name,
    filter_by_gpu,
    fit_labels,
    keep_fullest_features,
    keys_above,
    log_ratio_axis,
    place_labels,
    point_label,
    style_axes,
)

#: The file the document includes.
FNAME = "compile_effect.png"

#: Under this many experiments a straight line through them says nothing, so
#: the strategy is drawn as its points and left without one.
MIN_POINTS = 4


@dataclass(frozen=True)
class Fit:
    """One strategy's amortisation line, in the units the figure reads."""

    executor: str
    slope: float
    intercept: float
    r2: float
    #: Training length at which the fit crosses 1: shorter and compiling costs,
    #: longer and it pays.
    breakeven: float


def _plt():
    import matplotlib.pyplot as plt

    return plt


def crossed(groups: pd.DataFrame) -> list[str]:
    """The experiments that ran both ways, which are the ones that have a ratio."""
    ran_both = groups.groupby("exp_id")["compile"].nunique()
    return sorted(ran_both[ran_both > 1].index)


def compile_effect(groups: pd.DataFrame, executors: list[str]) -> pd.DataFrame:
    """One row per (experiment, strategy): its compile ratio and its length.

    The ratio is of means, like the speedup figure and the tables. Averaging
    each pair's ratio would give a different number as soon as there is spread
    and biases upwards by Jensen's inequality — and the repeats are not paired
    anyway, since a repeat of one configuration is not the twin of a repeat of
    the other.
    """
    df = groups[groups["executor"].isin(executors)]
    cell = df.groupby(["exp_id", "executor", "compile"])["T_group"].mean()
    on = cell[cell.index.get_level_values("compile")].droplevel("compile")
    off = cell[~cell.index.get_level_values("compile")].droplevel("compile")

    baseline = baseline_slug()
    length = off[off.index.get_level_values("executor") == baseline].droplevel(
        "executor"
    )
    out = pd.DataFrame({"ratio": on / off}).dropna().reset_index()
    out["length"] = out["exp_id"].map(length).astype(float)
    return out.dropna(subset=["length"])


def _fit(sub: pd.DataFrame, executor: str) -> Fit:
    x, y = np.log(sub["length"]), np.log(sub["ratio"])
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    return Fit(
        executor=executor,
        slope=float(slope),
        intercept=float(intercept),
        r2=1.0 - float((residual**2).sum() / ((y - y.mean()) ** 2).sum()),
        breakeven=float(np.exp(-intercept / slope)) if slope else float("nan"),
    )


def fits(effect: pd.DataFrame) -> list[Fit]:
    """A least-squares line per strategy, in log ratio against log length."""
    return [
        _fit(sub, executor)
        for executor in executor_slugs()
        if len(sub := effect[effect["executor"] == executor]) >= MIN_POINTS
    ]


def law(effect: pd.DataFrame) -> Fit:
    """The one line every strategy is a shifted copy of.

    Drawn as a reference rather than as a fifth series because that is what it
    turned out to be: letting each strategy keep its own slope buys 0.9 points
    of R² over the campaign, F(3,52) = 0.49. What separates them is where the
    line sits, not how steep it is — the fixed cost of compiling, which MPS and
    Ray pay once per process and the unified model once per stacked graph.
    """
    return _fit(effect, "")


def _report(effect: pd.DataFrame, drawn: list[Fit], common: Fit) -> None:
    """The numbers the chapter quotes, printed where the render is logged."""
    print(
        f"  Cells       : {len(effect)}  common law: T^{common.slope:.3f}  "
        f"R^2 {common.r2:.1%}"
    )
    for fit in drawn:
        print(
            f"    {executor_label(fit.executor):18s} slope {fit.slope:+.3f}  "
            f"R^2 {fit.r2:5.1%}  break-even {fit.breakeven:7.0f} s"
        )


def draw(
    effect: pd.DataFrame, drawn: list[Fit], law: Fit, out_dir: Path, gpu_name: str
) -> None:
    """Drawn the way the memory law is, which is the figure it is a sibling of.

    Same shape, same reading: a cloud of measurements, a fitted line per
    strategy, and grey references named in the key rather than written across
    the panel. What each figure puts in the key is the number its fit produced
    — there the exponent that places a strategy between K¹ and K⁰, here the
    training length at which compiling starts to pay.
    """
    plt = _plt()
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), layout="constrained")

    from fugue.figs.i18n import pt

    # The fits are drawn over the lengths that were measured and no further. A
    # line continued past the shortest experiment is an extrapolation the
    # campaign cannot support, and every break-even it reports already sits
    # inside the measured range.
    lo, hi = float(effect["length"].min()), float(effect["length"].max())
    span = np.logspace(np.log10(lo * 0.92), np.log10(hi * 1.08), 64)

    # The two references, drawn before the data and named in the key: one
    # strategy-independent law, and the line it has to cross for compiling to
    # be worth doing. Which side of that line means what is the caption's
    # business — written on the panel it is the axis label said twice.
    ax.plot(
        span,
        np.exp(law.intercept) * span**law.slope,
        color="#d0d0d0",
        lw=1.4,
        ls=(0, (5, 3)),
        zorder=1,
    )
    ax.axhline(1.0, color="#d0d0d0", lw=1.1, zorder=1)

    keys = []
    for fit in drawn:
        sub = effect[effect["executor"] == fit.executor]
        colour = EXECUTOR_COLORS.get(fit.executor, "#999999")
        shape = EXECUTOR_MARKERS.get(fit.executor, "o")
        ax.scatter(
            sub["length"],
            sub["ratio"],
            color=colour,
            marker=shape,
            s=SUMMARY_SIZE,
            edgecolors="white",
            linewidths=0.9,
            zorder=3,
        )
        ax.plot(
            span,
            np.exp(fit.intercept) * span**fit.slope,
            color=colour,
            lw=1.4,
            alpha=0.75,
            zorder=2,
        )
        keys.append(
            plt.Line2D(
                [0],
                [0],
                marker=shape,
                linestyle="none",
                markerfacecolor=colour,
                markeredgecolor="white",
                markersize=6,
                label=pt("compile_effect_key").format(
                    name=EXECUTOR_LABELS.get(fit.executor, fit.executor),
                    breakeven=f"{fit.breakeven:.0f}",
                ),
            )
        )

    # Two names a panel. The best and the worst run on the vertical axis, which
    # here is the experiment compilation helped most and the one it cost most.
    named = _worth_naming(effect.assign(y=effect["ratio"]))
    labels = []
    if not named.empty:
        for exc, part in named.groupby("executor"):
            ax.scatter(
                part["length"],
                part["ratio"],
                color=EXECUTOR_COLORS.get(exc, "#999999"),
                edgecolors="#2b2b2b",
                marker=EXECUTOR_MARKERS.get(exc, "o"),
                s=SUMMARY_SIZE,
                linewidths=0.6,
                zorder=4,
            )
        labels = [
            point_label(ax, r.length, r.ratio, r.exp_id, muted=False)
            for r in named.itertuples()
        ]

    ax.set_xscale("log")
    ax.set_xlim(lo * 0.82, hi * 1.20)
    # Round durations rather than powers of ten: over a range of under two
    # decades the default locator leaves two labels, and the reader is being
    # asked to place a training run of their own on this axis.
    ax.set_xticks(
        [
            mantissa * 10**decade
            for decade in range(0, 5)
            for mantissa in (1, 2, 3, 5)
            if lo * 0.82 <= mantissa * 10**decade <= hi * 1.20
        ]
    )
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _p: f"{v:g} s"))
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    log_ratio_axis(ax, "y", effect["ratio"])

    # The references close the key, after the strategies they bound, and carry
    # the exponent in the same notation the memory law uses for its own.
    keys += [
        plt.Line2D(
            [0],
            [0],
            color="#d0d0d0",
            lw=1.4,
            ls=(0, (5, 3)),
            label=f"{pt('compile_effect_law')}  ($T^{{{law.slope:.2f}}}$)",
        ),
        plt.Line2D([0], [0], color="#d0d0d0", lw=1.4, label=pt("compile_effect_even")),
    ]

    if labels:
        place_labels(
            ax,
            labels,
            named["length"].values,
            named["ratio"].values,
            max_move=3,
            leader=False,
        )
        fit_labels(ax, labels)

    ax.set_xlabel(pt("compile_effect_xlabel"), fontsize=8.5, labelpad=6)
    ax.set_ylabel(pt("compile_effect_ylabel"), fontsize=8.5, labelpad=6)
    style_axes(ax)
    keys_above(ax, keys)
    _save(fig, out_dir, FNAME, gpu_name=gpu_name)


def generate(ctx: Context) -> None:
    """Draw the compile effect against training length, over the crossed design."""
    executors = ctx.executors or executor_slugs()
    groups, _ = keep_fullest_features(
        filter_by_gpu(ctx.groups, ctx.gpu_filter), ctx.individual
    )
    both_ways = crossed(groups)
    exps = [e for e in (ctx.experiments or both_ways) if e in both_ways]

    out_dir = ctx.out_dir / "interaction"
    print("=" * 60)
    print(f"  [interaction] {out_dir.name}")
    if not exps:
        print("  No experiment ran both with and without compilation — skipping.")
        return

    effect = compile_effect(groups[groups["exp_id"].isin(exps)], executors)
    drawn = fits(effect)
    if effect.empty or not drawn:
        print(f"  Fewer than {MIN_POINTS} crossed experiments per strategy — skipping.")
        return

    common = law(effect)
    print(f"  Experiments : {exps}")
    _report(effect, drawn, common)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(effect, drawn, common, out_dir, extract_gpu_name(groups) or "")
    print()


def rows(groups: pd.DataFrame) -> pd.Series:
    """The rows of every experiment that ran both ways.

    A campaign that only ever compiled, or never did, has no effect to measure
    and this comparison disappears from the render — which is how every
    comparison here decides whether it exists.
    """
    return groups["exp_id"].isin(crossed(groups))
