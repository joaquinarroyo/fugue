"""The compile factor, as one figure instead of two reports.

Every other comparison in this package draws the campaign twice — once without
``torch.compile`` and once with — and the document stacks the two as (a) and
(b). That is the right shape for reporting *within* each configuration, and the
wrong one for the claim the thesis actually makes, which is about the
difference between them: the effect of compilation depends on the strategy and
not on the model. A claim about a difference has to be drawn as a difference.
Comparing the conclusions of two separately-reported analyses instead is a
mistake with a literature of its own — Gelman and Stern (2006), *The American
Statistician* 60:328; Nieuwenhuis et al. (2011), *Nature Neuroscience* 14:1105.

So: one panel, one bar per (experiment, strategy), and the bar is the ratio of
the two configurations. It stands on 1 and grows down when compilation helped,
up when it cost — see ``floor`` in :func:`fugue.figs.plotter._bar_plot` for why
a ratio's zero is 1 and not 0.

The design is crossed, so the figure covers every experiment that ran both
ways rather than a workload family: the base comparison and the HPO one are
two halves of one factorial, and the factor is the same factor in both.

An executor that schedules trials contributes one series all the same. Ray runs
E12–E15 under four schedulers, and its ratio there is the mean of the four
against the mean of the four — the effect of compiling *on Ray*, which is the
factor this figure crosses. Splitting it four ways would answer a different
question and cost the figure its one-series-per-strategy reading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fugue.core.executors import executor_slugs
from fugue.figs.comparisons import Context
from fugue.figs.plotter import (
    _metric_figure,
    add_series_key,
    extract_gpu_name,
    filter_by_gpu,
    keep_fullest_features,
    make_series_palette,
    series_order,
)

#: The file the document includes. One figure, so one name.
FNAME = "compile_effect.png"


def _crossed(groups: pd.DataFrame) -> list[str]:
    """The experiments that were run both ways, which are the ones this covers.

    An experiment measured under one configuration only has no ratio to draw,
    and a bar of NaN reads as a missing measurement rather than as a cell the
    design never filled.
    """
    both = groups.groupby("exp_id")["compile"].nunique()
    return sorted(both[both > 1].index)


def compile_effect(groups: pd.DataFrame, executors: list[str]) -> pd.DataFrame:
    """Time with compilation over time without, per experiment and strategy.

    The bar is a ratio of means, like the speedup figure and the tables: the
    mean of the runs that compiled over the mean of the runs that did not.
    Averaging each pair's ratio would give a different number as soon as there
    is spread, and biases upwards by Jensen's inequality — and the runs are not
    paired anyway, since a repeat of one configuration is not the twin of a
    repeat of the other.

    The spread that travels with it is that of the two cells, propagated to
    first order: a ratio's relative error is the two relative errors in
    quadrature. It describes the variability observed across repeats, which on
    two or three of them is a rough number and is drawn as one.
    """
    df = groups[groups["executor"].isin(executors)]
    cells = (
        df.groupby(["exp_id", "executor", "compile"])["T_group"]
        .agg(["mean", "std"])
        .reset_index()
    )
    on = cells[cells["compile"]].set_index(["exp_id", "executor"])
    off = cells[~cells["compile"]].set_index(["exp_id", "executor"])
    paired = on.join(off, lsuffix="_on", rsuffix="_off", how="inner").reset_index()
    if paired.empty:
        return paired

    paired["mean"] = paired["mean_on"] / paired["mean_off"]
    relative = np.sqrt(
        (paired["std_on"] / paired["mean_on"]) ** 2
        + (paired["std_off"] / paired["mean_off"]) ** 2
    )
    paired["std"] = paired["mean"] * relative.fillna(0.0)
    return add_series_key(paired, ["executor"])[
        ["exp_id", "executor", "series_key", "mean", "std"]
    ]


def generate(ctx: Context) -> None:
    """Draw the interaction, over every experiment the design crossed."""
    from fugue.figs.i18n import pt

    executors = ctx.executors or executor_slugs()
    groups, _ = keep_fullest_features(
        filter_by_gpu(ctx.groups, ctx.gpu_filter), ctx.individual
    )
    crossed = _crossed(groups)
    exps = [e for e in (ctx.experiments or crossed) if e in crossed]

    out_dir = ctx.out_dir / "interaction"
    print("=" * 60)
    print(f"  [interaction] {out_dir.name}")
    if not exps:
        print("  No experiment ran both with and without compilation — skipping.")
        return

    agg = compile_effect(groups[groups["exp_id"].isin(exps)], executors)
    if agg.empty:
        print("  No strategy ran both ways — skipping.")
        return

    print(f"  Experiments : {exps}")
    series_keys = series_order(agg, executors, ["executor"])
    print(f"  Series      : {series_keys}")

    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = extract_gpu_name(groups)
    if gpu_name:
        print(f"  GPU         : {gpu_name}")

    _metric_figure(
        agg,
        exps,
        series_keys,
        make_series_palette(series_keys, ["executor"]),
        pt("compile_effect_ylabel"),
        out_dir,
        FNAME,
        gpu_name=gpu_name,
        reference=1.0,
        ratio=True,
    )
    print()


def rows(groups: pd.DataFrame) -> pd.Series:
    """The rows of every experiment that ran both ways.

    A campaign that only ever compiled, or never did, has no interaction to
    draw and this comparison disappears from the render — which is how every
    comparison here decides whether it exists.
    """
    return groups["exp_id"].isin(_crossed(groups))
