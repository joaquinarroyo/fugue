"""What concurrency costs, in the axes where the cost actually varies.

Three figures, one question each, drawn over *every* experiment rather than a
selection. They exist because the pair they join — utilisation against time,
and energy against memory — answered less than it looked:

* **Energy tracked time.** In the campaign that motivated these figures,
  ``log E_rel = 0.900 log T_rel``
  with R² = 0.815, and the median gap between the two axes is 1.7 %, under
  the noise between repetitions. A figure of energy against memory spends one
  of its two axes on a copy of another figure's. What *is* new is the factor
  the two differ by — average power — so that is what :func:`plot_power_time`
  puts on an axis, with energy as the isocurves of ``E = P · T``.
* **Utilisation predicts nothing.** ``corr(util_rel, T_rel) = -0.079``, R² =
  0.006. That is the thesis's own point, and it is better made in the text
  than by a scatter whose apparent slope came from which four experiments the
  figure drew.
* **The executor's signal lives in memory.** Of the variance in the ratios,
  the executor explains 0.9 % in time and 3.0 % in energy — neither
  significant — against 53 % in peak VRAM, where the unified model wins all
  eleven. And that cost follows a law in the number of jobs, which
  :func:`plot_vram_law` draws as one.

The third figure answers the question a mean cannot: not "how much on
average" but "on how many workloads". That is a data profile — the ratio of
each workload against a *fixed* baseline, accumulated — which sidesteps the
switching phenomenon a performance profile against the best solver has.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fugue.core.executors import baseline_slug, executor_slugs
from fugue.core.workloads import workload_slugs
from fugue.figs.comparisons import Context
from fugue.figs.i18n import pt
from fugue.figs.plotter import (
    EXECUTOR_COLORS,
    EXECUTOR_LABELS,
    EXECUTOR_MARKERS,
    FIG_HEIGHT_IN,
    FIG_WIDTH_IN,
    RATIO_TICKS,
    SUMMARY_SIZE,
    _best_scheduler,
    _save,
    build_vram_df,
    compile_slices,
    exp_sizes,
    experiments_for_modes,
    extract_gpu_name,
    faceted_scatter,
    filter_by_gpu,
    fit_labels,
    keep_fullest_features,
    keys_above,
    log_ratio_axis,
    place_labels,
    point_label,
    slice_by_compile,
    style_axes,
)

#: Energy is the product of the two axes of the first figure, so a constant
#: energy ratio is a straight line there. The candidates are the round ratios;
#: which of them appear is decided by the data, since a line outside the panel
#: is clipped and only the ones crossing it get named.
EDP_LEVELS = RATIO_TICKS

#: Power sits in a narrow band around 1, so the ratio ticks the wider figures
#: use would leave that axis with two labels.
POWER_TICKS = (0.5, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 3.0)


def _plt():
    import matplotlib.pyplot as plt

    return plt


def build_long(ctx: Context, compile_: bool) -> pd.DataFrame:
    """One row per (experiment, executor), every metric relative to its baseline.

    The baseline is each experiment's own sequential run, so the ratios are
    comparable across workloads that differ by two orders of magnitude in
    absolute time.
    """
    from fugue.figs.gen_tables import get_k, load_registry

    baseline = baseline_slug()
    executors = ctx.executors or executor_slugs()
    exps = ctx.experiments or experiments_for_modes(ctx.groups, workload_slugs())
    groups, kept = keep_fullest_features(
        filter_by_gpu(ctx.groups, ctx.gpu_filter),
        filter_by_gpu(ctx.individual, ctx.gpu_filter),
    )
    individual = ctx.individual if kept is None else kept
    gdf, idf = slice_by_compile(groups, individual, exps, compile_)
    gdf = _best_scheduler(gdf[gdf["executor"].isin(executors)])
    idf = idf[idf["executor"].isin(executors)] if not idf.empty else idf

    metrics = (
        gdf.groupby(["exp_id", "executor"])[["T_group", "energy_group"]]
        .mean()
        .reset_index()
    )
    vram = build_vram_df(gdf, idf, executors)
    col = "series_key" if "series_key" in vram.columns else "executor"
    vram = (
        vram.groupby(["exp_id", col])["vram_peak_mb"]
        .mean()
        .reset_index()
        .rename(columns={col: "executor"})
    )
    df = metrics.merge(vram, on=["exp_id", "executor"], how="left")
    base = df[df["executor"] == baseline].set_index("exp_id")
    df = df[df["exp_id"].isin(base.index)].copy()
    df["t_rel"] = [
        t / base.loc[e, "T_group"] for e, t in zip(df["exp_id"], df["T_group"])
    ]
    df["e_rel"] = [
        j / base.loc[e, "energy_group"]
        for e, j in zip(df["exp_id"], df["energy_group"])
    ]
    df["v_rel"] = [
        v / base.loc[e, "vram_peak_mb"]
        for e, v in zip(df["exp_id"], df["vram_peak_mb"])
    ]
    # Average power: the factor by which energy and time differ. Everything
    # this pair of figures says that the time figures do not is in here.
    df["p_rel"] = df["e_rel"] / df["t_rel"]
    # And the same quantity in watts. A relative power of 1.00x reads as
    # "concurrency does not make the card pull harder", but it reads the same
    # way when the card is against its own limit and cannot pull harder --
    # and the document has no absolute figure anywhere to tell the two apart.
    df["p_abs"] = df["energy_group"] / df["T_group"]
    # The speedup is the reciprocal of the relative time, carried as its own
    # column because a law is read on the axis it is stated on: "grows as
    # K^0.61" is a sentence about speedup, not about 1/speedup.
    df["s_rel"] = 1.0 / df["t_rel"]
    # Efficiency rather than consumption, so that the law reads the way its two
    # siblings do: more is better, and the exponent is what K buys.
    df["f_rel"] = 1.0 / df["e_rel"]
    # How many jobs the group had, as the runs recorded it. The registry says
    # what the experiment is *today*: editing a committee size would relabel
    # the x axis of a law fitted over runs that never used that size. The
    # registry is the fallback for results written before the column existed.
    registry = load_registry()
    recorded = gdf.groupby("exp_id")["K"].median() if "K" in gdf.columns else None

    def jobs(exp_id: str) -> int:
        if recorded is not None and exp_id in recorded.index:
            value = recorded[exp_id]
            if pd.notna(value):
                return int(value)
        return get_k(registry.get(exp_id, {}))

    df["k"] = [jobs(e) for e in df["exp_id"]]
    # Only time is required of every row. Dropping a pair here for a missing
    # energy reading would take it out of the VRAM law and the time profile
    # too, which do not use energy — one NVML failure would silently move a
    # published percentage and a fitted exponent.
    df["compiled"] = bool(compile_)
    return df[df["executor"] != baseline].dropna(subset=["t_rel"])


def _exec_keys(df: pd.DataFrame) -> list:
    plt = _plt()
    return [
        plt.Line2D(
            [0],
            [0],
            marker=EXECUTOR_MARKERS.get(e, "o"),
            linestyle="none",
            markerfacecolor=EXECUTOR_COLORS.get(e, "#999"),
            markeredgecolor="white",
            markersize=6,
            label=EXECUTOR_LABELS.get(e, e),
        )
        for e in df["executor"].unique()
    ]


# ── 1. Power against time, with energy as isocurves ──────────────────────────


def _power_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows this figure draws, on the coordinates it draws them on."""
    out = frame.dropna(subset=["p_rel"]).copy()
    if out.empty:
        return out
    out["x"], out["y"] = out["t_rel"], out["p_rel"]
    out = out.reset_index(drop=True)
    out["size"] = exp_sizes(out)
    return out


def plot_power_time(
    df: pd.DataFrame,
    out_dir: Path,
    gpu_name: str | None,
    *,
    scale_df: pd.DataFrame | None = None,
) -> None:
    """Where the energy went: how much longer it ran, and how hard it pulled.

    Energy is the product of the two axes, so a constant energy ratio is a
    straight line of slope -1 here and the figure carries a third metric
    without spending an axis on it. Following the plane used for the same
    comparison in the MPS/MIG co-execution literature.

    Faceted by size class like its two siblings, and for the same reason: the
    question underneath is what a strategy costs on one axis to save on the
    other, and the answer turns out to depend on how big the models are. One
    panel held all forty-five points and said only "power is about 1x".
    """
    df = _power_frame(df)
    if df.empty:
        print("  Skipping power plot: no energy readings")
        return
    # The frame, the isocurves and the ticks come from every compile slice at
    # once when the caller has them: the document stacks the two and a
    # reference curve that moves between the panels is not a reference.
    extent = df if scale_df is None else _power_frame(scale_df)
    if extent.empty:
        extent = df

    # Only the levels the data reaches, and at most a handful: every round
    # ratio drawn at once is a hatch pattern, not a reference.
    lo_e, hi_e = float(extent["e_rel"].min()), float(extent["e_rel"].max())
    levels = [level for level in EDP_LEVELS if lo_e * 0.9 <= level <= hi_e * 1.1]
    # Three at most, because there are three dash patterns to tell them
    # apart with, and a fourth grey diagonal is a hatch rather than a
    # reference.
    while len(levels) > 3:
        levels = levels[::2]
    span = np.logspace(
        np.log10(float(extent["x"].min()) * 0.7),
        np.log10(float(extent["x"].max()) * 1.4),
        64,
    )

    # One dash pattern per level, so a curve identifies itself. The level used
    # to be written beside the line, which put grey strings across the data in
    # the one panel that had room and left the other two unexplained; and the
    # panels share their axes, so the same curve is in the same place in all
    # three and the words only had to exist once. In the key they exist once
    # and belong to every panel.
    styles = ((0, (1, 1.8)), (0, (4, 2.2)), "solid")[-len(levels) :]

    def isocurves(ax, index: int) -> None:
        """The third metric, as the lines where it is constant.

        Energy is the product of the two axes, so a fixed energy ratio is a
        straight line of slope -1 here and the figure carries a third metric
        without spending an axis on it.
        """
        for level, style in zip(levels, styles):
            # Above the grid, not under it. `style_axes` sets axisbelow, which
            # parks the grid at 0.5, so a reference at 0 is drawn beneath the
            # ruling it is meant to be read against — and a dash pattern
            # crossed by grid lines stops being a dash pattern.
            ax.plot(span, level / span, color="#d0d0d0", lw=1.0, ls=style, zorder=0.8)

    fig = faceted_scatter(
        df,
        xlabel=pt("tradeoff_xlabel"),
        ylabel=pt("tradeoff_ylabel"),
        x_is_ratio=True,
        gpu_name=gpu_name,
        baseline_star=True,
        # Power spans less than a factor of two, so the ratio ticks the wider
        # figures use would leave this axis with two labels.
        y_ticks=POWER_TICKS,
        underlay=isocurves,
        extra_keys=[
            _plt().Line2D(
                [0],
                [0],
                color="#c8c8c8",
                lw=1.4,
                ls=style,
                label=pt("tradeoff_iso").format(level=f"{level:g}"),
            )
            for level, style in zip(levels, styles)
        ],
        limits_from=extent,
    )
    if fig is None:
        print("  Skipping power plot: no size class to draw")
        return
    _save(fig, out_dir, "tradeoff_power_time.png", gpu_name=gpu_name)

    # The absolute figure the relative one cannot give. Printed rather than
    # drawn: it is four numbers per size class, and what the text needs from
    # them is whether the card was near its envelope, not their shape.
    if "p_abs" in df.columns:
        print("  [power] potencia media absoluta (W), por clase de tamaño:")
        for size in sorted(set(df["size"].dropna())):
            sub = df[df["size"] == size]
            per_ex = sub.groupby("executor")["p_abs"].mean().sort_values()
            cells = "  ".join(f"{k}={v:.1f}" for k, v in per_ex.items())
            print(f"    {size:<8} {cells}   máx={sub['p_abs'].max():.1f}")


# ── 2. The memory law ────────────────────────────────────────────────────────


#: Two points of one column closer than this in log VRAM hide each other
#: outright, so they get pushed apart. Deliberately well under a marker
#: diameter, which over these panels is about 0.15: half-overlapping pairs are
#: common and still readable, and nudging every one of them turned the columns
#: into fans and made the K axis look approximate.
COLLISION_GAP = 0.025

#: How far apart, as a factor on K. Small enough that the pair still reads as
#: one column and nobody mistakes it for a different job count.
COLLISION_NUDGE = 0.028


def _spread(frame: pd.DataFrame, rows: list) -> None:
    """Fan a stack of coincident points out along x, centred on their column."""
    if len(rows) < 2:
        return
    offsets = np.linspace(-1.0, 1.0, len(rows))
    for row, offset in zip(rows, offsets):
        frame.loc[row, "k_drawn"] *= 1 + COLLISION_NUDGE * offset


def plot_vram_law(
    df: pd.DataFrame,
    out_dir: Path,
    gpu_name: str | None,
    *,
    scale_df: pd.DataFrame | None = None,
    col: str = "v_rel",
    ylabel_key: str = "vram_law_ylabel",
    fname: str = "tradeoff_vram_law.png",
    law_key: str = "vram_law",
) -> None:
    """What each strategy pays, or gains, as the number of jobs grows.

    Drawn for memory and for speed, because the two exponents are the result
    read together: a strategy that buys time as K^a while paying memory as K^b
    is described by the pair, and one of them alone says nothing about the
    trade. The two reference lines mean the same thing on both axes — ``y = K``
    is proportional to the group size and ``y = 1`` is indifferent to it.

    The two reference lines are the ends of the range a strategy can land in:
    ``y = K`` is every job paying for its own copy, ``y = 1`` is a group that
    costs what one job costs. The fitted exponent says where between them each
    strategy sits, which is a number the scatter of the same data could not
    produce.
    """
    plt = _plt()
    sub = df[(df["k"] > 0) & df[col].notna()]
    if sub.empty:
        print(f"  Skipping {fname}: no job counts in the registry")
        return
    # Same reason as the power plane: a pair taller than this cannot share a
    # page with text, and LaTeX answers by emptying the page before it.
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), layout="constrained")

    ks = np.logspace(
        np.log10(sub["k"].min() * 0.85), np.log10(sub["k"].max() * 1.15), 32
    )
    # The two references are named in the key above and not on the panel. In
    # here they had to be written wherever the line still was — one along a
    # diagonal that leaves the frame, the other floating over the cloud at the
    # right edge — which put two grey sentences in the middle of the data,
    # each anchored somewhere the reader has no reason to look. The key is
    # already where the exponents are read, and that is the comparison: the
    # fitted exponent of each strategy against the K¹ and K⁰ it sits between.
    # The dash tells the two references apart there, so they are drawn as they
    # are labelled — the upper bound dashed, the lower one solid.
    ax.plot(ks, ks, color="#d0d0d0", lw=1.1, ls=(0, (5, 3)), zorder=1)
    ax.axhline(1.0, color="#d0d0d0", lw=1.1, zorder=1)

    # Two runs of the same column that landed on the same memory sit exactly on
    # top of each other, and one of them is invisible — E14's pair at K=8 is
    # the case in this campaign. They get pushed apart along x, symmetrically,
    # by a factor small enough that nobody reads it as a different K: the
    # column is a category, and the axis it sits on is only there to order the
    # categories.
    sub = sub.copy()
    sub["k_drawn"] = sub["k"].astype(float)
    for _k, column in sub.groupby("k"):
        order = column.sort_values(col).index
        stacked, previous = [], None
        for i in order:
            here = np.log(sub.loc[i, col])
            if previous is not None and here - previous > COLLISION_GAP:
                _spread(sub, stacked)
                stacked = []
            stacked.append(i)
            previous = here
        _spread(sub, stacked)

    # Best and worst of every column, which is this figure's version of the
    # rule its siblings use: they name the best and the worst of each panel,
    # and here the comparison that means something is between the strategies
    # that ran the *same number of jobs*. Comparing across K would be
    # comparing a group of two against a group of fifteen.
    #
    # The baseline is not among them — it is the reference every ratio is
    # taken against, so it cannot be the best or the worst of anything, and
    # `build_long` has already dropped it.
    named = pd.concat(
        [
            column.loc[sorted({column[col].idxmin(), column[col].idxmax()})]
            for _k, column in sub.groupby("k")
            if len(column) > 1
        ]
    )

    keys = []
    has_both = "compiled" in sub.columns and sub["compiled"].nunique() > 1
    for exc, grp in sub.groupby("executor"):
        colour = EXECUTOR_COLORS.get(exc, "#999999")
        shape = EXECUTOR_MARKERS.get(exc, "o")
        # The factor is drawn but not fitted apart. Split by configuration the
        # two exponents differ by less than their combined standard error in
        # every strategy and every metric —0.18 +- 0.29 on the widest of them—
        # so two fits report a difference the data does not carry. Pooled, the
        # fit has thirty points instead of fifteen and the estimate is tighter;
        # the fill still says which configuration a point came from.
        for compiled, part in grp.groupby("compiled") if has_both else [(False, grp)]:
            ax.scatter(
                part["k_drawn"],
                part[col],
                color=colour if not compiled else "white",
                edgecolors=colour if compiled else "white",
                marker=shape,
                s=SUMMARY_SIZE,
                linewidths=1.2 if compiled else 0.9,
                zorder=3,
            )
        label = EXECUTOR_LABELS.get(exc, exc)
        # Two distinct job counts at least: with one, the log-x values are
        # identical, the fit is rank-deficient and numpy still returns a
        # finite slope — which would go into the key as a measured exponent.
        # One fit over both configurations. Split by it, the two exponents
        # differ by less than their combined standard error in every strategy
        # and every metric — 0.18 +- 0.29 on the widest — so two fits would
        # report a difference the data does not carry. Pooled, the fit has
        # thirty points instead of fifteen; the fill still says which
        # configuration each point came from.
        if len(grp) >= 3 and grp["k"].nunique() >= 2:
            slope, intercept = np.polyfit(np.log(grp["k"]), np.log(grp[col]), 1)
            ax.plot(
                ks,
                np.exp(intercept) * ks**slope,
                color=colour,
                lw=1.4,
                alpha=0.75,
                zorder=2,
            )
            label = f"{label}  ($K^{{{slope:.2f}}}$)"
        keys.append(
            plt.Line2D(
                [0],
                [0],
                marker=shape,
                linestyle="none",
                markerfacecolor=colour,
                markeredgecolor="white",
                markersize=6,
                label=label,
            )
        )

    # One call per strategy rather than one for all of them: ``scatter`` takes a
    # list of colours but a single marker, and these points have to carry the
    # same shape as the cloud they are the extremes of.
    for exc, part in named.groupby("executor"):
        ax.scatter(
            part["k_drawn"],
            part[col],
            color=EXECUTOR_COLORS.get(exc, "#999999"),
            edgecolors="#2b2b2b",
            marker=EXECUTOR_MARKERS.get(exc, "o"),
            s=SUMMARY_SIZE,
            linewidths=0.6,
            zorder=4,
        )
    labels = [
        point_label(ax, r.k_drawn, getattr(r, col), r.exp_id, muted=False)
        for r in named.itertuples()
    ]

    # The y = K reference runs far above the data, and letting it drive the
    # autoscale left the top third of the panel empty with the fitted curves
    # squashed below. The axis belongs to the measurements — to every compile
    # slice's, when the caller has them, because the document stacks the two.
    extent = (
        sub
        if scale_df is None
        else scale_df[(scale_df["k"] > 0) & scale_df[col].notna()]
    )
    if extent.empty:
        extent = sub
    ax.set_ylim(float(extent[col].min()) * 0.85, float(extent[col].max()) * 1.2)
    ax.set_xscale("log")
    # White at the right edge. Without it the last column's name runs into the
    # frame, and a figure that ends flush against its own border reads as
    # cropped.
    ax.set_xlim(float(extent["k"].min()) * 0.80, float(extent["k"].max()) * 1.45)
    ax.set_xticks(sorted(extent["k"].unique()))
    ax.set_xticklabels([f"{int(k)}" for k in sorted(extent["k"].unique())])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    log_ratio_axis(ax, "y", extent[col])

    # The references close the key, after the strategies whose exponents they
    # bound, and carry that exponent in the same notation the fits use.
    keys += [
        plt.Line2D(
            [0],
            [0],
            color="#d0d0d0",
            lw=1.4,
            ls=style,
            label=f"{pt(key)}  ($K^{{{exponent}}}$)",
        )
        for key, style, exponent in (
            (f"{law_key}_upper", (0, (5, 3)), 1),
            (f"{law_key}_lower", "-", 0),
        )
    ]

    if labels:
        place_labels(
            ax,
            labels,
            named["k_drawn"].values,
            named[col].values,
            max_move=3,
            leader=False,
        )
        fit_labels(ax, labels)

    ax.set_xlabel(pt("vram_law_xlabel"), fontsize=8.5, labelpad=6)
    ax.set_ylabel(pt(ylabel_key), fontsize=8.5, labelpad=6)
    style_axes(ax)
    keys_above(ax, keys)
    _save(fig, out_dir, fname, gpu_name=gpu_name)


# ── 3. On how many workloads, not by how much on average ─────────────────────


def plot_profile(
    df: pd.DataFrame,
    out_dir: Path,
    gpu_name: str | None,
    *,
    scale_df: pd.DataFrame | None = None,
) -> None:
    """For each factor, on what fraction of the workloads a strategy reaches it.

    A geometric mean says how much a strategy wins by and hides where it does
    not win at all. This reads the other way: at 0.5 on the horizontal axis,
    each curve says on what share of the campaign that strategy at least
    halved the metric. Ratios are taken against the fixed sequential baseline
    rather than against the best strategy, so a curve does not move when
    another strategy is added or removed.

    This is the one figure of the package that keeps a panel per compile
    configuration *and* whose factor would have fitted inside it. Both
    configurations were drawn here for a while, colour by strategy and dash by
    configuration, which is what the bar figures do with shade and what HFTA
    does with line style. It did not survive the page: three step curves in a
    panel are three readings, six in the same 0.5x-to-0.95x band are a knot.
    The memory panel held up and the time panel did not, and a figure whose two
    halves need different treatments is two figures.

    So the pair stays, sized over both slices through *scale_df* — the reader
    is comparing panels, and they have to be the same panel twice.

    Each panel is also emitted on its own. The pair reads a trade-off, which is
    a claim about two dimensions and belongs where the document crosses them;
    a chapter that takes one dimension per section needs the time panel in the
    section about time and the memory panel in the one about memory, and a
    figure carrying both lands one of them under a heading that is not
    discussing it.
    """
    for panel in (None, "t_rel", "v_rel"):
        _profile_figure(df, out_dir, gpu_name, scale_df=scale_df, only=panel)


def _profile_figure(
    df: pd.DataFrame,
    out_dir: Path,
    gpu_name: str | None,
    *,
    scale_df: pd.DataFrame | None = None,
    only: str | None = None,
) -> None:
    """The profile as one figure: both panels, or the single one *only* names."""
    plt = _plt()
    panels: tuple[tuple[str, str], ...] = (
        ("t_rel", pt("profile_time")),
        ("v_rel", pt("profile_vram")),
    )
    if only:
        panels = tuple(p for p in panels if p[0] == only)
    suffix = {"t_rel": "_time", "v_rel": "_vram"}.get(only or "", "")
    # A single panel keeps the pair's proportion instead of half its width at
    # full height, which comes out nearly square: scaled to the text block a
    # square figure is half a page tall, and the document places it alone.
    size = (
        (FIG_WIDTH_IN, FIG_HEIGHT_IN)
        if len(panels) > 1
        else (FIG_WIDTH_IN * 0.78, FIG_HEIGHT_IN * 0.78)
    )
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=size,
        layout="constrained",
        squeeze=False,
    )
    axes = axes[0]

    # One denominator for every curve: the experiments the slice covers. A
    # curve normalised by its own count would read as "share of the campaign"
    # while measuring a share of whatever that executor happened to record,
    # and the curves are compared against each other.
    # Runs and not experiments: with both compile configurations in the frame
    # each experiment contributes two, and a share out of fifteen would go
    # past 100 %. What the curve says is on what fraction of the campaign's
    # runs the strategy reached that factor.
    total = len(df) / df["executor"].nunique() if df["executor"].nunique() else 1
    for ax, (col, title) in zip(axes, panels):
        sub = df.dropna(subset=[col])
        # The horizontal axis spans every compile slice, when the caller has
        # them: the document stacks the two and the curves are read against
        # each other across the pair.
        extent = sub if scale_df is None else scale_df.dropna(subset=[col])
        if extent.empty:
            extent = sub
        for exc, grp in sub.groupby("executor"):
            ratios = np.sort(grp[col].to_numpy())
            share = np.arange(1, len(ratios) + 1) / total
            # Out to the right edge: once a strategy reaches 100 % it stays
            # there, and stopping at its last point made the three curves look
            # like they had different supports.
            edge = float(extent[col].max()) * 1.15
            ax.step(
                np.concatenate([ratios, [edge]]),
                np.concatenate([share, share[-1:]]),
                where="post",
                color=EXECUTOR_COLORS.get(exc, "#999999"),
                lw=1.8,
                solid_joinstyle="round",
            )
        ax.axvline(1.0, color="#d8d8d8", lw=1, zorder=1)
        log_ratio_axis(ax, "x", extent[col])
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", "25 %", "50 %", "75 %", "100 %"])
        ax.set_xlabel(title, fontsize=8.5, labelpad=6)
        style_axes(ax)
    axes[0].set_ylabel(pt("profile_ylabel"), fontsize=8.5, labelpad=6)
    keys_above(axes[0], _exec_keys(df))
    _save(fig, out_dir, f"tradeoff_profile{suffix}.png", gpu_name=gpu_name)


def generate(ctx: Context) -> None:
    """Draw the three figures, once per compile slice and on one set of axes.

    Every slice is built before any is drawn, because the axes are measured
    over all of them. Compilation is a factor of this design and not a second
    study, so the panels the document stacks as (a) and (b) have to be read
    against each other — which they cannot be when each was sized on its own
    points and the same distance means a different ratio in each.
    """
    slices = {
        compile_: build_long(ctx, compile_) for compile_ in compile_slices(ctx.groups)
    }
    drawn = [frame for frame in slices.values() if not frame.empty]
    both = pd.concat(drawn, ignore_index=True) if drawn else pd.DataFrame()

    gpu_name = extract_gpu_name(ctx.groups)
    for compile_, df in slices.items():
        label = "compile" if compile_ else "nocompile"
        out_dir = ctx.out_dir / f"tradeoffs_{label}"
        print(f"\n{'=' * 60}")
        print(f"  [tradeoffs/{label}] {len(df)} (experiment, executor) pairs")
        if df.empty:
            print("  No data — skipping.")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        # The laws are drawn once, over both slices, from the loop's last
        # pass: the factor lives inside the panel here the way it does in the
        # bar figures, so a second copy per slice would be the same figure
        # twice with half its points each.
        if compile_ == max(slices):
            # Everything below is drawn once over both slices. The document
            # takes one dimension per section and the compile factor has a
            # section of its own; a figure per configuration splits the
            # campaign in half twice and asks the reader to compare across
            # panels, which is the comparison a panel is worst at.
            plot_power_time(both, ctx.out_dir, gpu_name, scale_df=both)
            plot_profile(both, ctx.out_dir, gpu_name, scale_df=both)
            plot_vram_law(both, ctx.out_dir, gpu_name, scale_df=both)
            plot_vram_law(
                both,
                ctx.out_dir,
                gpu_name,
                scale_df=both,
                col="s_rel",
                ylabel_key="time_law_ylabel",
                fname="tradeoff_time_law.png",
                law_key="time_law",
            )
            plot_vram_law(
                both,
                ctx.out_dir,
                gpu_name,
                scale_df=both,
                col="f_rel",
                ylabel_key="energy_law_ylabel",
                fname="tradeoff_energy_law.png",
                law_key="energy_law",
            )


def rows(groups: pd.DataFrame) -> pd.Series:
    """Every row of a registered workload — these figures cover them all.

    Asked of the workload registry rather than listed: a workload somebody
    registers from a plugin is one of these figures' rows too.
    """
    return groups["mode"].isin(workload_slugs())
