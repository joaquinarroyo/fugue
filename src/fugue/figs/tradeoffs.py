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
    return df[df["executor"] != baseline].dropna(subset=["t_rel"])


def _exec_keys(df: pd.DataFrame) -> list:
    plt = _plt()
    return [
        plt.Line2D(
            [0],
            [0],
            marker="o",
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
) -> None:
    """What each strategy pays in memory as the number of jobs grows.

    The two reference lines are the ends of the range a strategy can land in:
    ``y = K`` is every job paying for its own copy, ``y = 1`` is a group that
    costs what one job costs. The fitted exponent says where between them each
    strategy sits, which is a number the scatter of the same data could not
    produce.
    """
    plt = _plt()
    sub = df[(df["k"] > 0) & df["v_rel"].notna()]
    if sub.empty:
        print("  Skipping VRAM law: no job counts in the registry")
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
        order = column.sort_values("v_rel").index
        stacked, previous = [], None
        for i in order:
            here = np.log(sub.loc[i, "v_rel"])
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
            column.loc[sorted({column["v_rel"].idxmin(), column["v_rel"].idxmax()})]
            for _k, column in sub.groupby("k")
            if len(column) > 1
        ]
    )

    keys = []
    for exc, grp in sub.groupby("executor"):
        colour = EXECUTOR_COLORS.get(exc, "#999999")
        ax.scatter(
            grp["k_drawn"],
            grp["v_rel"],
            color=colour,
            s=SUMMARY_SIZE,
            edgecolors="white",
            linewidths=0.9,
            zorder=3,
        )
        label = EXECUTOR_LABELS.get(exc, exc)
        # Two distinct job counts at least: with one, the log-x values are
        # identical, the fit is rank-deficient and numpy still returns a
        # finite slope — which would go into the key as a measured exponent.
        if len(grp) >= 3 and grp["k"].nunique() >= 2:
            slope, intercept = np.polyfit(np.log(grp["k"]), np.log(grp["v_rel"]), 1)
            fitted = np.exp(intercept) * ks**slope
            ax.plot(ks, fitted, color=colour, lw=1.4, alpha=0.75, zorder=2)
            label = f"{label}  ($K^{{{slope:.2f}}}$)"
        keys.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=colour,
                markeredgecolor="white",
                markersize=6,
                label=label,
            )
        )

    ax.scatter(
        named["k_drawn"],
        named["v_rel"],
        c=[EXECUTOR_COLORS.get(e, "#999999") for e in named["executor"]],
        edgecolors="#2b2b2b",
        s=SUMMARY_SIZE,
        linewidths=0.6,
        zorder=4,
    )
    labels = [
        point_label(ax, r.k_drawn, r.v_rel, r.exp_id, muted=False)
        for r in named.itertuples()
    ]

    # The y = K reference runs far above the data, and letting it drive the
    # autoscale left the top third of the panel empty with the fitted curves
    # squashed below. The axis belongs to the measurements — to every compile
    # slice's, when the caller has them, because the document stacks the two.
    extent = (
        sub
        if scale_df is None
        else scale_df[(scale_df["k"] > 0) & scale_df["v_rel"].notna()]
    )
    if extent.empty:
        extent = sub
    ax.set_ylim(float(extent["v_rel"].min()) * 0.85, float(extent["v_rel"].max()) * 1.2)
    ax.set_xscale("log")
    # White at the right edge. Without it the last column's name runs into the
    # frame, and a figure that ends flush against its own border reads as
    # cropped.
    ax.set_xlim(float(extent["k"].min()) * 0.80, float(extent["k"].max()) * 1.45)
    ax.set_xticks(sorted(extent["k"].unique()))
    ax.set_xticklabels([f"{int(k)}" for k in sorted(extent["k"].unique())])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    log_ratio_axis(ax, "y", extent["v_rel"])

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
            ("vram_law_upper", (0, (5, 3)), 1),
            ("vram_law_lower", "-", 0),
        )
    ]

    if labels:
        place_labels(
            ax,
            labels,
            named["k_drawn"].values,
            named["v_rel"].values,
            max_move=3,
            leader=False,
        )
        fit_labels(ax, labels)

    ax.set_xlabel(pt("vram_law_xlabel"), fontsize=8.5, labelpad=6)
    ax.set_ylabel(pt("vram_law_ylabel"), fontsize=8.5, labelpad=6)
    style_axes(ax)
    keys_above(ax, keys)
    _save(fig, out_dir, "tradeoff_vram_law.png", gpu_name=gpu_name)


# ── 3. On how many workloads, not by how much on average ─────────────────────


#: How the two compile configurations are told apart on the profile: solid is
#: the run that did not compile, dashed the one that did. A curve is a line, so
#: the factor goes into the one channel a line has left — which is what HFTA
#: does with precision in its Fig. 4, and what the bar figures do with shade.
PROFILE_STYLES = {False: "solid", True: (0, (4, 2.2))}


def plot_profile(
    slices: dict[bool, pd.DataFrame], out_dir: Path, gpu_name: str | None
) -> None:
    """For each factor, on what fraction of the workloads a strategy reaches it.

    A geometric mean says how much a strategy wins by and hides where it does
    not win at all. This reads the other way: at 0.5 on the horizontal axis,
    each curve says on what share of the campaign that strategy at least
    halved the metric. Ratios are taken against the fixed sequential baseline
    rather than against the best strategy, so a curve does not move when
    another strategy is added or removed.

    Both compile configurations are drawn here, in one panel each, because a
    curve has a style to spare and the alternative is the pair this package no
    longer makes: two panels the reader compares by memory. Its siblings keep
    the pair — they are clouds of points, and a second cloud over the first is
    not a comparison.
    """
    plt = _plt()
    panels = (("t_rel", pt("profile_time")), ("v_rel", pt("profile_vram")))
    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), layout="constrained"
    )
    both = pd.concat(slices.values(), ignore_index=True)

    for ax, (col, title) in zip(axes, panels):
        extent = both.dropna(subset=[col])
        for compiled, df in slices.items():
            sub = df.dropna(subset=[col])
            if sub.empty:
                continue
            # One denominator for every curve: the experiments the slice
            # covers. A curve normalised by its own count would read as "share
            # of the campaign" while measuring a share of whatever that
            # executor happened to record, and the curves are compared against
            # each other.
            total = df["exp_id"].nunique()
            for exc, grp in sub.groupby("executor"):
                ratios = np.sort(grp[col].to_numpy())
                share = np.arange(1, len(ratios) + 1) / total
                # Out to the right edge: once a strategy reaches 100 % it stays
                # there, and stopping at its last point made the curves look
                # like they had different supports.
                edge = float(extent[col].max()) * 1.15
                ax.step(
                    np.concatenate([ratios, [edge]]),
                    np.concatenate([share, share[-1:]]),
                    where="post",
                    color=EXECUTOR_COLORS.get(exc, "#999999"),
                    lw=1.8,
                    ls=PROFILE_STYLES[compiled],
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
    keys_above(axes[0], _exec_keys(both) + _style_keys(slices))
    _save(fig, out_dir, "tradeoff_profile.png", gpu_name=gpu_name)


def _style_keys(slices: dict[bool, pd.DataFrame]) -> list:
    """The two configurations, named once for every curve that uses them.

    Grey on purpose: what the entry stands for is the dash, and drawn in one
    strategy's colour it would read as that strategy.
    """
    plt = _plt()
    return [
        plt.Line2D(
            [0],
            [0],
            color="#a0a0a0",
            lw=1.8,
            ls=PROFILE_STYLES[compiled],
            label=pt("compile_on" if compiled else "compile_off"),
        )
        for compiled in slices
    ]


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
        plot_power_time(df, out_dir, gpu_name, scale_df=both)
        plot_vram_law(df, out_dir, gpu_name, scale_df=both)

    # The profile takes the factor into its line style, so it is drawn once
    # from every slice and lands beside them rather than inside either.
    drawn_slices = {c: d for c, d in slices.items() if not d.empty}
    if drawn_slices:
        out_dir = ctx.out_dir / "tradeoffs"
        print(f"\n{'=' * 60}")
        print(f"  [tradeoffs/profile] {len(drawn_slices)} configurations in one panel")
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_profile(drawn_slices, out_dir, gpu_name)


def rows(groups: pd.DataFrame) -> pd.Series:
    """Every row of a registered workload — these figures cover them all.

    Asked of the workload registry rather than listed: a workload somebody
    registers from a plugin is one of these figures' rows too.
    """
    return groups["mode"].isin(workload_slugs())
