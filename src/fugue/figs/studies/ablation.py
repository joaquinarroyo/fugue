"""
Unified-model ablation study: plots + LaTeX table.

Ablation rows are identified by non-empty features column (ablation runs only).
Optionally filter by GPU name (e.g. "Tesla L4") to isolate runs on a specific device.

Output (placed in out_dir passed by caller):
  ablation/
    ablation_throughput.png
    ablation_speedup.png
  table_ablation.tex   (fragment for \\input{})
  table_ablation.pdf   (standalone compiled by tectonic)

Called by ``fugue plots``; not a command of its own:
    fugue plots --comparison ablation
    fugue plots --comparison ablation --ablation-gpu "NVIDIA L4" --lang en
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.ticker import FuncFormatter, MaxNLocator

from fugue.core.executors import get_executor
from fugue.figs.gen_tables import (
    DATASET_NAMES as _BASE_DATASET_NAMES,
)
from fugue.figs.gen_tables import (
    MODEL_NAMES as _BASE_MODEL_NAMES,
)
from fugue.figs.gen_tables import (
    TYPE_NAMES,
    _make_standalone,
    emit_table,
    get_k,
    load_registry,
)
from fugue.figs.gen_tables import (
    fmt_eff as _fmt_eff,
)
from fugue.figs.gen_tables import (
    fmt_vram as _fmt_vram,
)
from fugue.figs.i18n import pt, tt
from fugue.figs.plotter import (
    FIG_WIDTH_IN,
    _save,
    compact_number,
    extract_gpu_name,
    filter_by_gpu,
    fit_bar_labels,
    fit_labels,
    style_axes,
    tick_number,
)

# ── Constants ─────────────────────────────────────────────────────────────────

# Preferred order for the six experiments this study was designed around, laid
# out as a 3×2 grid: heterogeneous arch / heterogeneous batch size / homogeneous.
# Which experiments actually get drawn comes from the data — anything else with
# ablation rows is appended, and the grid grows to fit.
ABLATION_ORDER = ["E16", "E17", "E15", "E12", "E06", "E01"]

#: Outer white left around both grids when they are saved. The tight
#: bounding box crops to the ink, which put the top row's titles and the
#: bottom row's labels flush against the edge of the file. It is the only
#: way to add that margin — a margin left inside the figure is exactly what
#: a tight box removes — and it is small because it widens the file too: a
#: file wider than the text block is one LaTeX scales down, type included.
_OUTER_PAD_IN = 0.045


def ablation_experiments(groups_df: pd.DataFrame) -> list[str]:
    """Experiments that were actually swept, preferred order first.

    The test is "has the baseline rung", not "has a ``features``
    signature": the unified model records a signature on *every* run, so that
    weaker test makes the entire campaign look like an ablation study. Nor is
    "more than one configuration" enough — a production pass run with and
    without ``--compile`` writes exactly the C+FL and D+FL signatures.

    What only a sweep produces is the paper-equivalent baseline, every
    extension off. It is also the rung the figure measures every speedup
    against, so an experiment without it has nothing to plot anyway.
    """
    needed = {"features", "compile", "exp_id"}
    if groups_df.empty or needed - set(groups_df.columns):
        return []
    compiled_baseline, baseline_features = ABLATION_CONFIGS[0]
    df = groups_df.copy()
    df["features"] = _strip_legacy_tokens(df["features"])
    swept = df[
        (df["features"] == baseline_features)
        & (df["compile"].astype(bool) == compiled_baseline)
    ]
    present = set(swept["exp_id"].dropna().unique())
    ordered = [e for e in ABLATION_ORDER if e in present]
    return ordered + sorted(present - set(ordered))


def _strip_legacy_tokens(features: pd.Series) -> pd.Series:
    """Drop the ``,br:0`` / ``,br:1`` token old rows carry (batch_rr, removed)."""
    return features.fillna("").astype(str).str.replace(r",br:[01]", "", regex=True)


# Canonical config order: (compile, features_string), asked of the
# executor that runs it rather than transcribed. These strings are what the
# CSV is filtered by, so a copy that drifts empties every figure below without
# failing anything.
# Topology:
#         A
#         │
#         B (+vmap)
#        ╱ ╲
#       C   D
#  (+streams) (+compile)
#       │       │
#      C+FL   D+FL
#      (+fl)  (+fl)
# fl (fused_loss) is the terminal step in BOTH branches.  streams and compile
# are mutually exclusive (CUDA Graph capture disables ambient streams), so
# C+FL and D+FL are independent terminals — D does NOT include the gain of C.
def _ablation_configs() -> list[tuple[bool, str]]:
    fs = get_executor("unified_model").features()
    sweep = fs.sweep("ablation") if fs is not None else None
    if fs is None or sweep is None:
        return []
    return [(r.compile, fs.signature(fs.values_for(r.enabled))) for r in sweep.rungs]


ABLATION_CONFIGS: list[tuple[bool, str]] = _ablation_configs()


def _ablation_rungs() -> list:
    """The ladder itself, from the executor that declares it."""
    fs = get_executor("unified_model").features()
    sweep = fs.sweep("ablation") if fs is not None else None
    return list(sweep.rungs) if sweep is not None else []


#: What to call each rung, asked of the executor rather than written out again.
#: These were six strings kept here, positional against the sweep: rename a rung
#: and the figures kept the old word, add one and it was drawn under its
#: predecessor's name. The rung says what it is called (``Rung.name``), the same
#: way the executor says what colour it is.
ABLATION_CONFIG_LABELS = [rung.name for rung in _ablation_rungs()]

# Semantic colours per branch, light to dark: a rung's shade follows from where
# it sits in its branch, so the terminal is the dark end of its own hue in every
# figure that draws this tree.
#
# Blue and green, and specifically the ones figure 4.1 of the thesis already
# uses for its own two-way split: ``blue!20``/``blue!55`` and
# ``green!22``/``green!50!black``. The document's TikZ figures are drawn in that
# washed blue/orange/green grammar, and a pair invented outside it reads as a
# different document. The washes are far enough from the saturated executor
# palette (``core/executors/registry.py``) that neither says "MPS" or "unified
# model" the way the old saturated green and orange did.
#
# The thesis mirrors these values in ``paper/preamble.tex`` (``\definecolor``
# ``branchstreams`` and friends) so the TikZ tree beside this figure encodes the
# same branch with the same colour. Changing one without the other is what put
# the two figures out of step in the first place.
_BRANCH_PALETTE: dict[str, tuple[str, ...]] = {
    "trunk": ("#AAAAAA", "#555555"),
    "streams": ("#7373FF", "#0000BF"),  # blue!55, blue!75!black
    "compile": ("#008000", "#004D00"),  # green!50!black, green!30!black
}

#: The trunk, and each branch's base and terminal shade, by the names the
#: line plot uses. Read off ``_BRANCH_PALETTE`` rather than repeated: the two
#: used to be separate literals and drifted -- the bar chart compiled in
#: ``#FF7F0E`` while the line plot compiled in ``#D6601D``.
_COLOR_TRUNK = _BRANCH_PALETTE["trunk"][1]
_COLOR_STREAMS, _COLOR_STREAMS_TERM = _BRANCH_PALETTE["streams"]
_COLOR_COMPILE, _COLOR_COMPILE_TERM = _BRANCH_PALETTE["compile"]

#: Distance between two branches, in bar widths. Wide enough to read as a gap.
_BRANCH_GAP = 1.1


def _branch_of(rung) -> str:
    """Which of the three branches a rung belongs to, read off the rung.

    Compiling is its own branch; among the rest, streams forks from the trunk.
    Declared knowledge — ``Rung.compile`` and ``Rung.enabled`` — rather than the
    position it happened to have in a list.
    """
    if rung.compile:
        return "compile"
    return "streams" if "streams" in rung.enabled else "trunk"


#: Distance between two bars of the same branch.
_BAR_STEP = 0.7


def _ablation_layout() -> tuple[np.ndarray, list[str], list[float]]:
    """Where each rung's bar goes, its colour, and where the branches divide.

    All three used to be written out by hand — six positions, six colours and
    two separator coordinates, all positional against the sweep. They are now
    what the ladder says: bars a step apart inside a branch, a gap between
    branches, the branch's palette darkening by step, and a separator at the
    midpoint of each gap.
    """
    rungs = _ablation_rungs()
    order: list[str] = []
    for rung in rungs:
        if _branch_of(rung) not in order:
            order.append(_branch_of(rung))
    counts = {b: sum(1 for r in rungs if _branch_of(r) == b) for b in order}

    starts: dict[str, float] = {}
    cursor = 0.0
    for branch in order:
        starts[branch] = cursor
        cursor += _BAR_STEP * counts[branch] + (_BRANCH_GAP - _BAR_STEP)

    positions: list[float] = []
    colours: list[str] = []
    seen: dict[str, int] = {}
    for rung in rungs:
        branch = _branch_of(rung)
        index = seen.get(branch, 0)
        seen[branch] = index + 1
        positions.append(starts[branch] + _BAR_STEP * index)
        shades = _BRANCH_PALETTE.get(branch, ("#7F7F7F",))
        colours.append(shades[min(index, len(shades) - 1)])

    separators = [
        (starts[later] + starts[earlier] + _BAR_STEP * (counts[earlier] - 1)) / 2
        for earlier, later in zip(order, order[1:])
    ]
    return np.array(positions), colours, separators


_BRANCH_POS, _BRANCH_COLORS, _BRANCH_SEPARATORS = _ablation_layout()

# Hand-written subtitles for the six this study was built around: they say what
# makes each interesting ("HPO bs variable"), which no field in the registry
# records. Anything else swept gets a description derived from its definition —
# indexing this dict directly meant a KeyError the moment somebody ablated an
# experiment of their own.
ABLATION_EXP_INFO: dict[str, dict[str, str]] = {
    "E16": {"desc": r"Multi-model hetero.\,(K=3)", "size": "mixed"},
    "E17": {"desc": r"NLP+CV\,(K=3)", "size": "mixed"},
    "E15": {"desc": r"HPO bs\,variable\,(K=9)", "size": "small"},
    "E12": {"desc": r"HPO bs\,variable\,(K=6)", "size": "medium"},
    "E06": {"desc": r"Ensemble\,(K=15)", "size": "small"},
    "E01": {"desc": r"Ensemble\,(K=3)", "size": "medium"},
}


def exp_description(exp_id: str, reg: dict | None = None) -> str:
    """Subtitle for one experiment: the curated one, or type and K."""
    known = ABLATION_EXP_INFO.get(exp_id)
    if known:
        return known["desc"]
    cfg = (reg if reg is not None else load_registry()).get(exp_id, {})
    kind = TYPE_NAMES.get(cfg.get("type", ""), cfg.get("type", "?"))
    return rf"{kind}\,(K={get_k(cfg)})"


# ── Data loading ──────────────────────────────────────────────────────────────


def load_ablation(
    groups_df: pd.DataFrame,
    gpu_filter: str | None = None,
    experiments: list[str] | None = None,
) -> pd.DataFrame:
    """Return the rows of the ablation: swept experiments, with a signature.

    ``experiments`` defaults to whatever the results show was actually swept
    (see :func:`ablation_experiments`) — filtering only on "has a signature"
    would pull in every production unified-model run, since those record one
    too.

    Legacy rows (pre-batch_rr removal) include a ``,br:0`` or ``,br:1`` token
    that is stripped here so the query strings in ``ABLATION_CONFIGS`` match
    both old and new rows uniformly.
    """
    has_signature = (
        groups_df["features"].notna() & (groups_df["features"].astype(str) != "")
        if "features" in groups_df.columns
        else pd.Series(False, index=groups_df.index)
    )
    if experiments is None:
        experiments = ablation_experiments(groups_df)
    mask = has_signature & groups_df["exp_id"].isin(experiments)
    df = groups_df[mask].copy()

    if "features" in df.columns:
        df["features"] = _strip_legacy_tokens(df["features"])

    df = filter_by_gpu(df, gpu_filter)

    return df.reset_index(drop=True)


# ── Lookup helpers ────────────────────────────────────────────────────────────


def _get_metric(agg: pd.DataFrame, exp_id: str, config_idx: int, col: str) -> float:
    """Return the mean of `col` for (exp_id, config_idx); NaN if not found."""
    compile_, features = ABLATION_CONFIGS[config_idx]
    r = agg[
        (agg["exp_id"] == exp_id)
        & (agg["compile"] == compile_)
        & (agg["features"] == features)
    ]
    if r.empty:
        return float("nan")
    return float(r[col].mean())


def _get_throughput(agg: pd.DataFrame, exp_id: str, config_idx: int) -> float:
    return _get_metric(agg, exp_id, config_idx, "throughput_group")


def _build_agg(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate multiple runs of the same (exp_id, compile, features)."""
    cols = ["throughput_group", "T_group", "gpu_util_mean"]
    if "vram_peak_mb" in df.columns:
        cols.append("vram_peak_mb")
    # Energy efficiency is a ratio of two aggregated columns, so both have to
    # survive the groupby. Averaging the ratio per run instead would weight a
    # short run the same as a long one within the same cell.
    cols += [c for c in ("total_samples", "energy_group") if c in df.columns]
    return df.groupby(["exp_id", "compile", "features"])[cols].mean().reset_index()


def _get_eff(agg: pd.DataFrame, exp_id: str, config_idx: int) -> float:
    """Samples per joule for one ablation cell; NaN where either term is missing."""
    if "total_samples" not in agg or "energy_group" not in agg:
        return float("nan")
    samples = _get_metric(agg, exp_id, config_idx, "total_samples")
    energy = _get_metric(agg, exp_id, config_idx, "energy_group")
    if math.isnan(samples) or math.isnan(energy) or energy <= 0:
        return float("nan")
    return samples / energy


# ── Plots ─────────────────────────────────────────────────────────────────────


def gen_ablation_plots(
    agg_df: pd.DataFrame,
    out_dir: Path,
    gpu_name: str | None = None,
    _agg: pd.DataFrame | None = None,
    experiments: list[str] | None = None,
) -> None:
    """Generate ablation_throughput.png and ablation_speedup.png into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _agg if _agg is not None else _build_agg(agg_df)
    exps = experiments or ablation_experiments(agg_df)
    if not exps:
        print("  No ablation rows — skipping plots.")
        return
    _plot_throughput(agg, out_dir, exps, gpu_name=gpu_name)
    _plot_speedup(agg, out_dir, exps, gpu_name=gpu_name)


#: Left margin the family labels are written into, as a fraction of the
#: figure. Constrained layout only reserves room for what it owns, and a
#: ``fig.text`` is not that: the labels were written at x = 0.01 over a grid
#: that had already been laid out flush to the left edge, so each family name
#: landed on top of the ``Baseline`` / ``Vmap`` tick labels of its first row.
_FAMILY_MARGIN = 0.095


def _row_centres(fig, axes_flat: list) -> tuple[float, ...]:
    """The vertical centre of each row of panels, in figure coordinates.

    Measured rather than written down: the three positions used to be a literal
    ``(0.83, 0.51, 0.18)``, which is only true of one layout — add a strip at
    the top of the figure and every label slides off the row it names.
    """
    fig.canvas.draw()  # constrained layout settles before anything is measured
    rows = [axes_flat[i] for i in range(0, len(axes_flat), 2)]
    boxes = [ax.get_position() for ax in rows]
    return tuple((box.y0 + box.y1) / 2 for box in boxes)


def _draw_family_labels(fig, y_positions: tuple[float, ...]) -> None:
    """Name the three row families down the left edge of the canonical grid."""
    keys = ("ablation_heterogeneous", "ablation_struct_homog", "ablation_pure_homog")
    # The grid is pushed right first, so the strip the labels are about to be
    # written into is empty.
    engine = fig.get_layout_engine()
    if engine is not None:
        engine.set(rect=(_FAMILY_MARGIN, 0, 1 - _FAMILY_MARGIN, 1))
    for y, key in zip(y_positions, keys):
        fig.text(
            0.008,
            y,
            pt(key),
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            rotation=90,
            color="#444444",
        )


def _ablation_grid(exps: list[str], height_per_row: float) -> tuple:
    """A 2-column grid with as many rows as the experiments need.

    Returns ``(fig, axes_flat, labelled)``. ``labelled`` says whether the three
    family labels down the left edge apply: they name the rows of the canonical
    3x2 layout (heterogeneous / structurally homogeneous / purely homogeneous),
    so on any other set of experiments they would be captions for groups that
    are not there.
    """
    rows = math.ceil(len(exps) / 2)
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(FIG_WIDTH_IN, height_per_row * rows * 0.52),
        squeeze=False,
        layout="constrained",
    )
    axes_flat = [axes[r][c] for r in range(rows) for c in range(2)]
    for spare in axes_flat[len(exps) :]:
        spare.axis("off")
    return fig, axes_flat, exps == ABLATION_ORDER


def _plot_throughput(
    agg: pd.DataFrame,
    out_dir: Path,
    exps: list[str],
    gpu_name: str | None = None,
) -> None:
    n_configs = len(ABLATION_CONFIG_LABELS)

    fig, axes_flat, labelled = _ablation_grid(exps, height_per_row=3.85)

    for ax, exp_id in zip(axes_flat, exps):
        vals = [_get_throughput(agg, exp_id, i) for i in range(n_configs)]
        drawn = [v for v in vals if not math.isnan(v) and v > 0]
        top = max(drawn) if drawn else 0.0

        for i, (val, color) in enumerate(zip(vals, _BRANCH_COLORS)):
            bar_val = val if not math.isnan(val) else 0.0
            hatch = "//" if i == n_configs - 1 else None
            ax.bar(
                _BRANCH_POS[i],
                bar_val,
                color=color,
                hatch=hatch,
                edgecolor="white" if hatch is None else "#555555",
                width=0.6,
            )

            if not math.isnan(val) and val > 0:
                # Same as every other bar chart in the package: the value,
                # abbreviated, over its own bar. Six bars in a half-width panel
                # leave room for it upright.
                ax.annotate(
                    compact_number(val),
                    (_BRANCH_POS[i], val),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#3a3a3a",
                )

        # Where one branch of the ladder ends and the next begins.
        for x in _BRANCH_SEPARATORS:
            ax.axvline(x=x, color="#cccccc", linestyle="--", linewidth=0.8)

        # The rung's name under its own bar. Standing bars put the category on
        # the horizontal axis, which is where every other bar chart in the
        # package has it; the value is read off the vertical axis, and the
        # digits live in the ablation table.
        ax.set_xticks(_BRANCH_POS)
        # Tilted: "Baseline" and "Vmap" are wider than the 0.7 units between
        # their bars, and upright they printed as one word.
        ax.set_xticklabels(
            ABLATION_CONFIG_LABELS, fontsize=6.5, rotation=30, ha="right"
        )
        ax.set_xlim(_BRANCH_POS[0] - 0.55, _BRANCH_POS[-1] + 0.55)
        if top > 0:
            # Room for the label over the tallest bar.
            ax.set_ylim(0, top * 1.18)
        # Thousands on the ticks: spelled out they are six digits each, which
        # matplotlib answers past a million by moving the magnitude into a
        # loose `1e6` printed beside the panel.
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: tick_number(v)))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
        ax.tick_params(labelsize=7)
        desc = exp_description(exp_id).replace(r"\,", " ")
        ax.set_title(f"{exp_id}: {desc}", fontsize=8)
        style_axes(ax, grid="y")

    # The same measurement as every other bar chart: the numbers are set as
    # large as they fit, and at one size across the six panels.
    sizes = [fit_bar_labels(ax) for ax in axes_flat[: len(exps)]]
    if all(sizes):
        for ax in axes_flat[: len(exps)]:
            for text in ax.texts:
                text.set_fontsize(min(sizes))

    if labelled:
        _draw_family_labels(fig, _row_centres(fig, axes_flat))
    # Placed by hand between the family names and the panels: left to itself it
    # lands on the far edge, on top of the family label of the middle row.
    fig.supylabel(
        pt("ablation_throughput_ylabel"),
        x=0.055 if labelled else 0.01,
        fontsize=8.5,
    )

    _save(
        fig,
        out_dir,
        "ablation_throughput.png",
        gpu_name=gpu_name,
        pad_inches=_OUTER_PAD_IN,
    )


#: A value printed beside its marker lands on the ladder it annotates --
#: the two branches run within a few percent of each other on most
#: experiments, so there is no offset that clears both lines. A white halo
#: lets the number cross one and stay legible.
_LABEL_HALO = [patheffects.withStroke(linewidth=2.6, foreground="white")]

#: The two rows the fork's labels sit on, and where a lone trunk label goes:
#: between them, so no row reads as more important than the other.
_ROW_UPPER = -6
_ROW_LOWER = -16
_ROW_SINGLE = -11


def _plot_speedup(
    agg: pd.DataFrame,
    out_dir: Path,
    exps: list[str],
    gpu_name: str | None = None,
) -> None:
    """One subplot per experiment showing the bifurcated speedup ladder.

    Topology per subplot:
        Baseline ─ Vmap ─┬─ Streams ─ C+FL     (streams branch, blue)
                         └─ Compile ─ D+FL       (compile branch, green)

    A terminal keeps its branch's hue and takes its dark shade, which is how the
    TikZ tree facing this figure in the thesis marks the same node. The two used
    to disagree: there the terminal kept the branch colour and thickened its
    border, here it changed colour outright.

    X positions: 0=Baseline, 1=Vmap, 2=step (C and D), 3=terminal (C+FL and D+FL).
    """
    fig, axes_flat, _ = _ablation_grid(exps, height_per_row=13 / 3)

    x_baseline, x_vmap, x_step, x_terminal = 0, 1, 2, 3
    _COLOR_CFL = _COLOR_STREAMS_TERM
    _COLOR_DFL = _COLOR_COMPILE_TERM

    for ax, exp_id in zip(axes_flat, exps):
        vals = [_get_throughput(agg, exp_id, i) for i in range(len(ABLATION_CONFIGS))]
        baseline_v = vals[0]

        def _spd(v: float, base: float = baseline_v) -> float:
            if math.isnan(v) or math.isnan(base) or base <= 0:
                return float("nan")
            return v / base

        spd_baseline = _spd(vals[0])
        spd_vmap = _spd(vals[1])
        spd_streams = _spd(vals[2])
        spd_cfl = _spd(vals[3])
        spd_compile = _spd(vals[4])
        spd_fl = _spd(vals[5])

        ax.axhline(y=1.0, color="#dcdcdc", linestyle="--", linewidth=0.9)

        # Trunk: Baseline → Vmap
        ax.plot(
            [x_baseline, x_vmap],
            [spd_baseline, spd_vmap],
            color=_COLOR_TRUNK,
            marker="o",
            markersize=4.5,
            linewidth=1.4,
        )
        # Streams branch: Vmap → Streams → C+FL
        ax.plot(
            [x_vmap, x_step, x_terminal],
            [spd_vmap, spd_streams, spd_cfl],
            color=_COLOR_STREAMS,
            marker="o",
            markersize=4.5,
            linewidth=1.4,
        )
        # Compile branch: Vmap → Compile → D+FL
        ax.plot(
            [x_vmap, x_step, x_terminal],
            [spd_vmap, spd_compile, spd_fl],
            color=_COLOR_COMPILE,
            marker="o",
            markersize=4.5,
            linewidth=1.4,
        )

        # Where a value sits relative to its own line. Beside it — which is
        # what a horizontal offset gives — is on top of it, and the two
        # branches run within a few percent of each other on most experiments,
        # so there is no horizontal offset that clears both. Off the line
        # instead: the streams branch writes above, the compile branch below,
        # and the halo carries whichever still has to cross something.
        # Annotations for trunk
        for xv, yv in ((x_baseline, spd_baseline), (x_vmap, spd_vmap)):
            if not math.isnan(yv):
                ax.annotate(
                    f"{yv:.2f}×",
                    (xv, yv),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.5,
                    color=_COLOR_TRUNK,
                    path_effects=_LABEL_HALO,
                )
        # Annotations at x_step (C and D)
        if not math.isnan(spd_streams):
            ax.annotate(
                f"{spd_streams:.2f}×",
                (x_step, spd_streams),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=6.5,
                color=_COLOR_STREAMS,
                path_effects=_LABEL_HALO,
            )
        if not math.isnan(spd_compile):
            ax.annotate(
                f"{spd_compile:.2f}×",
                (x_step, spd_compile),
                xytext=(0, -8),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.5,
                color=_COLOR_COMPILE,
                path_effects=_LABEL_HALO,
            )
        # Annotations at x_terminal (C+FL and D+FL)
        if not math.isnan(spd_cfl):
            ax.annotate(
                f"{spd_cfl:.2f}×",
                (x_terminal, spd_cfl),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=6.5,
                color=_COLOR_CFL,
                path_effects=_LABEL_HALO,
            )
        if not math.isnan(spd_fl):
            ax.annotate(
                f"{spd_fl:.2f}×",
                (x_terminal, spd_fl),
                xytext=(0, -8),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.5,
                color=_COLOR_DFL,
                path_effects=_LABEL_HALO,
            )

        # Every tick label out of the same mechanism, at the same size, on
        # the same two rows. Two of them used to be real xticklabels and the
        # other four hand-placed annotations, which is why the trunk read
        # smaller and sat higher than the branches: nothing was choosing that,
        # matplotlib was.
        #
        # Two rows is the shape of the thing being labelled, not decoration.
        # Past the trunk the ladder forks, so one x position carries two
        # configurations — streams above, compile below — and the colour says
        # which. The trunk labels sit between the rows, on the axis they
        # belong to, because there is only one of them.
        ax.set_xticks([x_baseline, x_vmap, x_step, x_terminal])
        ax.set_xticklabels([])
        for position, upper, lower, colours in (
            (x_baseline, ABLATION_CONFIG_LABELS[0], None, (_COLOR_TRUNK, None)),
            (x_vmap, ABLATION_CONFIG_LABELS[1], None, (_COLOR_TRUNK, None)),
            (
                x_step,
                ABLATION_CONFIG_LABELS[2],
                ABLATION_CONFIG_LABELS[4],
                (_COLOR_STREAMS, _COLOR_COMPILE),
            ),
            (
                x_terminal,
                ABLATION_CONFIG_LABELS[3],
                ABLATION_CONFIG_LABELS[5],
                (_COLOR_CFL, _COLOR_DFL),
            ),
        ):
            rows = (
                ((upper, colours[0], _ROW_UPPER), (lower, colours[1], _ROW_LOWER))
                if lower is not None
                else ((upper, colours[0], _ROW_SINGLE),)
            )
            for text, colour, offset in rows:
                ax.annotate(
                    text,
                    xy=(position, 0),
                    xycoords=("data", "axes fraction"),
                    xytext=(0, offset),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7,
                    color=colour,
                )

        ax.set_xlim(-0.3, 3.3)
        y_vals = [
            v
            for v in [spd_baseline, spd_vmap, spd_streams, spd_cfl, spd_compile, spd_fl]
            if not math.isnan(v)
        ]
        if y_vals:
            y_min, y_max = min(y_vals), max(y_vals)
            # Room for the numbers, above and below. Every point on this
            # figure carries its value, printed above it on the trunk and
            # beside it on the branches, and the old margins were sized for
            # the markers alone: the topmost label ran into the panel title
            # and the bottom one sat on the axis. A ladder whose two ends are
            # equal — every rung within noise of the baseline — still gets the
            # constant term, or the margin collapses with the range.
            margin = (y_max - y_min) * 0.34 + 0.045
            ax.set_ylim(y_min - margin, y_max + margin)

        # The terminal rung's value is written 8 pt to the right of a marker
        # sitting on the last tick, so it lands outside a frame that stops
        # there — 13.6 pt outside, on every panel, hanging in the gutter
        # between the columns. Widening x for the numbers is the same fix the
        # power plane got, and only x: the y margins above were sized on
        # purpose and a label hanging off an end must not stretch them.
        fit_labels(ax, [t for t in ax.texts if "×" in t.get_text()], axis="x")

        desc = exp_description(exp_id).replace(r"\,", " ")
        ax.set_title(f"{exp_id}: {desc}", fontsize=8)
        style_axes(ax, grid="y")

    # One label for the whole grid: repeated per panel, at page width each
    # copy runs into the neighbouring column, and they all say the same.
    fig.supylabel(pt("ablation_speedup_ylabel"), fontsize=8.5)

    _save(
        fig,
        out_dir,
        "ablation_speedup.png",
        gpu_name=gpu_name,
        pad_inches=_OUTER_PAD_IN,
    )


# ── Table ─────────────────────────────────────────────────────────────────────


def _fmt_spd(val: float) -> str:
    if math.isnan(val):
        return "---"
    return f"{val:.2f}$\\times$"


def _fmt_t(val: float) -> str:
    if math.isnan(val):
        return "---"
    return f"{val:.0f}" if val >= 100 else f"{val:.1f}"


def _fmt_u(val: float) -> str:
    if math.isnan(val):
        return "---"
    return f"{val:.1f}"


# The families the canonical six fall into, used as table sub-headings. An
# experiment nobody classified is not left out of the table: it lands in the
# "other" group below.
_ABLATION_GROUPS: list[tuple[str, list[str]]] = [
    ("ablation_heterogeneous", ["E16", "E17"]),
    ("ablation_struct_homog", ["E15", "E12"]),
    ("ablation_pure_homog", ["E06", "E01"]),
]


def _table_groups(exps: list[str]) -> list[tuple[str, list[str]]]:
    """Group the experiments to be drawn, keeping the known families first."""
    grouped: list[tuple[str, list[str]]] = []
    classified: set[str] = set()
    for key, members in _ABLATION_GROUPS:
        rows = [e for e in exps if e in members]
        classified.update(rows)
        if rows:
            grouped.append((key, rows))
    rest = [e for e in exps if e not in classified]
    if rest:
        grouped.append(("ablation_other", rest))
    return grouped


# The display names live in gen_tables, once: this module used to extend them
# with four models and four datasets of its own, so the same experiment could
# be "MNIST" in the ablation table and a raw "mnist" in the base one.
_MODEL_NAMES = _BASE_MODEL_NAMES
_DATASET_NAMES = _BASE_DATASET_NAMES


class _Footnote(NamedTuple):
    marker: str
    detail: str


_MULTI_MODEL_FOOTNOTES: dict[str, _Footnote] = {
    "E16": _Footnote(
        marker=r"$^\dag$",
        detail=r"$^\dag$ LeNet/MNIST $+$ ResNet-18/CIFAR-10 $+$ ResNet-50/CIFAR-100.",
    ),
    "E17": _Footnote(
        marker=r"$^\ddag$",
        detail=r"$^\ddag$ Transformer/WikiText $+$ XLM-R/SST-2 $+$ VGG16-CBAM/Imagenette.",
    ),
}


def _exp_cells(reg: dict, exp_id: str) -> tuple[str, str, str, str]:
    """Return (modelo_cell, dataset_cell, n_str, tipo_cell) for the LaTeX table."""
    cfg = reg.get(exp_id, {})
    if cfg.get("type") == "multi_model":
        models = cfg.get("models", [])
        marker = (
            _MULTI_MODEL_FOOTNOTES[exp_id].marker
            if exp_id in _MULTI_MODEL_FOOTNOTES
            else ""
        )
        return f"Multi-modelo{marker}", "Multi", str(len(models)), "---"
    model = _MODEL_NAMES.get(cfg.get("model", ""), cfg.get("model", "---"))
    dataset = _DATASET_NAMES.get(cfg.get("dataset", ""), cfg.get("dataset", "---"))
    k: int | str = get_k(cfg) or "---"
    tipo = TYPE_NAMES.get(cfg.get("type", ""), "---")
    return model, dataset, str(k), tipo


def gen_ablation_table(
    agg_df: pd.DataFrame,
    out_format: str = "tex",
    _agg: pd.DataFrame | None = None,
    experiments: list[str] | None = None,
) -> str:
    """Generate LaTeX ablation table (rows = experiments + config sub-rows).

    Columns: Exp. | Model | Dataset | N | Type | Configuration | T(s) | U(%) |
    Eff.(samples/J) | VRAM | Spd.

    The shading marks the row that won on speedup, and it covers the whole
    line: the other columns are that row's, not separate winners. It is the
    rule the base and HPO tables already follow, where the fastest executor's
    time, utilization, efficiency and speedup are shaded together.
    Multi-model experiments (E16/E17) use \\makecell to list all models/datasets.
    Best per experiment = config with lowest T_group.
    """
    agg = _agg if _agg is not None else _build_agg(agg_df)
    reg = load_registry()
    exps = experiments or ablation_experiments(agg_df)

    def get_t(exp: str, cfg: int) -> float:
        return _get_metric(agg, exp, cfg, "T_group")

    def get_u(exp: str, cfg: int) -> float:
        return _get_metric(agg, exp, cfg, "gpu_util_mean")

    best_cfg: dict[str, int] = {}
    for exp in exps:
        vals = {i: get_t(exp, i) for i in range(len(ABLATION_CONFIGS))}
        valid = {i: v for i, v in vals.items() if not math.isnan(v)}
        if valid:
            best_cfg[exp] = min(valid, key=lambda i: valid[i])

    # Tree drawing via per-row TikZ snippets (\tcorner / \ttee / \tvbar defined
    # in the preamble). Each snippet draws the connector for its row and the
    # right label sits on the same text baseline. Indentation via \hspace.
    #   Baseline
    #   └─ Vmap
    #      ├─ Streams
    #      │  └─ fl
    #      └─ Compile
    #         └─ fl
    # The \tvbar in row index 3 (C+FL) extends Vmap's vertical line down past
    # Streams so the tree visually connects to Compile.
    tree_prefix = [
        "",
        r"\tcorner ",
        r"\hspace{1.0em}\ttee ",
        r"\hspace{1.0em}\tvbar\hspace{1.0em}\tcorner ",
        r"\hspace{1.0em}\tcorner ",
        r"\hspace{2.0em}\tcorner ",
    ]

    # Exp + Modelo + Dataset + N + Tipo + Config + T + U + Ef + VRAM + Spd.
    # Ef. sits beside the time it is traded against: this is the only table in
    # the document where the energy cost of each extension can be read off.
    ncols = 11
    body: list[str] = [
        r"\begingroup",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{3pt}",
        # Centred like every other generated table: a fragment that centres
        # itself lands the same way wherever it is input.
        r"\begin{adjustbox}{center}",
        r"\begin{tabular}{@{} l l l c l l r r r c r @{}}",
        r"\toprule",
        (
            f"\\textbf{{{tt('col_exp')}}} & \\textbf{{{tt('col_model')}}} &"
            f" \\textbf{{{tt('col_dataset')}}} & \\textbf{{{tt('col_n')}}} &"
            f" \\textbf{{{tt('col_type')}}} & \\textbf{{{tt('col_config')}}} &"
            f" \\textbf{{{tt('col_time')}}}\\,(s) & \\textbf{{$U$\\,(\\%)}}"
            f" & \\textbf{{{tt('col_eff')}}}\\,{tt('unit_eff')}"
            f" & \\textbf{{VRAM}} & \\textbf{{Spd}} \\\\"
        ),
        r"\midrule",
    ]

    groups = _table_groups(exps)
    for g_idx, (group_key, group_exps) in enumerate(groups):
        body.append(
            f"\\multicolumn{{{ncols}}}{{@{{}}l}}"
            r"{\textit{\small " + tt(group_key) + r"}} \\"
        )
        body.append(r"\addlinespace[2pt]")

        for e_idx, exp in enumerate(group_exps):
            modelo_cell, dataset_cell, n_str, tipo_cell = _exp_cells(reg, exp)
            t_base = get_t(exp, 0)
            for cfg_idx, cfg_label in enumerate(ABLATION_CONFIG_LABELS):
                t_val = get_t(exp, cfg_idx)
                u_val = get_u(exp, cfg_idx)
                spd = (
                    t_base / t_val
                    if not math.isnan(t_val) and not math.isnan(t_base) and t_val > 0
                    else float("nan")
                )
                is_best = best_cfg.get(exp) == cfg_idx
                t_str = _fmt_t(t_val)
                u_str = _fmt_u(u_val)
                vram_val = _get_metric(agg, exp, cfg_idx, "vram_peak_mb")
                vram_str = _fmt_vram(vram_val)
                eff_str = _fmt_eff(_get_eff(agg, exp, cfg_idx))
                spd_str = _fmt_spd(spd)
                if is_best:
                    t_str, u_str, eff_str, vram_str, spd_str = (
                        r"\cellcolor{best}\textbf{" + c + "}"
                        for c in (t_str, u_str, eff_str, vram_str, spd_str)
                    )
                cfg_cell = tree_prefix[cfg_idx] + cfg_label.replace("_", r"\_")
                # Exp/Modelo/Dataset/N/Tipo only on first sub-row (Baseline)
                if cfg_idx == 0:
                    row = (
                        f"{exp} & {modelo_cell} & {dataset_cell} & {n_str} & {tipo_cell}"
                        f" & {cfg_cell} & {t_str} & {u_str} & {eff_str}"
                        f" & {vram_str} & {spd_str} \\\\"
                    )
                else:
                    row = (
                        f" & & & & & {cfg_cell}"
                        f" & {t_str} & {u_str} & {eff_str}"
                        f" & {vram_str} & {spd_str} \\\\"
                    )
                body.append(row)

            if e_idx < len(group_exps) - 1:
                body.append(r"\addlinespace[2pt]")

        if g_idx < len(groups) - 1:
            body.append(r"\midrule")

    footnote_lines = "\n".join(f.detail for f in _MULTI_MODEL_FOOTNOTES.values())
    body += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"",
        r"\vspace{6pt}",
        r"\noindent{\scriptsize"
        + "\n"
        + tt("legend_t")
        + "\n"
        + tt("legend_u")
        + "\n"
        + tt("legend_eff")
        + "\n"
        + tt("legend_vram")
        + "\n"
        + tt("legend_spd_base")
        + "\n"
        + footnote_lines
        + "\n"
        + r"}",
        r"\endgroup",
    ]
    fragment = "\n".join(body)

    if out_format == "tex":
        return fragment

    caption = tt("caption_ablation")
    return _make_standalone(fragment, caption, "tab:ablation", "250mm", "160mm")


# ── Public API ────────────────────────────────────────────────────────────────


def generate(
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    out_dir: Path,
    *,
    gpu_filter: str | None = None,
    experiments: list[str] | None = None,
) -> None:
    """Generate ablation plots and table.

    Parameters
    ----------
    groups_raw:
        Full master_groups DataFrame (unfiltered).
    individual_raw:
        Full master_individual DataFrame (unfiltered, unused but kept for
        signature uniformity with the other generators).
    out_dir:
        Root output directory. Plots go into out_dir/ablation/; table files
        go directly into out_dir/.
    gpu_filter:
        If given, filter ablation rows to gpu_name == gpu_filter.
    """
    abl_df = load_ablation(groups_raw, gpu_filter=gpu_filter, experiments=experiments)
    if abl_df.empty:
        gpu_info = f" for {gpu_filter}" if gpu_filter else ""
        print(f"  [ablation] No ablation data found{gpu_info} — skipping.")
        return

    exps = ablation_experiments(abl_df)
    gpu_label = extract_gpu_name(abl_df)
    plot_dir = out_dir / "ablation"
    gpu_info = f" ({gpu_label})" if gpu_label else ""
    print(f"{'=' * 60}")
    print(f"  [ablation] plots + table_ablation{gpu_info}")
    print(f"  Experiments : {exps}")
    agg = _build_agg(abl_df)
    gen_ablation_plots(abl_df, plot_dir, gpu_name=gpu_label, _agg=agg, experiments=exps)
    emit_table(
        out_dir,
        "table_ablation",
        gen_ablation_table(abl_df, out_format="tex", _agg=agg, experiments=exps),
        gen_ablation_table(abl_df, out_format="pdf", _agg=agg, experiments=exps),
    )
    print()


# ── This study's place in `fugue plots` ──────────────────────────────────────


def rows(groups_raw: pd.DataFrame) -> pd.Series:
    """The rows this study draws from, for resolving ``--ablation-gpu auto``.

    The ablation *rows*, not every row of those experiments: the same
    experiments also ran under seq/mp/ray, often on another card, and counting
    those picks the wrong GPU and then filters the whole study away.
    """
    if "features" not in groups_raw.columns:
        return pd.Series(False, index=groups_raw.index)
    has_signature = groups_raw["features"].notna() & (
        groups_raw["features"].astype(str).str.strip() != ""
    )
    return groups_raw["exp_id"].isin(ablation_experiments(groups_raw)) & has_signature


def generate_comparison(ctx) -> None:
    """Entry point for the comparison registry."""
    generate(
        ctx.groups,
        ctx.individual,
        ctx.out_dir,
        gpu_filter=ctx.gpu_filter,
        experiments=ctx.experiments or None,
    )
