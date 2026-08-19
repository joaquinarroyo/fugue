"""
Unified-model ablation study: plots + LaTeX table.

Ablation rows are identified by non-empty unn_features column (ablation runs only).
Optionally filter by GPU name (e.g. "Tesla L4") to isolate runs on a specific device.

Output (placed in out_dir passed by caller):
  ablation/
    ablation_throughput.png
    ablation_speedup.png
  table_ablation.tex   (fragment for \\input{})
  table_ablation.pdf   (standalone compiled by tectonic)

Standalone usage:
    python -m figs.gen_ablation
    python -m figs.gen_ablation --gpu "Tesla L4"
    python -m figs.gen_ablation --lang en
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figs.gen_tables import (
    DATASET_NAMES as _BASE_DATASET_NAMES,
)
from figs.gen_tables import (
    MODEL_NAMES as _BASE_MODEL_NAMES,
)
from figs.gen_tables import (
    TYPE_NAMES,
    _make_standalone,
    emit_table,
    load_registry,
)
from figs.gen_tables import (
    fmt_vram as _fmt_vram,
)
from figs.i18n import pt, set_lang, tt
from figs.plotter import _save, extract_gpu_name, filter_by_gpu, load_data
from helpers import paths

# ── Constants ─────────────────────────────────────────────────────────────────

# Ordered for the 3×2 plot grid: heterogeneous arch / heterogeneous bs / homogeneous.
ABLATION_EXPS = ["E16", "E17", "E15", "E12", "E06", "E01"]

# Canonical config order: (compile, unn_features_string).
# Must match the exact string produced by UnifiedModelFeatures.to_csv_str().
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
ABLATION_CONFIGS: list[tuple[bool, str]] = [
    (False, "vf:0,s:0,fl:0"),  # A    — baseline (paper-equivalent)
    (False, "vf:1,s:0,fl:0"),  # B    — +vmap
    (False, "vf:1,s:1,fl:0"),  # C    — +streams
    (False, "vf:1,s:1,fl:1"),  # C+FL — +streams +fl
    (True, "vf:1,s:0,fl:0"),  # D    — +compile
    (True, "vf:1,s:0,fl:1"),  # D+FL — +compile +fl
]

ABLATION_CONFIG_LABELS = ["Baseline", "Vmap", "Streams", "fl", "Compile", "fl"]

# Semantic colors per config: trunk=grays, streams=green, compile=oranges
_BRANCH_COLORS = [
    "#AAAAAA",  # A — Baseline (light gray)
    "#555555",  # B — +Vmap   (medium gray)
    "#2CA02C",  # C — +Streams (green)
    "#1A7A1A",  # C+FL — +Streams+fl (darker green)
    "#FF7F0E",  # D — +Compile (orange)
    "#D62728",  # D+FL — +Compile+fl (red-orange)
]

# Non-uniform bar positions: visible gap between trunk/streams/compile groups
_BRANCH_Y_POS = np.array([0.0, 0.7, 1.8, 2.5, 3.6, 4.3])

# Experiment display info for table headers
ABLATION_EXP_INFO: dict[str, dict[str, str]] = {
    "E16": {"desc": r"Multi-model hetero.\,(K=3)", "size": "mixed"},
    "E17": {"desc": r"NLP+CV\,(K=3)", "size": "mixed"},
    "E15": {"desc": r"HPO bs\,variable\,(K=9)", "size": "small"},
    "E12": {"desc": r"HPO bs\,variable\,(K=6)", "size": "medium"},
    "E06": {"desc": r"Ensemble\,(K=15)", "size": "small"},
    "E01": {"desc": r"Ensemble\,(K=3)", "size": "medium"},
}

# Line colors for speedup plot (one per experiment)
_EXP_COLORS: dict[str, str] = {
    "E16": "#4C72B0",
    "E17": "#C44E52",
    "E15": "#8172B2",
    "E12": "#937860",
    "E06": "#55A868",
    "E01": "#DD8452",
}


# ── Data loading ──────────────────────────────────────────────────────────────


def load_ablation(
    groups_df: pd.DataFrame,
    gpu_filter: str | None = None,
) -> pd.DataFrame:
    """Return ablation rows: non-empty unn_features and exp_id in ABLATION_EXPS.

    Legacy rows (pre-batch_rr removal) include a ``,br:0`` or ``,br:1`` token
    that is stripped here so the query strings in ``ABLATION_CONFIGS`` match
    both old and new rows uniformly.
    """
    has_unn = (
        groups_df["unn_features"].notna()
        & (groups_df["unn_features"].astype(str) != "")
        if "unn_features" in groups_df.columns
        else pd.Series(False, index=groups_df.index)
    )
    mask = has_unn & groups_df["exp_id"].isin(ABLATION_EXPS)
    df = groups_df[mask].copy()

    if "unn_features" in df.columns:
        df["unn_features"] = (
            df["unn_features"].astype(str).str.replace(r",br:[01]", "", regex=True)
        )

    df = filter_by_gpu(df, gpu_filter)

    return df.reset_index(drop=True)


# ── Lookup helpers ────────────────────────────────────────────────────────────


def _get_metric(agg: pd.DataFrame, exp_id: str, config_idx: int, col: str) -> float:
    """Return the mean of `col` for (exp_id, config_idx); NaN if not found."""
    compile_, features = ABLATION_CONFIGS[config_idx]
    r = agg[
        (agg["exp_id"] == exp_id)
        & (agg["compile"] == compile_)
        & (agg["unn_features"] == features)
    ]
    if r.empty:
        return float("nan")
    return float(r[col].mean())


def _get_throughput(agg: pd.DataFrame, exp_id: str, config_idx: int) -> float:
    return _get_metric(agg, exp_id, config_idx, "throughput_group")


def _build_agg(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate multiple runs of the same (exp_id, compile, unn_features)."""
    cols = ["throughput_group", "T_group", "gpu_util_mean"]
    if "vram_peak_mb" in df.columns:
        cols.append("vram_peak_mb")
    return df.groupby(["exp_id", "compile", "unn_features"])[cols].mean().reset_index()


# ── Plots ─────────────────────────────────────────────────────────────────────


def gen_ablation_plots(
    agg_df: pd.DataFrame,
    out_dir: Path,
    gpu_name: str | None = None,
    _agg: pd.DataFrame | None = None,
) -> None:
    """Generate ablation_throughput.png and ablation_speedup.png into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _agg if _agg is not None else _build_agg(agg_df)
    _plot_throughput(agg, out_dir, gpu_name=gpu_name)
    _plot_speedup(agg, out_dir, gpu_name=gpu_name)


def _plot_throughput(
    agg: pd.DataFrame, out_dir: Path, gpu_name: str | None = None
) -> None:
    n_configs = len(ABLATION_CONFIG_LABELS)
    # Separator y-positions (midpoint of each inter-group gap).
    # _BRANCH_Y_POS gaps: trunk(0,0.7) → gap → streams(1.8,2.5) → gap → compile(3.6,4.3)
    sep_trunk_streams = 1.25  # midpoint between B(0.7) and C(1.8)
    sep_streams_compile = 3.05  # midpoint between C+FL(2.5) and D(3.6)

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    axes_flat: list[plt.Axes] = [
        axes[0, 0],
        axes[0, 1],
        axes[1, 0],
        axes[1, 1],
        axes[2, 0],
        axes[2, 1],
    ]

    # Row group labels (outside the subplot area) — 3 categories.
    from figs.i18n import pt as _pt

    fig.text(
        0.01,
        0.83,
        _pt("ablation_heterogeneous"),
        va="center",
        ha="left",
        fontsize=9,
        fontweight="bold",
        rotation=90,
        color="#444444",
    )
    fig.text(
        0.01,
        0.51,
        _pt("ablation_struct_homog"),
        va="center",
        ha="left",
        fontsize=9,
        fontweight="bold",
        rotation=90,
        color="#444444",
    )
    fig.text(
        0.01,
        0.18,
        _pt("ablation_pure_homog"),
        va="center",
        ha="left",
        fontsize=9,
        fontweight="bold",
        rotation=90,
        color="#444444",
    )

    for ax, exp_id in zip(axes_flat, ABLATION_EXPS):
        vals = [_get_throughput(agg, exp_id, i) for i in range(n_configs)]

        for i, (val, color) in enumerate(zip(vals, _BRANCH_COLORS)):
            bar_val = val if not math.isnan(val) else 0.0
            hatch = "//" if i == n_configs - 1 else None
            ax.barh(
                _BRANCH_Y_POS[i],
                bar_val,
                color=color,
                hatch=hatch,
                edgecolor="white" if hatch is None else "#555555",
                height=0.6,
            )
            if not math.isnan(val) and val > 0:
                ax.text(
                    bar_val * 1.01,
                    _BRANCH_Y_POS[i],
                    f"{val:,.0f}",
                    va="center",
                    ha="left",
                    fontsize=8,
                )

        # Separator lines between trunk / streams / compile groups
        ax.axhline(y=sep_trunk_streams, color="#cccccc", linestyle="--", linewidth=0.8)
        ax.axhline(
            y=sep_streams_compile, color="#cccccc", linestyle="--", linewidth=0.8
        )

        ax.set_yticks(_BRANCH_Y_POS)
        ax.set_yticklabels(ABLATION_CONFIG_LABELS, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(pt("ablation_throughput_ylabel"), fontsize=9)
        desc = ABLATION_EXP_INFO[exp_id]["desc"].replace(r"\,", " ")
        ax.set_title(f"{exp_id}: {desc}", fontsize=10)
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(pt("ablation_throughput_title"), fontsize=12)
    _save(
        fig,
        out_dir,
        "ablation_throughput.png",
        gpu_name=gpu_name,
        tight_rect=(0.05, 0, 1, 0.93),
    )


_COLOR_TRUNK = "#555555"
_COLOR_STREAMS = "#2CA02C"
_COLOR_COMPILE = "#D6601D"


def _plot_speedup(
    agg: pd.DataFrame, out_dir: Path, gpu_name: str | None = None
) -> None:
    """One subplot per experiment showing the bifurcated speedup ladder.

    Topology per subplot:
        Baseline ─ Vmap ─┬─ Streams ─ C+FL     (streams branch, green)
                         └─ Compile ─ D+FL       (compile branch, orange)

    X positions: 0=Baseline, 1=Vmap, 2=step (C and D), 3=terminal (C+FL and D+FL).
    """
    fig, axes = plt.subplots(3, 2, figsize=(12, 13))
    axes_flat: list[plt.Axes] = [
        axes[0, 0],
        axes[0, 1],
        axes[1, 0],
        axes[1, 1],
        axes[2, 0],
        axes[2, 1],
    ]

    x_baseline, x_vmap, x_step, x_terminal = 0, 1, 2, 3
    _COLOR_CFL = "#1A7A1A"  # darker green for C+FL
    _COLOR_DFL = "#D62728"  # red-orange for D+FL

    for ax, exp_id in zip(axes_flat, ABLATION_EXPS):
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

        ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, linewidth=1)

        # Trunk: Baseline → Vmap
        ax.plot(
            [x_baseline, x_vmap],
            [spd_baseline, spd_vmap],
            color=_COLOR_TRUNK,
            marker="o",
            markersize=7,
            linewidth=2.2,
        )
        # Streams branch: Vmap → Streams → C+FL
        ax.plot(
            [x_vmap, x_step, x_terminal],
            [spd_vmap, spd_streams, spd_cfl],
            color=_COLOR_STREAMS,
            marker="o",
            markersize=7,
            linewidth=2.2,
        )
        # Compile branch: Vmap → Compile → D+FL
        ax.plot(
            [x_vmap, x_step, x_terminal],
            [spd_vmap, spd_compile, spd_fl],
            color=_COLOR_COMPILE,
            marker="o",
            markersize=7,
            linewidth=2.2,
        )

        # Annotations for trunk
        for xv, yv in ((x_baseline, spd_baseline), (x_vmap, spd_vmap)):
            if not math.isnan(yv):
                ax.annotate(
                    f"{yv:.2f}×",
                    (xv, yv),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color=_COLOR_TRUNK,
                )
        # Annotations at x_step (C and D)
        if not math.isnan(spd_streams):
            ax.annotate(
                f"{spd_streams:.2f}×",
                (x_step, spd_streams),
                xytext=(-8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8,
                color=_COLOR_STREAMS,
            )
        if not math.isnan(spd_compile):
            ax.annotate(
                f"{spd_compile:.2f}×",
                (x_step, spd_compile),
                xytext=(8, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8,
                color=_COLOR_COMPILE,
            )
        # Annotations at x_terminal (C+FL and D+FL)
        if not math.isnan(spd_cfl):
            ax.annotate(
                f"{spd_cfl:.2f}×",
                (x_terminal, spd_cfl),
                xytext=(-8, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=8,
                color=_COLOR_CFL,
            )
        if not math.isnan(spd_fl):
            ax.annotate(
                f"{spd_fl:.2f}×",
                (x_terminal, spd_fl),
                xytext=(8, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=8,
                color=_COLOR_DFL,
            )

        ax.set_xticks([x_baseline, x_vmap, x_step, x_terminal])
        ax.set_xticklabels(
            [ABLATION_CONFIG_LABELS[0], ABLATION_CONFIG_LABELS[1], "", ""],
            fontsize=9,
        )
        ticklabels = ax.get_xticklabels()
        ticklabels[0].set_color(_COLOR_TRUNK)
        ticklabels[1].set_color(_COLOR_TRUNK)

        # Dual-color labels at x_step: Streams (green) above, Compile (orange) below
        ax.annotate(
            ABLATION_CONFIG_LABELS[2],  # C / Streams
            xy=(x_step, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -8),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color=_COLOR_STREAMS,
        )
        ax.annotate(
            ABLATION_CONFIG_LABELS[4],  # D / Compile
            xy=(x_step, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -20),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color=_COLOR_COMPILE,
        )
        # Dual-color labels at x_terminal: fl above, fl below
        ax.annotate(
            ABLATION_CONFIG_LABELS[3],  # C+FL
            xy=(x_terminal, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -8),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color=_COLOR_CFL,
        )
        ax.annotate(
            ABLATION_CONFIG_LABELS[5],  # D+FL
            xy=(x_terminal, 0),
            xycoords=("data", "axes fraction"),
            xytext=(0, -20),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            color=_COLOR_DFL,
        )

        ax.set_xlim(-0.3, 3.3)
        y_vals = [
            v
            for v in [spd_baseline, spd_vmap, spd_streams, spd_cfl, spd_compile, spd_fl]
            if not math.isnan(v)
        ]
        if y_vals:
            y_min, y_max = min(y_vals), max(y_vals)
            margin = (y_max - y_min) * 0.18 + 0.05
            ax.set_ylim(y_min - margin * 0.5, y_max + margin)

        desc = ABLATION_EXP_INFO[exp_id]["desc"].replace(r"\,", " ")
        ax.set_title(f"{exp_id}: {desc}", fontsize=10)
        ax.set_ylabel(pt("ablation_speedup_ylabel"), fontsize=9)
        ax.grid(alpha=0.3, axis="y")

    fig.suptitle(pt("ablation_speedup_title"), fontsize=12)
    _save(
        fig,
        out_dir,
        "ablation_speedup.png",
        gpu_name=gpu_name,
        tight_rect=(0, 0.04, 1, 0.95),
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


_ABLATION_GROUPS: list[tuple[str, list[str]]] = [
    ("ablation_heterogeneous", ["E16", "E17"]),
    ("ablation_struct_homog", ["E15", "E12"]),
    ("ablation_pure_homog", ["E06", "E01"]),
]

_MODEL_NAMES: dict[str, str] = {
    **_BASE_MODEL_NAMES,
    "lenet": "LeNet",
    "transformer": "Transformer",
    "xlm_roberta": "XLM-R",
    "vgg16_cbam": "VGG16-CBAM",
}
_DATASET_NAMES: dict[str, str] = {
    **_BASE_DATASET_NAMES,
    "mnist": "MNIST",
    "wikitext": "WikiText",
    "sst2": "SST-2",
    "imagenette": "Imagenette",
}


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
    if cfg.get("type") == "hpo" and "search_space" in cfg:
        k: int | str = 1
        for vals in cfg["search_space"].values():
            k *= len(vals)
    else:
        k = cfg.get("committee_size") or cfg.get("folds") or "---"
    tipo = TYPE_NAMES.get(cfg.get("type", ""), "---")
    return model, dataset, str(k), tipo


def gen_ablation_table(
    agg_df: pd.DataFrame,
    out_format: str = "tex",
    _agg: pd.DataFrame | None = None,
) -> str:
    """Generate LaTeX ablation table (rows = experiments + config sub-rows).

    Columns: Exp. | Modelo | Dataset | N | Configuración | T(s) | U(%) | Spd
    Multi-model experiments (E16/E17) use \\makecell to list all models/datasets.
    Best per experiment = config with lowest T_group.
    """
    agg = _agg if _agg is not None else _build_agg(agg_df)
    reg = load_registry()

    def get_t(exp: str, cfg: int) -> float:
        return _get_metric(agg, exp, cfg, "T_group")

    def get_u(exp: str, cfg: int) -> float:
        return _get_metric(agg, exp, cfg, "gpu_util_mean")

    best_cfg: dict[str, int] = {}
    for exp in ABLATION_EXPS:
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

    ncols = 10  # Exp + Modelo + Dataset + N + Tipo + Config + T + U + VRAM + Spd
    body: list[str] = [
        r"\begingroup",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{} l l l c l l r r c r @{}}",
        r"\toprule",
        (
            f"\\textbf{{{tt('col_exp')}}} & \\textbf{{{tt('col_model')}}} &"
            f" \\textbf{{{tt('col_dataset')}}} & \\textbf{{{tt('col_n')}}} &"
            f" \\textbf{{{tt('col_type')}}} & \\textbf{{{tt('col_config')}}} &"
            f" \\textbf{{{tt('col_time')}}}\\,(s) & \\textbf{{$U$\\,(\\%)}}"
            f" & \\textbf{{VRAM}} & \\textbf{{Spd}} \\\\"
        ),
        r"\midrule",
    ]

    for g_idx, (group_key, exps) in enumerate(_ABLATION_GROUPS):
        body.append(
            f"\\multicolumn{{{ncols}}}{{@{{}}l}}"
            r"{\textit{\small " + tt(group_key) + r"}} \\"
        )
        body.append(r"\addlinespace[2pt]")

        for e_idx, exp in enumerate(exps):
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
                spd_str = _fmt_spd(spd)
                if is_best:
                    t_str = r"\cellcolor{best}\textbf{" + t_str + "}"
                    u_str = r"\cellcolor{best}\textbf{" + u_str + "}"
                    spd_str = r"\cellcolor{best}\textbf{" + spd_str + "}"
                cfg_cell = tree_prefix[cfg_idx] + cfg_label.replace("_", r"\_")
                # Exp/Modelo/Dataset/N/Tipo only on first sub-row (Baseline)
                if cfg_idx == 0:
                    row = (
                        f"{exp} & {modelo_cell} & {dataset_cell} & {n_str} & {tipo_cell}"
                        f" & {cfg_cell} & {t_str} & {u_str} & {vram_str} & {spd_str} \\\\"
                    )
                else:
                    row = (
                        f" & & & & & {cfg_cell}"
                        f" & {t_str} & {u_str} & {vram_str} & {spd_str} \\\\"
                    )
                body.append(row)

            if e_idx < len(exps) - 1:
                body.append(r"\addlinespace[2pt]")

        if g_idx < len(_ABLATION_GROUPS) - 1:
            body.append(r"\midrule")

    footnote_lines = "\n".join(f.detail for f in _MULTI_MODEL_FOOTNOTES.values())
    body += [
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\vspace{6pt}",
        r"\noindent{\scriptsize"
        + "\n"
        + tt("legend_t")
        + "\n"
        + tt("legend_u")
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
    abl_df = load_ablation(groups_raw, gpu_filter=gpu_filter)
    if abl_df.empty:
        gpu_info = f" for {gpu_filter}" if gpu_filter else ""
        print(f"  [ablation] No ablation data found{gpu_info} — skipping.")
        return

    gpu_label = extract_gpu_name(abl_df)
    plot_dir = out_dir / "ablation"
    gpu_info = f" ({gpu_label})" if gpu_label else ""
    print(f"{'=' * 60}")
    print(f"  [ablation] plots + table_ablation{gpu_info}")
    agg = _build_agg(abl_df)
    gen_ablation_plots(abl_df, plot_dir, gpu_name=gpu_label, _agg=agg)
    emit_table(
        out_dir,
        "table_ablation",
        gen_ablation_table(abl_df, out_format="tex", _agg=agg),
        gen_ablation_table(abl_df, out_format="pdf", _agg=agg),
    )
    print()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--gpu",
        default=None,
        metavar="GPU_NAME",
        help="Filter ablation runs by GPU name (e.g. 'Tesla L4'). Default: no filter.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(paths.figs_dir()),
        help="Where the timestamped render directory is created.",
    )
    parser.add_argument(
        "--runs-dir",
        default=str(paths.runs_dir()),
        help="Directory with master CSVs (default: runs).",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Ignored — present for CLI uniformity.",
    )
    parser.add_argument(
        "--lang",
        choices=["es", "en"],
        default="es",
        help="Output language: es (default) or en.",
    )
    args = parser.parse_args()
    set_lang(args.lang)

    runs_dir = Path(args.runs_dir)
    print("Loading data ...")
    groups_raw, individual_raw = load_data(runs_dir)

    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(args.out_dir) / timestamp
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output -> {out_dir}\n")

    generate(
        groups_raw,
        individual_raw,
        out_dir,
        gpu_filter=args.gpu,
    )

    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
