"""
UnifiedNN ablation study: plots + LaTeX table.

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
from figs.i18n import pt, set_lang, tt
from figs.plotter import _save, extract_gpu_name, load_data

# ── Constants ─────────────────────────────────────────────────────────────────

# Ordered for the 3×2 plot grid: heterogeneous arch / heterogeneous bs / homogeneous.
ABLATION_EXPS = ["E16", "E17", "E15", "E12", "E06", "E01"]

# Canonical config order: (compile, unn_features_string).
# Must match the exact string produced by UnifiedNNFeatures.to_csv_str().
# Topology:
#         A
#         │
#         B
#        ╱ ╲
#       C   D
#           │
#           D+FL
# C terminates the streams branch; D and D+FL terminate the compile branch.
# Streams and compile are mutually exclusive at runtime (CUDA Graph capture
# disables ambient streams), so they are NOT sequential — D does not include
# the gain of C.
ABLATION_CONFIGS: list[tuple[bool, str]] = [
    (False, "vf:0,s:0,fl:0"),  # A    — baseline (paper-equivalent)
    (False, "vf:1,s:0,fl:0"),  # B    — +vmap
    (False, "vf:1,s:1,fl:0"),  # C    — +streams (terminal: streams branch)
    (True,  "vf:1,s:0,fl:0"),  # D    — +compile (no fused_loss)
    (True,  "vf:1,s:0,fl:1"),  # D+FL — +compile +fused_loss
]

ABLATION_CONFIG_LABELS = [
    "Baseline",
    "+Vmap",
    "+Streams",
    "+Compile",
    "+Compile+FL",
]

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
        df["unn_features"] = df["unn_features"].astype(str).str.replace(
            r",br:[01]", "", regex=True
        )

    if gpu_filter is not None and "gpu_name" in df.columns:
        df = df[df["gpu_name"] == gpu_filter]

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
    return (
        df.groupby(["exp_id", "compile", "unn_features"])[
            ["throughput_group", "T_group", "gpu_util_mean"]
        ]
        .mean()
        .reset_index()
    )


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
    cmap = plt.cm.Oranges  # type: ignore[attr-defined]
    colors = [cmap(v) for v in np.linspace(0.35, 0.95, n_configs)]

    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    axes_flat: list[plt.Axes] = [
        axes[0, 0], axes[0, 1],
        axes[1, 0], axes[1, 1],
        axes[2, 0], axes[2, 1],
    ]

    # Row group labels (outside the subplot area) — 3 categories.
    from figs.i18n import pt as _pt

    fig.text(
        0.01, 0.83,
        _pt("ablation_heterogeneous"),
        va="center", ha="left",
        fontsize=9, fontweight="bold", rotation=90, color="#444444",
    )
    fig.text(
        0.01, 0.51,
        _pt("ablation_hetero_bs"),
        va="center", ha="left",
        fontsize=9, fontweight="bold", rotation=90, color="#444444",
    )
    fig.text(
        0.01, 0.18,
        _pt("ablation_homogeneous"),
        va="center", ha="left",
        fontsize=9, fontweight="bold", rotation=90, color="#444444",
    )

    for ax, exp_id in zip(axes_flat, ABLATION_EXPS):
        vals = [_get_throughput(agg, exp_id, i) for i in range(n_configs)]
        y_pos = np.arange(n_configs)

        for i, (val, color, _label) in enumerate(
            zip(vals, colors, ABLATION_CONFIG_LABELS)
        ):
            bar_val = val if not math.isnan(val) else 0.0
            hatch = "//" if i == n_configs - 1 else None
            ax.barh(
                y_pos[i],
                bar_val,
                color=color,
                hatch=hatch,
                edgecolor="white" if hatch is None else "#555555",
                height=0.6,
            )
            if not math.isnan(val) and val > 0:
                ax.text(
                    bar_val * 1.01,
                    y_pos[i],
                    f"{val:,.0f}",
                    va="center",
                    ha="left",
                    fontsize=8,
                )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(ABLATION_CONFIG_LABELS[::-1][::-1], fontsize=9)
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


def _plot_speedup(
    agg: pd.DataFrame, out_dir: Path, gpu_name: str | None = None
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(ABLATION_CONFIG_LABELS))

    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5, linewidth=1)

    for exp_id in ABLATION_EXPS:
        vals = [_get_throughput(agg, exp_id, i) for i in range(len(ABLATION_CONFIGS))]
        baseline = vals[0]
        speedups = [
            (
                v / baseline
                if (not math.isnan(v) and not math.isnan(baseline) and baseline > 0)
                else float("nan")
            )
            for v in vals
        ]
        desc = ABLATION_EXP_INFO[exp_id]["desc"].replace(r"\,", " ")
        ax.plot(
            x,
            speedups,
            marker="o",
            markersize=6,
            color=_EXP_COLORS.get(exp_id, "#999999"),
            label=f"{exp_id}: {desc}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(ABLATION_CONFIG_LABELS, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel(pt("ablation_speedup_ylabel"), fontsize=10)
    title = pt("ablation_speedup_title")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    _save(fig, out_dir, "ablation_speedup.png", gpu_name=gpu_name)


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
    ("ablation_hetero_bs", ["E15", "E12"]),
    ("ablation_homogeneous", ["E06", "E01"]),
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

    ncols = 9  # Exp + Modelo + Dataset + N + Tipo + Config + T + U + Spd
    body: list[str] = [
        r"\begingroup",
        r"\scriptsize",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{} l l l c l l r r r @{}}",
        r"\toprule",
        (
            f"\\textbf{{{tt('col_exp')}}} & \\textbf{{{tt('col_model')}}} &"
            f" \\textbf{{{tt('col_dataset')}}} & \\textbf{{{tt('col_n')}}} &"
            f" \\textbf{{{tt('col_type')}}} & \\textbf{{{tt('col_config')}}} &"
            f" \\textbf{{{tt('col_time')}}}\\,(s) & \\textbf{{$U$\\,(\\%)}} & \\textbf{{Spd}} \\\\"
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
                t_str, u_str, spd_str = _fmt_t(t_val), _fmt_u(u_val), _fmt_spd(spd)
                if is_best:
                    t_str = r"\cellcolor{best}\textbf{" + t_str + "}"
                    u_str = r"\cellcolor{best}\textbf{" + u_str + "}"
                    spd_str = r"\cellcolor{best}\textbf{" + spd_str + "}"
                # Exp/Modelo/Dataset/N/Tipo only on first sub-row (Baseline)
                if cfg_idx == 0:
                    row = f"{exp} & {modelo_cell} & {dataset_cell} & {n_str} & {tipo_cell} & {cfg_label} & {t_str} & {u_str} & {spd_str} \\\\"
                else:
                    row = f" & & & & & {cfg_label} & {t_str} & {u_str} & {spd_str} \\\\"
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
    return _make_standalone(fragment, caption, "tab:ablation", "200mm", "150mm")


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
        "--runs-dir",
        default="runs",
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
    out_dir = Path("figs") / timestamp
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
