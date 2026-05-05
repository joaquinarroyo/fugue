"""
Generate LaTeX comparison tables from master_groups.csv.

Four tables:
  tabla_base_nocompile.pdf  — Seq + parallel, ensemble+CV (E01–E11), sin compilación
  tabla_base_compile.pdf    — Seq + parallel, ensemble+CV (E01–E11), con compilación
  tabla_hpo_nocompile.pdf   — Seq + MPS + schedulers Ray [+extra], HPO (E12–E15), sin compilación
  tabla_hpo_compile.pdf     — Seq + MPS + schedulers Ray [+extra], HPO (E12–E15), con compilación

Extension points (module-level constants):
  BASE_PARALLEL      — add ("unifiednn", "UnifiedNN") to include it in base tables
  HPO_SERIES         — append ("executor_key", "Display") to add HPO columns

Usage:
    python -m figs.gen_tables
    python -m figs.gen_tables --table base
    python -m figs.gen_tables --table hpo
    python -m figs.gen_tables --table base_nocompile
    python -m figs.gen_tables --table hpo_compile
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pandas as pd

from figs.i18n import set_lang, tt  # noqa: F401  (set_lang re-exported for callers)
from figs.plotter import EXECUTOR_LABELS

# ── Experiment ordering ───────────────────────────────────────────────────────

CASE1_GROUPS: dict[str, list[str]] = {
    "small":  ["E05", "E06", "E07", "E09"],
    "medium": ["E01", "E02", "E08", "E10"],
    "large":  ["E03", "E04", "E11"],
}
CASE2_ORDER = ["E14", "E15", "E12", "E13"]

# ── Display name maps ─────────────────────────────────────────────────────────

MODEL_NAMES = {
    "mlp":                "MLP",
    "simplecnn":          "SimpleCNN",
    "mobilenet_v3_small": "MobileNetV3-S",
    "resnet18":           "ResNet-18",
    "resnet50":           "ResNet-50",
}
DATASET_NAMES = {
    "cal_housing": r"Cal.\ Housing",
    "cifar10":     "CIFAR-10",
    "cifar100":    "CIFAR-100",
}
TYPE_NAMES = {
    "ensemble": "Ens.",
    "cv":       "CV",
    "hpo":      "HPO",
}

def _size_labels_base() -> dict[str, str]:
    return {
        "small":  tt("size_small_base"),
        "medium": tt("size_medium_base"),
        "large":  tt("size_large_base"),
    }


def _size_labels_hpo() -> dict[str, str]:
    return {
        "small":  tt("size_small_hpo"),
        "medium": tt("size_medium_hpo"),
        "large":  tt("size_large_hpo"),
    }
CASE2_SIZE = {"E12": "medium", "E13": "large", "E14": "small", "E15": "small"}

# ── Executor extension points ─────────────────────────────────────────────────
#
# BASE_PARALLEL: parallel executors shown in ensemble+CV tables.
#   Each entry: (executor_key_in_csv, display_name_in_LaTeX)
#
# HPO_SERIES: HPO table columns (one row per Ray scheduler since Ray's
#   scheduler is the relevant comparison axis for HPO).  Each entry:
#   (series_key_in_aggregated_HPO_df, display_name_in_LaTeX).

BASE_PARALLEL: list[tuple[str, str]] = [
    ("mp",        "MPS"),
    ("ray",       "Ray"),
    ("unifiednn", "UnifiedNN"),
]

HPO_SERIES: list[tuple[str, str]] = [
    ("mps",       "MPS"),
    ("fifo",      "FIFO"),
    ("asha",      "ASHA"),
    ("median",    "Median"),
    ("hyperband", "HB"),
    ("unifiednn", "UnifiedNN"),
]

# Maps each HPO series key (as stored in agg_hpo["series"]) to the executor
# name it comes from.  Used by gen_all_plots to filter table columns when
# --executors restricts which executors are active.
HPO_SERIES_EXECUTOR: dict[str, str] = {
    "mps":       "mp",
    "fifo":      "ray",
    "asha":      "ray",
    "median":    "ray",
    "hyperband": "ray",
    "unifiednn": "unifiednn",
}

# ── LaTeX preamble ────────────────────────────────────────────────────────────

_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[paperwidth={width}, paperheight={height}, top=0.3cm, bottom=0.3cm, left=1.5cm, right=1.5cm]{geometry}
\usepackage[active, tightpage]{preview}
\PreviewBorder=20pt
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[{babel_lang}]{babel}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{caption}
\usepackage{amsmath}
\usepackage{makecell}
\usepackage[table]{xcolor}
\definecolor{best}{rgb}{0.82, 0.93, 0.82}

\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{R}[1]{>{\raggedleft\arraybackslash}p{#1}}

\pagestyle{empty}
"""


def _make_latex_document(body: list[str], width: str, height: str) -> str:
    head = [
        _PREAMBLE.replace("{width}", width).replace("{height}", height).replace("{babel_lang}", tt("babel_lang")),
        r"\begin{document}",
        r"\begin{preview}",
        r"\centering",
    ]
    tail = [r"\end{preview}", r"\end{document}"]
    return "\n".join(head + body + tail)


def _wrap_tabular_only(body: list[str]) -> str:
    """Return a tabular-only fragment for ``\\input{}``.

    Strips the leading ``\\captionof{table}{...}`` and ``\\label{...}`` lines
    so the parent document owns the caption/label, and wraps the rest in
    ``\\begingroup ... \\endgroup`` to scope ``\\renewcommand`` and
    ``\\setlength`` changes.
    """
    cleaned: list[str] = []
    # ``\captionof{table}{%`` spans multiple lines — skip until matching ``}``.
    skip_until_close = False
    for line in body:
        stripped = line.lstrip()
        if skip_until_close:
            if stripped == "}":
                skip_until_close = False
            continue
        if stripped.startswith(r"\captionof{table}"):
            if not line.rstrip().endswith("}"):
                skip_until_close = True
            continue
        if stripped.startswith(r"\label{"):
            continue
        cleaned.append(line)
    return "\n".join([r"\begingroup", *cleaned, r"\endgroup"])


# ── Value formatters ──────────────────────────────────────────────────────────


_ABBREV: dict[str, str] = {
    "seq":       "seq",
    "mp":        "mps",
    "ray":       "ray",
    "unifiednn": "uni",
    "mps":       "mps",
    "fifo":      "fifo",
    "asha":      "asha",
    "median":    "med",
    "hyperband": "hb",
}


def _T_cell(abbrev: str) -> str:
    return r"\textbf{$T_{\text{" + abbrev + r"}}$\,(s)}"


def _U_cell(abbrev: str) -> str:
    return r"\textbf{$U_{\text{" + abbrev + r"}}$\,(\%)}"


def _cell(val: str, bold: bool = False) -> str:
    return r"\textbf{" + val + r"}" if bold else val


def fmt_T(val: float) -> str:
    if math.isnan(val):
        return "---"
    return f"{val:.0f}" if val >= 100 else f"{val:.1f}"


def fmt_util(val: float) -> str:
    if math.isnan(val):
        return "---"
    return f"{val:.1f}"


def fmt_spd(val: float, best: bool = False) -> str:
    if math.isnan(val):
        return "---"
    txt = f"{val:.2f}$\\times$"
    return _cell(txt, bold=best)


# ── Registry helpers ──────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def load_registry(path: str = "registry/experiments.json") -> dict:
    with open(path) as f:
        return json.load(f)


def get_k(cfg: dict) -> int:
    t = cfg.get("type", "")
    if t == "ensemble":
        return int(cfg.get("committee_size", 0))
    if t == "cv":
        return int(cfg.get("folds", 0))
    if t == "hpo":
        ss = cfg.get("search_space", {})
        k = 1
        for v in ss.values():
            k *= len(v)
        return k
    return 0


# ── Data loading ──────────────────────────────────────────────────────────────


def _seq_util_from_individual(
    individual: pd.DataFrame | None,
) -> pd.DataFrame:
    """Compute seq gpu_util_mean per (exp_id, compile) from per-job rows.

    seq's group-level ``gpu_util_mean`` is NaN by design (the device monitor
    runs per job in sequential mode), so we aggregate the per-job means
    weighted by ``total_time_s`` to recover a single seq utilisation
    figure.  Returns an empty DataFrame when individual data is missing.
    """
    if individual is None or individual.empty:
        return pd.DataFrame(columns=["exp_id", "compile", "gpu_util_mean"])
    sub = individual[individual["executor"] == "seq"].copy()
    if sub.empty or "gpu_util_mean" not in sub.columns:
        return pd.DataFrame(columns=["exp_id", "compile", "gpu_util_mean"])
    sub["w"] = sub.get("total_time_s", pd.Series(1.0, index=sub.index)).fillna(1.0)
    sub["weighted"] = sub["gpu_util_mean"] * sub["w"]
    return (
        sub.groupby(["exp_id", "compile"])
        .apply(
            lambda d: pd.Series(
                {
                    "gpu_util_mean": (
                        (d["weighted"].sum() / d["w"].sum())
                        if d["w"].sum() > 0
                        else float("nan")
                    )
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )


def load_base(
    groups_path: Path | pd.DataFrame,
    individual: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Ensemble + CV rows for seq and all BASE_PARALLEL executors."""
    all_execs = ["seq"] + [key for key, _ in BASE_PARALLEL]
    df = groups_path if isinstance(groups_path, pd.DataFrame) else pd.read_csv(groups_path)
    sub = df[
        df["executor"].isin(all_execs) & df["mode"].isin(["ensemble", "cv"])
    ].copy()
    agg = (
        sub.groupby(["exp_id", "executor", "compile"])
        .agg(
            T_group=("T_group", "mean"),
            energy_group=("energy_group", "mean"),
            gpu_util_mean=("gpu_util_mean", "mean"),
        )
        .reset_index()
    )
    # Patch seq's NaN gpu_util_mean with the time-weighted mean from per-job rows.
    seq_util = _seq_util_from_individual(individual)
    if not seq_util.empty:
        agg = agg.merge(seq_util, on=["exp_id", "compile"], how="left", suffixes=("", "_ind"))
        seq_mask = agg["executor"] == "seq"
        agg.loc[seq_mask, "gpu_util_mean"] = agg.loc[seq_mask, "gpu_util_mean_ind"]
        agg = agg.drop(columns=["gpu_util_mean_ind"])
    return agg


def load_hpo(
    groups_path: Path | pd.DataFrame,
    individual: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """HPO rows: seq + MPS + all Ray schedulers + non-Ray HPO executors."""
    extra_execs = {
        HPO_SERIES_EXECUTOR[k] for k, _ in HPO_SERIES
    } - {"mp", "ray"}
    all_execs = ["seq", "mp", "ray"] + sorted(extra_execs)
    df = groups_path if isinstance(groups_path, pd.DataFrame) else pd.read_csv(groups_path)
    sub = df[df["executor"].isin(all_execs) & (df["mode"] == "hpo")].copy()

    def _series(row: pd.Series) -> str:
        if row["executor"] == "seq":
            return "seq"
        if row["executor"] == "mp":
            return "mps"
        if row["executor"] == "ray":
            return row["scheduler"]
        return row["executor"]  # e.g. "unifiednn"

    sub["series"] = sub.apply(_series, axis=1)
    agg = (
        sub.groupby(["exp_id", "series", "compile"])
        .agg(
            T_group=("T_group", "mean"),
            energy_group=("energy_group", "mean"),
            gpu_util_mean=("gpu_util_mean", "mean"),
        )
        .reset_index()
    )
    # Patch seq's NaN gpu_util_mean with the time-weighted mean from per-job rows.
    seq_util = _seq_util_from_individual(individual)
    if not seq_util.empty:
        agg = agg.merge(seq_util, on=["exp_id", "compile"], how="left", suffixes=("", "_ind"))
        seq_mask = agg["series"] == "seq"
        agg.loc[seq_mask, "gpu_util_mean"] = agg.loc[seq_mask, "gpu_util_mean_ind"]
        agg = agg.drop(columns=["gpu_util_mean_ind"])
    return agg


# ── Shared helper ─────────────────────────────────────────────────────────────


def _best_of(times: dict[str, float]) -> str | None:
    valid = {k: v for k, v in times.items() if not math.isnan(v)}
    return min(valid, key=lambda k: valid[k]) if valid else None


# ── Dynamic LaTeX generators ──────────────────────────────────────────────────


def _base_colspec(parallel: list[tuple[str, str]]) -> str:
    exec_cols = "".join("\n  c\n  c\n  c" for _ in parallel)
    return (
        "\\begin{tabular}{\n"
        "  @{}\n"
        "  l\n"  # Exp
        "  l\n"  # Modelo
        "  l\n"  # Dataset
        "  c\n"  # Tipo
        "  c\n"  # N
        "  c\n"  # T_seq
        "  c"    # U_seq
        + exec_cols
        + "\n  @{}\n}"
    )


def _base_header(parallel: list[tuple[str, str]]) -> str:
    names = [name for _, name in parallel]

    # Layout: 5 info cols + 2 Seq cols + 3 cols per parallel executor.
    info_n = 5
    seq_n  = 2
    exec_first = info_n + seq_n + 1  # 1-based column index of first exec block

    seq_cmidrule = f"\\cmidrule(lr){{{info_n + 1}-{info_n + seq_n}}}"
    exec_cmidrules = "".join(
        f"\\cmidrule(lr){{{exec_first + 3*i}-{exec_first + 3*i + 2}}}"
        for i in range(len(parallel))
    )
    multi_execs = " &\n".join(
        f"\\multicolumn{{3}}{{c}}{{\\textbf{{{name}}}}}" for name in names
    )
    row2_cells = (
        [""] * info_n
        + [
            r"\multicolumn{1}{c}{\textbf{$T$\,(s)}}",
            r"\multicolumn{1}{c}{\textbf{$U$\,(\%)}}",
        ]
        + [
            cell
            for _ in parallel
            for cell in [
                r"\multicolumn{1}{c}{\textbf{$T$\,(s)}}",
                r"\multicolumn{1}{c}{\textbf{$U$\,(\%)}}",
                r"\multicolumn{1}{c}{\textbf{Spd}}",
            ]
        ]
    )

    return (
        "\\toprule\n"
        f"\\multirow{{2}}{{*}}{{\\textbf{{{tt('col_exp')}}}}} &\n"
        f"\\multirow{{2}}{{*}}{{\\textbf{{{tt('col_model')}}}}} &\n"
        f"\\multirow{{2}}{{*}}{{\\textbf{{{tt('col_dataset')}}}}} &\n"
        f"\\multirow{{2}}{{*}}{{\\textbf{{{tt('col_type')}}}}} &\n"
        f"\\multirow{{2}}{{*}}{{\\textbf{{{tt('col_n')}}}}} &\n"
        "\\multicolumn{2}{c}{\\textbf{Seq}} &\n"
        f"{multi_execs} \\\\\n"
        f"{seq_cmidrule}{exec_cmidrules}\n"
        + " & ".join(row2_cells)
        + " \\\\\n"
        "\\midrule"
    )


def _hpo_colspec(hpo_series: list[tuple[str, str]]) -> str:
    triple_cols = "".join("\n  c\n  c\n  c" for _ in hpo_series)
    return (
        "\\begin{tabular}{\n"
        "  @{}\n"
        "  l\n"  # Exp
        "  l\n"  # Modelo
        "  l\n"  # Dataset
        "  c\n"  # N
        "  c\n"  # T_seq
        "  c"    # U_seq
        + triple_cols
        + "\n  @{}\n}"
    )


def _hpo_header(hpo_series: list[tuple[str, str]]) -> str:
    names = [name for _, name in hpo_series]
    n = len(hpo_series)

    # Layout: 4 info cols (Exp, Modelo, Dataset, N) + T_seq + Util_seq + 3 cols
    # per series (Time, Spd, Util).  exec_first is the 1-based column index
    # of the first series-triple — used in cmidrule offsets.
    info_n = 4
    seq_n  = 2  # T_seq, Util_seq
    per_series = 3  # Time, Spd, Util
    exec_first = info_n + seq_n  # column-index BEFORE the first series block

    # Group consecutive series whose backing executor (per HPO_SERIES_EXECUTOR)
    # matches; the group label comes from EXECUTOR_LABELS.  This lets MPS and
    # UnifiedNN sit on their own (single column each) while the four Ray
    # schedulers collapse under a shared "Ray" header.
    groups: list[tuple[str, int, int]] = []
    i = 0
    while i < n:
        exec_key = HPO_SERIES_EXECUTOR.get(hpo_series[i][0], hpo_series[i][0])
        j = i + 1
        while (
            j < n
            and HPO_SERIES_EXECUTOR.get(hpo_series[j][0], hpo_series[j][0]) == exec_key
        ):
            j += 1
        label = EXECUTOR_LABELS.get(exec_key, exec_key)
        groups.append((label, i, j - i))
        i = j

    # Row 1: top-level groups.
    #   - Single-series groups (e.g. MPS) span both header rows via multirow{2}
    #     and leave row 2 empty for that column.
    #   - Multi-series groups (e.g. Ray) use multicolumn at row 1 and per-series
    #     labels at row 2.
    row1_cells: list[str] = []
    row2_cells: list[str] = []
    cmidrule_parts: list[str] = []
    for label, start, span in groups:
        if span == 1:
            row1_cells.append(
                f"\\multicolumn{{{per_series}}}{{c}}"
                f"{{\\multirow{{2}}{{*}}{{\\textbf{{{label}}}}}}}"
            )
            row2_cells.append(f"\\multicolumn{{{per_series}}}{{c}}{{}}")
        else:
            row1_cells.append(
                f"\\multicolumn{{{per_series*span}}}{{c}}{{\\textbf{{{label}}}}}"
            )
            for k in range(span):
                row2_cells.append(
                    f"\\multicolumn{{{per_series}}}{{c}}"
                    f"{{\\textbf{{{hpo_series[start+k][1]}}}}}"
                )
            cmidrule_parts.append(
                f"\\cmidrule(lr){{{exec_first + 1 + per_series*start}"
                f"-{exec_first + per_series*(start+span)}}}"
            )

    multi_groups = " &\n".join(row1_cells)
    group_cmidrules = "".join(cmidrule_parts)
    row2 = " & ".join(
        [""] * info_n + [r"\multicolumn{2}{c}{}"] + row2_cells
    )

    seq_cmidrule = f"\\cmidrule(lr){{{info_n + 1}-{info_n + seq_n}}}"
    pair_cmidrules = seq_cmidrule + "".join(
        f"\\cmidrule(lr){{{exec_first + 1 + per_series*i}"
        f"-{exec_first + per_series*(i+1)}}}"
        for i in range(n)
    )

    row3_cells = (
        [""] * info_n
        + [
            r"\multicolumn{1}{c}{\textbf{$T$\,(s)}}",
            r"\multicolumn{1}{c}{\textbf{$U$\,(\%)}}",
        ]
        + [
            cell
            for _ in hpo_series
            for cell in [
                r"\multicolumn{1}{c}{\textbf{$T$\,(s)}}",
                r"\multicolumn{1}{c}{\textbf{$U$\,(\%)}}",
                r"\multicolumn{1}{c}{\textbf{Spd}}",
            ]
        ]
    )

    return (
        "\\toprule\n"
        f"\\multirow{{3}}{{*}}{{\\textbf{{{tt('col_exp')}}}}} &\n"
        f"\\multirow{{3}}{{*}}{{\\textbf{{{tt('col_model')}}}}} &\n"
        f"\\multirow{{3}}{{*}}{{\\textbf{{{tt('col_dataset')}}}}} &\n"
        f"\\multirow{{3}}{{*}}{{\\textbf{{{tt('col_n')}}}}} &\n"
        "\\multicolumn{2}{c}{\\multirow{2}{*}{\\textbf{Seq}}} &\n"
        f"{multi_groups} \\\\\n"
        f"{group_cmidrules}\n"
        + row2
        + " \\\\\n"
        f"{pair_cmidrules}\n"
        + " & ".join(row3_cells)
        + " \\\\\n"
        "\\midrule"
    )


# ── Base table (ensemble+cv) ──────────────────────────────────────────────────


def gen_base_tex(
    agg: pd.DataFrame,
    reg: dict,
    compile_: bool,
    parallel: list[tuple[str, str]] | None = None,
    out_format: str = "pdf",
) -> str:
    """Base table (E01–E11, ensemble+CV) for one compile variant.

    *parallel* defaults to ``BASE_PARALLEL``; pass a custom list to include
    extra executors (e.g. UnifiedNN) on a per-call basis.

    *out_format*: ``"pdf"`` returns a self-contained standalone document;
    ``"tex"`` returns a tabular-only fragment for ``\\input{}`` from a
    parent document (no caption, no label, scoped via ``\\begingroup``).
    """
    if parallel is None:
        parallel = BASE_PARALLEL

    n = len(parallel)
    ncols = 7 + 3 * n  # 5 info + T_seq + Util_seq + 3 per parallel executor

    def get(exp_id: str, executor: str, c: bool, col: str) -> float:
        r = agg[
            (agg["exp_id"] == exp_id)
            & (agg["executor"] == executor)
            & (agg["compile"] == c)
        ]
        return float(r[col].iloc[0]) if not r.empty else float("nan")

    cmp_lbl = tt("compile_yes") if compile_ else tt("compile_no")
    lbl_key = "compile" if compile_ else "nocompile"
    exec_names = "/".join(name for _, name in parallel)

    body: list[str] = []
    body.append(
        r"\captionof{table}{%"
        "\n  "
        + tt("caption_base").format(exec_names=exec_names, cmp_lbl=cmp_lbl)
        + "\n}"
    )
    body.append(r"\label{tab:base_" + lbl_key + r"}")
    body.append(r"\small")
    body.append(r"\renewcommand{\arraystretch}{1.3}")
    body.append(r"\setlength{\tabcolsep}{6pt}")
    body.append(_base_colspec(parallel))
    body.append(_base_header(parallel))

    size_labels = _size_labels_base()
    for size, exps in CASE1_GROUPS.items():
        body.append(
            f"\\multicolumn{{{ncols}}}{{@{{}}l}}"
            r"{\textit{\small " + size_labels[size] + r"}}"
            r" \\[1pt]"
        )
        for exp_id in exps:
            cfg     = reg.get(exp_id, {})
            model   = MODEL_NAMES.get(cfg.get("model", ""),   cfg.get("model", ""))
            dataset = DATASET_NAMES.get(cfg.get("dataset", ""), cfg.get("dataset", ""))
            tipo    = TYPE_NAMES.get(cfg.get("type", ""),     cfg.get("type", ""))
            K       = get_k(cfg)

            # T_seq uses the same compile flag as the rest of the row so the
            # speedup column is apples-to-apples; falls back to compile=False
            # when seq+compile rows don't exist yet (legacy CSVs).
            T_seq = get(exp_id, "seq", compile_, "T_group")
            U_seq = get(exp_id, "seq", compile_, "gpu_util_mean")
            if math.isnan(T_seq):
                T_seq = get(exp_id, "seq", False, "T_group")
                U_seq = get(exp_id, "seq", False, "gpu_util_mean")
            T_par = {key: get(exp_id, key, compile_, "T_group")      for key, _ in parallel}
            U_par = {key: get(exp_id, key, compile_, "gpu_util_mean") for key, _ in parallel}
            best  = _best_of(T_par)
            spds  = {
                key: T_seq / T if (T > 0 and not math.isnan(T_seq)) else float("nan")
                for key, T in T_par.items()
            }

            exec_cells = [
                cell
                for key, _ in parallel
                for cell in (
                    [
                        r"\cellcolor{best}" + _cell(fmt_T(T_par[key]), bold=True),
                        r"\cellcolor{best}" + _cell(fmt_util(U_par[key]), bold=True),
                        r"\cellcolor{best}" + _cell(fmt_spd(spds[key]), bold=True),
                    ] if best == key else [
                        fmt_T(T_par[key]),
                        fmt_util(U_par[key]),
                        fmt_spd(spds[key]),
                    ]
                )
            ]
            parts = [exp_id, model, dataset, tipo, str(K), fmt_T(T_seq), fmt_util(U_seq)] + exec_cells
            body.append(" & ".join(parts) + r" \\")

        if size != "large":
            body.append(r"\addlinespace")

    body.append(r"\bottomrule")
    body.append(r"\end{tabular}")
    body.append(r"")
    body.append(r"\vspace{8pt}")
    body.append(
        r"\noindent{\scriptsize"
        "\n"
        + tt("legend_n") + "\n"
        + tt("legend_t") + "\n"
        + tt("legend_u") + "\n"
        + tt("legend_spd") + "\n"
        r"}"
    )
    # Page width grows with number of parallel executor blocks: 250 mm fits
    # two blocks (MPS + Ray) plus the new Util_seq column; each extra block
    # (e.g. UnifiedNN) adds three numeric columns + their col-sep, so we bump
    # 30 mm per extra executor.
    width_mm = 250 + 30 * max(0, len(parallel) - 2)
    if out_format == "tex":
        return _wrap_tabular_only(body)
    return _make_latex_document(body, f"{width_mm}mm", "180mm")


# ── HPO table ─────────────────────────────────────────────────────────────────


def gen_hpo_tex(
    agg: pd.DataFrame,
    reg: dict,
    compile_: bool,
    hpo_series: list[tuple[str, str]] | None = None,
    out_format: str = "pdf",
) -> str:
    """HPO table (E12–E15) for one compile variant.

    *hpo_series*: column subset to render; defaults to ``HPO_SERIES``.

    *out_format*: see :func:`gen_base_tex`.
    """
    if hpo_series is None:
        hpo_series = HPO_SERIES

    n      = len(hpo_series)
    ncols  = 6 + 3 * n  # 4 info + T_seq + Util_seq + 3 per series

    def get2(exp_id: str, series: str, c: bool, col: str) -> float:
        r = agg[
            (agg["exp_id"] == exp_id)
            & (agg["series"] == series)
            & (agg["compile"] == c)
        ]
        return float(r[col].iloc[0]) if not r.empty else float("nan")

    cmp_lbl = tt("compile_yes") if compile_ else tt("compile_no")
    lbl_key = "compile" if compile_ else "nocompile"

    top_groups: list[str] = []
    for key, _ in hpo_series:
        exec_key = HPO_SERIES_EXECUTOR.get(key, key)
        label = EXECUTOR_LABELS.get(exec_key, exec_key)
        if label not in top_groups:
            top_groups.append(label)
    if len(top_groups) == 1:
        exec_names = top_groups[0]
    elif len(top_groups) == 2:
        exec_names = f"{top_groups[0]} y {top_groups[1]}"
    else:
        exec_names = ", ".join(top_groups[:-1]) + f" y {top_groups[-1]}"

    has_ray = "Ray" in top_groups
    ray_note = tt("caption_ray_note") if has_ray else ""

    body: list[str] = []
    body.append(
        r"\captionof{table}{%"
        "\n  "
        + tt("caption_hpo").format(exec_names=exec_names, cmp_lbl=cmp_lbl, ray_note=ray_note)
        + "\n}"
    )
    body.append(r"\label{tab:hpo_" + lbl_key + r"}")
    body.append(r"\footnotesize")  # tighter than \small to fit 6 series
    body.append(r"\renewcommand{\arraystretch}{1.25}")
    body.append(r"\setlength{\tabcolsep}{6pt}")
    body.append(_hpo_colspec(hpo_series))
    body.append(_hpo_header(hpo_series))

    prev_size: str | None = None
    last_exp = CASE2_ORDER[-1]

    for exp_id in CASE2_ORDER:
        cfg     = reg.get(exp_id, {})
        model   = MODEL_NAMES.get(cfg.get("model", ""),    cfg.get("model", ""))
        dataset = DATASET_NAMES.get(cfg.get("dataset", ""), cfg.get("dataset", ""))
        K       = get_k(cfg)
        size    = CASE2_SIZE[exp_id]

        if size != prev_size:
            body.append(
                f"\\multicolumn{{{ncols}}}{{@{{}}l}}"
                r"{\textit{\small " + _size_labels_hpo()[size] + r"}}"
                r" \\[1pt]"
            )
            prev_size = size

        # T_seq uses the same compile flag as the rest of the row; falls back
        # to compile=False when seq+compile rows don't exist yet.
        T_seq = get2(exp_id, "seq", compile_, "T_group")
        U_seq = get2(exp_id, "seq", compile_, "gpu_util_mean")
        if math.isnan(T_seq):
            T_seq = get2(exp_id, "seq", False, "T_group")
            U_seq = get2(exp_id, "seq", False, "gpu_util_mean")

        parallel_T = {key: get2(exp_id, key, compile_, "T_group") for key, _ in hpo_series}
        parallel_U = {
            key: get2(exp_id, key, compile_, "gpu_util_mean") for key, _ in hpo_series
        }
        best = _best_of(parallel_T)
        spds = {
            key: T_seq / T if (T > 0 and not math.isnan(T_seq)) else float("nan")
            for key, T in parallel_T.items()
        }

        exec_cells: list[str] = []
        for key, _ in hpo_series:
            if key == best:
                exec_cells += [
                    r"\cellcolor{best}" + _cell(fmt_T(parallel_T[key]), bold=True),
                    r"\cellcolor{best}" + _cell(fmt_util(parallel_U[key]), bold=True),
                    r"\cellcolor{best}" + _cell(fmt_spd(spds[key]), bold=True),
                ]
            else:
                exec_cells += [
                    fmt_T(parallel_T[key]),
                    fmt_util(parallel_U[key]),
                    fmt_spd(spds[key]),
                ]

        parts = [exp_id, model, dataset, str(K), fmt_T(T_seq), fmt_util(U_seq)] + exec_cells
        body.append(" & ".join(parts) + r" \\")

        if exp_id != last_exp:
            body.append(r"\addlinespace")

    body.append(r"\bottomrule")
    body.append(r"\end{tabular}")
    body.append(r"")
    body.append(r"\vspace{8pt}")
    _SERIES_NOTE_KEYS = {"mps", "fifo", "asha", "median", "hyperband"}
    series_notes = "\n".join(
        tt(f"series_{k}") for k, _ in hpo_series if k in _SERIES_NOTE_KEYS
    )
    body.append(
        r"\noindent{\scriptsize"
        "\n"
        + tt("legend_n_hpo") + "\n"
        + tt("legend_t") + "\n"
        + tt("legend_u") + "\n"
        + tt("legend_spd") + "\n"
        + series_notes
        + "\n}"
    )
    # Each series contributes 3 numeric columns (Time, Spd, Util) at roomy
    # widths so multi-column group labels and 4-digit times don't collide.
    # Baseline 350 mm fits five Ray-style series; every extra series adds
    # 38 mm.  6 series (MPS + 4 Ray + UnifiedNN) → 388 mm.
    width_mm = 350 + 38 * max(0, len(hpo_series) - 5)
    if out_format == "tex":
        return _wrap_tabular_only(body)
    return _make_latex_document(body, f"{width_mm}mm", "135mm")


# ── LaTeX compilation ─────────────────────────────────────────────────────────


@lru_cache(maxsize=1)
def _find_tectonic() -> str:
    which = shutil.which("tectonic")
    if which:
        return which
    fallback = "/opt/homebrew/bin/tectonic"
    if Path(fallback).exists():
        return fallback
    raise FileNotFoundError("tectonic not found in PATH or /opt/homebrew/bin/")


def compile_and_clean(tex_path: Path) -> None:
    tectonic = _find_tectonic()
    result = subprocess.run(
        [tectonic, tex_path.name],
        cwd=tex_path.parent,
        capture_output=True,
        text=True,
    )
    for line in (result.stdout + result.stderr).splitlines():
        if line.strip():
            print(f"    {line}")
    if result.returncode != 0:
        print(f"  ERROR: tectonic failed for {tex_path.name} (rc={result.returncode})")
    else:
        print(f"  Compiled → {tex_path.with_suffix('.pdf').name}")
        tex_path.unlink()


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--table",
        choices=[
            "base_nocompile", "base_compile",
            "hpo_nocompile",  "hpo_compile",
            "base", "hpo", "all",
        ],
        default="all",
        help="Which table(s) to generate (default: all)",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory containing master_groups.csv (default: runs)",
    )
    parser.add_argument(
        "--lang", choices=["es", "en"], default="es",
        help="Output language: es (default) or en",
    )
    parser.add_argument(
        "--out-format", choices=["pdf", "tex", "both"], default="pdf",
        help=(
            "pdf (default): standalone PDFs via tectonic. "
            "tex: tabular-only .tex fragments for \\input{}. "
            "both: emit both."
        ),
    )
    args = parser.parse_args()
    set_lang(args.lang)

    groups_path     = Path(args.runs_dir) / "master_groups.csv"
    individual_path = Path(args.runs_dir) / "master_individual.csv"
    now = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path(f"figs/tables/{now}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output → {out_dir}")

    reg = load_registry()
    individual = pd.read_csv(individual_path) if individual_path.exists() else None

    need_base = args.table in ("base_nocompile", "base_compile", "base", "all")
    need_hpo  = args.table in ("hpo_nocompile",  "hpo_compile",  "hpo",  "all")

    agg_base = load_base(groups_path, individual) if need_base else None
    agg_hpo  = load_hpo(groups_path,  individual) if need_hpo  else None

    def _emit(stem: str, gen, **gen_kwargs) -> None:
        # PDF: write a standalone .tex source and compile (tex file is then unlinked).
        if args.out_format in ("pdf", "both"):
            out = out_dir / f"{stem}.tex"
            out.write_text(gen(**gen_kwargs, out_format="pdf"), encoding="utf-8")
            compile_and_clean(out)
        # TEX: write a tabular-only fragment for \input{} (kept in place).
        if args.out_format in ("tex", "both"):
            out = out_dir / f"{stem}.tex"
            out.write_text(gen(**gen_kwargs, out_format="tex"), encoding="utf-8")
            print(f"  Wrote → {out.name}")

    if args.table in ("base_nocompile", "base", "all"):
        _emit("tabla_base_nocompile", gen_base_tex, agg=agg_base, reg=reg, compile_=False)
    if args.table in ("base_compile", "base", "all"):
        _emit("tabla_base_compile",   gen_base_tex, agg=agg_base, reg=reg, compile_=True)
    if args.table in ("hpo_nocompile", "hpo", "all"):
        _emit("tabla_hpo_nocompile",  gen_hpo_tex,  agg=agg_hpo,  reg=reg, compile_=False)
    if args.table in ("hpo_compile", "hpo", "all"):
        _emit("tabla_hpo_compile",    gen_hpo_tex,  agg=agg_hpo,  reg=reg, compile_=True)

    print("Done.")


if __name__ == "__main__":
    main()
