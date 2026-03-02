"""
Comparison plots for benchmark results across executors.

Reads master_groups.csv and master_individual.csv and generates:
  - Throughput (samples/s) per experiment group
  - GPU utilization (%) per experiment group
  - Energy consumption (J) per experiment group
  - Speedup relative to seq baseline
  - Energy efficiency (samples/J)
  - Wall-clock time (s)

GPU util data sources (by design):
  - seq  : individual CSV (each job is monitored; averaged across jobs per group)
  - mp   : groups CSV (device-level monitor across all parallel processes)
  - ray  : groups CSV (device-level monitor, same as mp)
  - unifiednn: groups CSV

Usage:
    python -m plots.compare --executors seq mp --experiments E01 E02 E03
    python -m plots.compare -e seq mp ray -x E01 E03 E05 E07
    python -m plots.compare -e seq mp -x E01 E02 --output runs/plots/custom
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

# ── Visual config ────────────────────────────────────────────────────────────

EXECUTOR_COLORS = {
    "seq": "#4C72B0",
    "mp": "#55A868",
    "ray": "#C44E52",
    "unifiednn": "#DD8452",
}

EXECUTOR_LABELS = {
    "seq": "Sequential",
    "mp": "MPS",
    "ray": "Ray",
    "unifiednn": "UnifiedNN",
}

# Executors for which GPU util comes from groups CSV (group-level device monitor)
_GROUP_GPU_EXECUTORS = {"mp", "ray", "unifiednn"}


# ── Data loading ─────────────────────────────────────────────────────────────


def load_data(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and return (groups_df, individual_df)."""
    groups_path = runs_dir / "master_groups.csv"
    individual_path = runs_dir / "master_individual.csv"

    if not groups_path.exists():
        raise FileNotFoundError(f"Not found: {groups_path}")

    groups_df = pd.read_csv(groups_path)
    individual_df = (
        pd.read_csv(individual_path) if individual_path.exists() else pd.DataFrame()
    )
    return groups_df, individual_df


def filter_data(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    executors: list[str],
    experiments: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only requested executors and experiments."""
    g = groups_df[
        groups_df["executor"].isin(executors) & groups_df["exp_id"].isin(experiments)
    ].copy()
    ind = (
        individual_df[
            individual_df["executor"].isin(executors)
            & individual_df["exp_id"].isin(experiments)
        ].copy()
        if not individual_df.empty
        else pd.DataFrame()
    )
    return g, ind


# ── GPU util: unified view ───────────────────────────────────────────────────


def build_gpu_util_df(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    executors: list[str],
) -> pd.DataFrame:
    """
    Return a DataFrame with columns [exp_id, executor, gpu_util_mean, gpu_util_max]
    aggregated at group level, using the right source per executor:

      - seq (and any executor NOT in _GROUP_GPU_EXECUTORS):
            individual CSV → mean of per-job gpu_util_mean, weighted by total_time_s.
            Peak = mean of per-job gpu_util_max (max VRAM ever seen per job, averaged).
      - mp / ray / unifiednn:
            groups CSV → gpu_util_mean / gpu_util_max already at device level.
    """
    rows: list[dict] = []

    # --- executors that use individual-level GPU monitoring (seq) ---
    ind_executors = [e for e in executors if e not in _GROUP_GPU_EXECUTORS]
    if ind_executors and not individual_df.empty:
        ind_sub = individual_df[individual_df["executor"].isin(ind_executors)].copy()
        if (
            "gpu_util_mean" in ind_sub.columns
            and ind_sub["gpu_util_mean"].notna().any()
        ):
            # Time-weighted mean of gpu_util_mean per (group_id, exp_id, executor)
            ind_sub["w"] = ind_sub["total_time_s"].fillna(1.0)
            ind_sub["weighted_util"] = ind_sub["gpu_util_mean"] * ind_sub["w"]
            agg = (
                ind_sub.groupby(["exp_id", "executor"])
                .apply(
                    lambda d: pd.Series(
                        {
                            "gpu_util_mean": (
                                (d["weighted_util"].sum() / d["w"].sum())
                                if d["w"].sum() > 0
                                else np.nan
                            ),
                            "gpu_util_max": d["gpu_util_max"].max(),
                        }
                    ),
                    include_groups=False,
                )
                .reset_index()
            )
            rows.append(agg)

    # --- executors that use group-level GPU monitoring ---
    grp_executors = [e for e in executors if e in _GROUP_GPU_EXECUTORS]
    if grp_executors:
        grp_sub = groups_df[
            groups_df["executor"].isin(grp_executors)
            & groups_df[["gpu_util_mean", "gpu_util_max"]].notna().any(axis=1)
        ][["exp_id", "executor", "gpu_util_mean", "gpu_util_max"]].copy()
        if not grp_sub.empty:
            # Average across multiple runs of same (exp_id, executor)
            grp_agg = (
                grp_sub.groupby(["exp_id", "executor"])[
                    ["gpu_util_mean", "gpu_util_max"]
                ]
                .mean()
                .reset_index()
            )
            rows.append(grp_agg)

    if not rows:
        return pd.DataFrame(
            columns=["exp_id", "executor", "gpu_util_mean", "gpu_util_max"]
        )

    return pd.concat(rows, ignore_index=True)


def build_vram_df(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    executors: list[str],
) -> pd.DataFrame:
    """
    Return DataFrame with [exp_id, executor, vram_peak_mb]:
      - seq : max vram_peak_mb across individual jobs in the group (peak ever seen
              by any single job; since they run sequentially this is the VRAM headroom
              needed).
      - mp/ray/unifiednn: vram_peak_mb from groups CSV (device-wide peak).
    """
    rows: list[dict] = []

    ind_executors = [e for e in executors if e not in _GROUP_GPU_EXECUTORS]
    if ind_executors and not individual_df.empty:
        ind_sub = individual_df[individual_df["executor"].isin(ind_executors)].copy()
        if "vram_peak_mb" in ind_sub.columns and ind_sub["vram_peak_mb"].notna().any():
            agg = (
                ind_sub.groupby(["exp_id", "executor"])["vram_peak_mb"]
                .max()
                .reset_index()
            )
            rows.append(agg)

    grp_executors = [e for e in executors if e in _GROUP_GPU_EXECUTORS]
    if grp_executors:
        grp_sub = groups_df[
            groups_df["executor"].isin(grp_executors)
            & groups_df["vram_peak_mb"].notna()
        ][["exp_id", "executor", "vram_peak_mb"]].copy()
        if not grp_sub.empty:
            agg = (
                grp_sub.groupby(["exp_id", "executor"])["vram_peak_mb"]
                .mean()
                .reset_index()
            )
            rows.append(agg)

    if not rows:
        return pd.DataFrame(columns=["exp_id", "executor", "vram_peak_mb"])
    return pd.concat(rows, ignore_index=True)


# ── Groups-level aggregation (mean + std across multiple runs) ───────────────


def agg_groups(groups_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Return DataFrame with [exp_id, executor, mean, std] for a groups metric.
    Multiple runs of the same (exp_id, executor) are averaged.
    """
    return (
        groups_df.groupby(["exp_id", "executor"])[metric]
        .agg(mean="mean", std="std")
        .reset_index()
    )


def compute_speedup(groups_df: pd.DataFrame) -> pd.DataFrame:
    """Add 'speedup' column relative to seq baseline (per exp_id)."""
    df = groups_df.copy()
    seq_T = (
        df[df["executor"] == "seq"].groupby("exp_id")["T_group"].mean().rename("T_seq")
    )
    df = df.merge(seq_T, on="exp_id", how="left")
    df["speedup"] = df["T_seq"] / df["T_group"]
    return df


# ── Plotting helpers ─────────────────────────────────────────────────────────


def _bar_plot(
    ax: plt.Axes,
    df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    metric_mean: str,
    metric_std: str | None = None,
    fmt: str = ".1f",
    show_labels: bool = True,
) -> None:
    """Draw a grouped-bar chart on *ax*."""
    present = [e for e in executors if e in df["executor"].unique()]
    n = len(present)
    x = np.arange(len(experiments))
    width = 0.75 / max(n, 1)

    for i, exc in enumerate(present):
        sub = df[df["executor"] == exc].set_index("exp_id")
        vals = [
            sub.loc[exp, metric_mean] if exp in sub.index else np.nan
            for exp in experiments
        ]
        errs = (
            [
                sub.loc[exp, metric_std] if exp in sub.index else 0.0
                for exp in experiments
            ]
            if metric_std and metric_std in sub.columns
            else None
        )
        errs_clean = (
            [0.0 if (pd.isna(e) or pd.isna(v)) else e for e, v in zip(errs, vals)]
            if errs is not None
            else None
        )

        bars = ax.bar(
            x + i * width,
            [v if not pd.isna(v) else 0 for v in vals],
            width,
            label=EXECUTOR_LABELS.get(exc, exc),
            color=EXECUTOR_COLORS.get(exc, "#999999"),
            yerr=errs_clean if errs_clean else None,
            capsize=3,
            error_kw={"elinewidth": 1, "alpha": 0.7},
        )

        if show_labels:
            for bar, v in zip(bars, vals):
                if not pd.isna(v) and v > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + (bar.get_height() * 0.01),
                        f"{v:{fmt}}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=45,
                    )

    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels(experiments, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def _save(fig: plt.Figure, output_dir: Path, fname: str) -> None:
    fig.tight_layout()
    fig.savefig(output_dir / fname, dpi=150)
    plt.close(fig)
    print(f"  Saved: {fname}")


# ── Individual plot functions ────────────────────────────────────────────────


def plot_wallclock(
    groups_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    agg = agg_groups(groups_df, "T_group")
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(ax, agg, experiments, executors, "mean", "std", fmt=".1f")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title("Total Wall-Clock Time by Executor")
    _save(fig, output_dir, "wallclock.png")


def plot_energy(
    groups_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    agg = agg_groups(groups_df, "energy_group")
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(ax, agg, experiments, executors, "mean", "std", fmt=".0f")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Energy (J)")
    ax.set_title("Energy Consumption by Executor")
    _save(fig, output_dir, "energy.png")


def plot_energy_efficiency(
    groups_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    df = groups_df.copy()
    df["samples_per_j"] = df["total_samples"] / df["energy_group"].replace(0, np.nan)
    agg = (
        df.groupby(["exp_id", "executor"])["samples_per_j"]
        .agg(mean="mean", std="std")
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(ax, agg, experiments, executors, "mean", "std", fmt=".1f")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Energy Efficiency (samples/J)")
    ax.set_title("Energy Efficiency by Executor")
    _save(fig, output_dir, "energy_efficiency.png")


def plot_speedup(
    groups_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    if "seq" not in groups_df["executor"].unique():
        print("  Skipping speedup plot: no seq baseline in data")
        return
    df = compute_speedup(groups_df)
    agg = (
        df.groupby(["exp_id", "executor"])["speedup"]
        .agg(mean="mean", std="std")
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(ax, agg, experiments, executors, "mean", "std", fmt=".2f")
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.6, label="Baseline (seq=1)")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Speedup (vs Sequential)")
    ax.set_title("Speedup Relative to Sequential Baseline")
    ax.legend(fontsize=8)
    _save(fig, output_dir, "speedup.png")


def plot_gpu_util(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    gpu_df = build_gpu_util_df(groups_df, individual_df, executors)
    if gpu_df.empty or gpu_df["gpu_util_mean"].isna().all():
        print("  Skipping GPU util plot: no data")
        return

    agg = (
        gpu_df.groupby(["exp_id", "executor"])["gpu_util_mean"]
        .agg(mean="mean", std="std")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(ax, agg, experiments, executors, "mean", "std", fmt=".1f")
    ax.set_ylim(0, 105)
    ax.axhline(y=100, color="red", linestyle=":", alpha=0.4, linewidth=1)
    ax.set_xlabel("Experiment")
    ax.set_ylabel("GPU Utilization (%)")
    ax.set_title(
        "Mean GPU Utilization by Executor\n"
        "(seq: time-weighted avg of per-job monitoring; mp/ray: device-level group monitor)"
    )
    _save(fig, output_dir, "gpu_util.png")


def plot_vram(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    vram_df = build_vram_df(groups_df, individual_df, executors)
    if vram_df.empty or vram_df["vram_peak_mb"].isna().all():
        print("  Skipping VRAM plot: no data")
        return

    agg = (
        vram_df.groupby(["exp_id", "executor"])["vram_peak_mb"]
        .agg(mean="mean", std="std")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(ax, agg, experiments, executors, "mean", "std", fmt=".0f")
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Peak VRAM (MB)")
    ax.set_title(
        "Peak VRAM by Executor\n"
        "(seq: per-job max; mp/ray: device-wide peak across all parallel jobs)"
    )
    _save(fig, output_dir, "vram_peak.png")


def plot_accuracy_strip(
    runs_dir: Path,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    """
    Strip plot of final_val_acc per experiment, one dot per job coloured by executor.
    Reads accuracy from individual metrics.json files (not stored in master CSVs).
    """
    import glob as _glob

    rows: list[dict] = []
    for path in _glob.glob(str(runs_dir / "E*/2026*/*/metrics.json")):
        parts = Path(path).parts
        exp_id = parts[-4]
        job_id = parts[-2]
        with open(path) as f:
            m = json.load(f)
        if m.get("final_val_acc") is None:
            continue
        rows.append(
            {"exp_id": exp_id, "job_id": job_id, "final_val_acc": m["final_val_acc"]}
        )

    if not rows:
        print(
            "  Skipping accuracy strip plot: no metrics.json with final_val_acc found"
        )
        return

    acc_df = pd.DataFrame(rows)
    if individual_df.empty:
        print("  Skipping accuracy strip plot: no individual data")
        return

    acc_df = acc_df.merge(
        individual_df[["job_id", "exp_id", "executor"]],
        on=["job_id", "exp_id"],
        how="inner",
    )
    acc_df = acc_df[
        acc_df["executor"].isin(executors) & acc_df["exp_id"].isin(experiments)
    ]

    if acc_df.empty:
        print("  Skipping accuracy strip plot: no matching data after filter")
        return

    present = [e for e in executors if e in acc_df["executor"].unique()]
    n_exec = len(present)
    fig, ax = plt.subplots(figsize=(max(10, len(experiments) * 1.6), 5))

    x_positions = {exp: i for i, exp in enumerate(experiments)}

    step = 0.13
    offsets = {exc: (i - (n_exec - 1) / 2) * step for i, exc in enumerate(present)}

    for idx, exc in enumerate(present):
        sub = acc_df[acc_df["executor"] == exc]
        color = EXECUTOR_COLORS.get(exc, "#999999")
        offset = offsets[exc]

        for exp in experiments:
            vals = sub[sub["exp_id"] == exp]["final_val_acc"].values
            if len(vals) == 0:
                continue
            x = x_positions[exp] + offset
            ax.scatter(
                [x] * len(vals),
                vals,
                color=color,
                label=EXECUTOR_LABELS.get(exc, exc) if exp == experiments[0] else None,
                alpha=0.8,
                s=55,
                zorder=3,
                edgecolors="white",
                linewidths=0.4,
            )
            # Dashed mean line
            mean_val = vals.mean()
            ax.plot(
                [x - 0.09, x + 0.09],
                [mean_val, mean_val],
                color=color,
                linewidth=1.5,
                linestyle="--",
                zorder=4,
            )

    ax.set_xticks(range(len(experiments)))
    ax.set_xticklabels(experiments, fontsize=9)
    ax.set_ylabel("Final Validation Accuracy")
    ax.set_title(
        "Final Validation Accuracy per Job\n"
        "(overlapping dots = identical results across executors; line = mean)"
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)
    _save(fig, output_dir, "accuracy_strip.png")


# ── Scatter: GPU util vs wall-clock time ─────────────────────────────────────

# Size categories derived from single-job VRAM relative to T4 (15 GB)
#   small  : MLP / SimpleCNN / MobileNetV3-Small  (<500 MB  → <3% of T4)
#   medium : ResNet18                              (~2 GB    → ~13% of T4)
#   large  : ResNet50                              (~5 GB    → ~33% of T4)
_EXP_SIZE: dict[str, str] = {}  # populated lazily from Registries

SIZE_MARKERS = {"small": "o", "medium": "s", "large": "^"}
SIZE_LABELS = {
    "small": "Small  (<500 MB/job)",
    "medium": "Medium (~2 GB/job)",
    "large": "Large  (~5 GB/job)",
}


def _get_exp_size(exp_id: str) -> str:
    """Return the size category for an experiment, cached after first load."""
    if not _EXP_SIZE:
        try:
            from helpers.registries import Registries

            for eid, cfg in Registries.RUNS.items():
                _EXP_SIZE[eid] = cfg.get("size", "?")
        except Exception:
            pass
    return _EXP_SIZE.get(exp_id, "?")


def plot_scatter_util_vs_time(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
) -> None:
    """
    Scatter plot: GPU utilization (x-axis) vs wall-clock time (y-axis).

    Each point is one (exp_id, executor) pair.
    - Color  → executor
    - Marker → size category (small / medium / large)
    - Labels → exp_id

    The ideal strategy lives in the **bottom-right** corner:
    high GPU utilization AND low total time.
    """
    gpu_df = build_gpu_util_df(groups_df, individual_df, executors)
    if gpu_df.empty or gpu_df["gpu_util_mean"].isna().all():
        print("  Skipping scatter plot: no GPU util data")
        return

    time_agg = groups_df.groupby(["exp_id", "executor"])["T_group"].mean().reset_index()

    scatter_df = (
        gpu_df.merge(time_agg, on=["exp_id", "executor"], how="inner")
        .query("exp_id in @experiments and executor in @executors")
        .dropna(subset=["gpu_util_mean", "T_group"])
    )

    if scatter_df.empty:
        print("  Skipping scatter plot: no complete data after merge")
        return

    scatter_df = scatter_df.copy()
    scatter_df["size"] = scatter_df["exp_id"].apply(_get_exp_size)

    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")

    # ── Lines connecting same experiment across executors ─────────────────
    for exp_id, grp in scatter_df.groupby("exp_id"):
        if len(grp) > 1:
            grp_sorted = grp.set_index("executor")
            for exc_a, exc_b in [("seq", "mp"), ("seq", "ray")]:
                if exc_a in grp_sorted.index and exc_b in grp_sorted.index:
                    ax.plot(
                        [
                            grp_sorted.loc[exc_a, "gpu_util_mean"],
                            grp_sorted.loc[exc_b, "gpu_util_mean"],
                        ],
                        [
                            grp_sorted.loc[exc_a, "T_group"],
                            grp_sorted.loc[exc_b, "T_group"],
                        ],
                        color="#aaaaaa",
                        linewidth=0.9,
                        linestyle="--",
                        zorder=1,
                        alpha=0.6,
                    )

    for _, row in scatter_df.iterrows():
        exc = row["executor"]
        size = row["size"]
        ax.scatter(
            row["gpu_util_mean"],
            row["T_group"],
            color=EXECUTOR_COLORS.get(exc, "#999999"),
            marker=SIZE_MARKERS.get(size, "D"),
            s=110,
            alpha=0.85,
            zorder=3,
            edgecolors="white",
            linewidths=0.5,
        )
        ax.annotate(
            row["exp_id"],
            xy=(row["gpu_util_mean"], row["T_group"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7,
            alpha=0.75,
        )

    # ── Legends (executor color + size marker) ────────────────────────────
    present_execs = [e for e in executors if e in scatter_df["executor"].unique()]
    exec_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=EXECUTOR_COLORS.get(e, "#999"),
            markeredgecolor="white",
            markersize=9,
            label=EXECUTOR_LABELS.get(e, e),
        )
        for e in present_execs
    ]
    present_sizes = [
        s for s in ("small", "medium", "large") if s in scatter_df["size"].unique()
    ]
    size_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=SIZE_MARKERS[s],
            linestyle="none",
            markerfacecolor="#666666",
            markeredgecolor="white",
            markersize=9,
            label=SIZE_LABELS[s],
        )
        for s in present_sizes
    ]

    leg1 = ax.legend(
        handles=exec_handles,
        title="Executor",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        fontsize=8,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=size_handles,
        title="Job size (VRAM/job)",
        loc="upper left",
        bbox_to_anchor=(1.01, 0.86),
        borderaxespad=0,
        fontsize=8,
    )

    # ── "Ideal" annotation ────────────────────────────────────────────────
    ax.text(
        0.97,
        0.04,
        "Ideal zone \u2193\u2192",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        style="italic",
        color="#2ca02c",
        alpha=0.8,
    )

    ax.set_xlabel("Mean GPU Utilization (%)", fontsize=11)
    ax.set_ylabel("Wall-clock Time (s)", fontsize=11)
    ax.set_title(
        "GPU Utilization vs. Wall-clock Time\n"
        "Ideal: bottom-right  (high GPU util + low total time)",
        fontsize=11,
    )
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    fig.savefig(output_dir / "scatter_util_vs_time.png", dpi=150)
    plt.close(fig)
    print("  Saved: scatter_util_vs_time.png")


# ── Summary table ────────────────────────────────────────────────────────────


def print_summary(
    groups_df: pd.DataFrame, executors: list[str], experiments: list[str]
) -> None:
    df = (
        compute_speedup(groups_df)
        if "seq" in groups_df["executor"].unique()
        else groups_df.copy()
    )
    has_speedup = "speedup" in df.columns

    col_w = 14
    header = f"{'Exp':<6}" + "".join(
        f"{EXECUTOR_LABELS.get(e, e):>{col_w*3}}"
        for e in executors
        if e in df["executor"].unique()
    )
    sub_hdr = f"{'':6}" + "".join(
        f"{'T(s)':>{col_w}}{'Thr':>{col_w}}{'E(J)':>{col_w}}"
        for e in executors
        if e in df["executor"].unique()
    )
    if has_speedup:
        header += ""
        sub_hdr += ""

    sep = "─" * len(sub_hdr)
    print(f"\n{sep}")
    print("BENCHMARK SUMMARY  (T=wall-clock, Thr=samples/s, E=joules)")
    print(sep)
    print(sub_hdr)
    print(sep)

    for exp in experiments:
        row = f"{exp:<6}"
        for exc in executors:
            sub = df[(df["exp_id"] == exp) & (df["executor"] == exc)]
            if sub.empty:
                row += f"{'—':>{col_w}}{'—':>{col_w}}{'—':>{col_w}}"
            else:
                t = sub["T_group"].mean()
                thr = sub["throughput_group"].mean()
                e = sub["energy_group"].mean()
                row += f"{t:>{col_w}.1f}{thr:>{col_w}.0f}{e:>{col_w}.0f}"
        print(row)

    if has_speedup:
        print(sep)
        print(f"{'Speedup':6}", end="")
        for exc in executors:
            if exc == "seq":
                print(f"{'1.00×':>{col_w}}{'':>{col_w}}{'':>{col_w}}", end="")
            elif exc in df["executor"].unique():
                sub = df[df["executor"] == exc]
                spd = sub["speedup"].mean()
                print(f"{f'{spd:.2f}×':>{col_w}}{'':>{col_w}}{'':>{col_w}}", end="")
        print()

    print(f"{sep}\n")


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate comparison plots from benchmark results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-e",
        "--executors",
        nargs="+",
        default=["seq", "mp"],
        choices=["seq", "mp", "ray", "unifiednn"],
        metavar="EXECUTOR",
        help="Executors to include (default: seq mp). Choices: seq mp ray unifiednn",
    )
    parser.add_argument(
        "-x",
        "--experiments",
        nargs="+",
        default=None,
        metavar="EXP_ID",
        help="Experiment IDs to include (e.g. E01 E02 E03). Default: all found.",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default="runs",
        help="Directory containing master_groups.csv and master_individual.csv (default: runs)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory for plots (default: <runs-dir>/plots)",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing the summary table",
    )

    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output) if args.output else runs_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {runs_dir} ...")
    groups_df, individual_df = load_data(runs_dir)

    # Determine experiments
    all_experiments = sorted(groups_df["exp_id"].unique())
    experiments = sorted(args.experiments) if args.experiments else all_experiments

    # Validate
    unknown_exps = set(experiments) - set(all_experiments)
    if unknown_exps:
        print(f"Warning: experiments not found in data: {unknown_exps}")
        experiments = [e for e in experiments if e not in unknown_exps]

    unknown_execs = set(args.executors) - set(groups_df["executor"].unique())
    if unknown_execs:
        print(f"Warning: executors not found in data: {unknown_execs}")

    executors = args.executors  # keep requested order

    groups_f, individual_f = filter_data(
        groups_df, individual_df, executors, experiments
    )

    print(f"Executors : {executors}")
    print(f"Experiments: {experiments}")
    print(f"Groups found: {len(groups_f)}")
    print(f"Individual jobs found: {len(individual_f)}")

    if groups_f.empty:
        print("No data after filtering. Check --executors and --experiments.")
        return

    if not args.no_summary:
        print_summary(groups_f, executors, experiments)

    print(f"Generating plots → {output_dir}")
    plot_wallclock(groups_f, experiments, executors, output_dir)
    plot_energy(groups_f, experiments, executors, output_dir)
    plot_energy_efficiency(groups_f, experiments, executors, output_dir)
    plot_speedup(groups_f, experiments, executors, output_dir)
    plot_gpu_util(groups_f, individual_f, experiments, executors, output_dir)
    plot_vram(groups_f, individual_f, experiments, executors, output_dir)
    plot_accuracy_strip(runs_dir, individual_f, experiments, executors, output_dir)
    plot_scatter_util_vs_time(
        groups_f, individual_f, experiments, executors, output_dir
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
