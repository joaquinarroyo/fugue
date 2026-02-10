#!/usr/bin/env python3
"""
Generate comparison plots from benchmark results.

Reads master_groups.csv and master_individual.csv and generates:
1. Speedup by experiment and approach (seq / mp / mp+MPS)
2. Group throughput comparison
3. Energy efficiency (samples/joule)
4. Wall-clock time comparison
5. GPU utilization comparison
6. VRAM peak comparison
7. Individual throughput comparison

Usage:
    python scripts/plot_results.py [--output runs/plots]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ── Consistent approach label ────────────────────────────────────────
def _approach_label(row) -> str:
    """Return a human-readable label: seq / mp."""
    return row.get("executor", "seq")


APPROACH_ORDER = ["seq", "mp"]
APPROACH_COLORS = {"seq": "#4C72B0", "mp": "#55A868"}


# ── Data loading ─────────────────────────────────────────────────────
def load_data(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load master CSVs and add 'approach' column."""
    groups_path = runs_dir / "master_groups.csv"
    individual_path = runs_dir / "master_individual.csv"

    if not groups_path.exists():
        raise FileNotFoundError(f"Groups CSV not found: {groups_path}")

    groups_df = pd.read_csv(groups_path)
    individual_df = (
        pd.read_csv(individual_path) if individual_path.exists() else pd.DataFrame()
    )

    groups_df["approach"] = groups_df.apply(_approach_label, axis=1)
    if not individual_df.empty:
        individual_df["approach"] = individual_df.apply(_approach_label, axis=1)

    return groups_df, individual_df


# ── Derived metrics ──────────────────────────────────────────────────
def compute_speedup(df: pd.DataFrame) -> pd.DataFrame:
    """Speedup = T_seq / T_approach  (per experiment)."""
    seq = df[df["approach"] == "seq"].groupby("exp_id")["T_group"].mean()
    seq.name = "T_seq"
    merged = df.merge(seq, on="exp_id", how="left")
    merged["speedup"] = merged["T_seq"] / merged["T_group"]
    return merged


# ── Generic grouped-bar helper ───────────────────────────────────────
def _grouped_bar(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    fname: str,
    output_dir: Path,
    hline: float | None = None,
    fmt: str = ".1f",
):
    """Draw a grouped bar chart with one bar per approach per experiment."""
    experiments = sorted(df["exp_id"].unique())
    approaches = [a for a in APPROACH_ORDER if a in df["approach"].unique()]

    x = np.arange(len(experiments))
    width = 0.8 / max(len(approaches), 1)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, appr in enumerate(approaches):
        sub = df[df["approach"] == appr]
        vals = [sub[sub["exp_id"] == exp][metric].mean() for exp in experiments]
        bars = ax.bar(
            x + i * width,
            vals,
            width,
            label=appr,
            color=APPROACH_COLORS.get(appr),
        )
        # value labels
        for bar, v in zip(bars, vals):
            if pd.notna(v) and v != 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{v:{fmt}}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    if hline is not None:
        ax.axhline(y=hline, color="gray", linestyle="--", alpha=0.5)

    ax.set_xlabel("Experiment")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x + width * (len(approaches) - 1) / 2)
    ax.set_xticklabels(experiments)
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / fname, dpi=150)
    plt.close()
    print(f"  Saved: {fname}")


# ── Individual plots ─────────────────────────────────────────────────


def plot_speedup(df: pd.DataFrame, output_dir: Path) -> None:
    if "speedup" not in df.columns:
        return
    _grouped_bar(
        df,
        "speedup",
        "Speedup (vs Sequential)",
        "Speedup por Experimento",
        "speedup.png",
        output_dir,
        hline=1.0,
        fmt=".2f",
    )


def plot_throughput(df: pd.DataFrame, output_dir: Path) -> None:
    _grouped_bar(
        df,
        "throughput_group",
        "Throughput (samples/s)",
        "Throughput de Grupo por Experimento",
        "throughput.png",
        output_dir,
    )


def plot_wallclock(df: pd.DataFrame, output_dir: Path) -> None:
    _grouped_bar(
        df,
        "T_group",
        "Tiempo (s)",
        "Tiempo Total (wall-clock) por Experimento",
        "wallclock.png",
        output_dir,
    )


def plot_energy(df: pd.DataFrame, output_dir: Path) -> None:
    _grouped_bar(
        df,
        "energy_group",
        "Energía (J)",
        "Consumo Energético por Experimento",
        "energy.png",
        output_dir,
    )


def plot_energy_efficiency(df: pd.DataFrame, output_dir: Path) -> None:
    df = df.copy()
    df["samples_per_j"] = df["total_samples"] / df["energy_group"]
    df = df.replace([np.inf, -np.inf], np.nan)
    _grouped_bar(
        df,
        "samples_per_j",
        "Eficiencia (samples/J)",
        "Eficiencia Energética por Experimento",
        "energy_efficiency.png",
        output_dir,
        fmt=".2f",
    )


def plot_gpu_utilization(ind_df: pd.DataFrame, output_dir: Path) -> None:
    """Boxplot of GPU utilisation by approach, faceted per experiment."""
    if ind_df.empty or "gpu_util_mean" not in ind_df.columns:
        print("Skipping GPU utilization plot: no data")
        return

    experiments = sorted(ind_df["exp_id"].unique())
    approaches = [a for a in APPROACH_ORDER if a in ind_df["approach"].unique()]

    fig, axes = plt.subplots(
        1, len(experiments), figsize=(3 * len(experiments), 5), sharey=True
    )
    if len(experiments) == 1:
        axes = [axes]

    for ax, exp in zip(axes, experiments):
        data, labels, colors = [], [], []
        for appr in approaches:
            vals = ind_df[(ind_df["exp_id"] == exp) & (ind_df["approach"] == appr)][
                "gpu_util_mean"
            ].dropna()
            if len(vals):
                data.append(vals.values)
                labels.append(appr)
                colors.append(APPROACH_COLORS[appr])
        if data:
            bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6)
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.7)
        ax.set_title(exp, fontsize=9)
        ax.tick_params(axis="x", labelsize=7)

    axes[0].set_ylabel("GPU Utilización (%)")
    fig.suptitle("Utilización de GPU por Experimento y Enfoque", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_dir / "gpu_utilization.png", dpi=150)
    plt.close()
    print("  Saved: gpu_utilization.png")


def plot_vram_peak(ind_df: pd.DataFrame, output_dir: Path) -> None:
    """Bar chart of mean peak VRAM per experiment and approach."""
    if ind_df.empty or "vram_peak_mb" not in ind_df.columns:
        print("Skipping VRAM peak plot: no data")
        return

    agg = ind_df.groupby(["exp_id", "approach"])["vram_peak_mb"].mean().reset_index()
    _grouped_bar(
        agg,
        "vram_peak_mb",
        "VRAM Pico (MB)",
        "Uso Pico de VRAM por Experimento",
        "vram_peak.png",
        output_dir,
        fmt=".0f",
    )


def plot_individual_throughput(ind_df: pd.DataFrame, output_dir: Path) -> None:
    """Bar chart of mean per-job throughput by experiment and approach."""
    if ind_df.empty or "throughput_sps" not in ind_df.columns:
        return
    agg = ind_df.groupby(["exp_id", "approach"])["throughput_sps"].mean().reset_index()
    _grouped_bar(
        agg,
        "throughput_sps",
        "Throughput Individual (samples/s)",
        "Throughput por Job Individual",
        "individual_throughput.png",
        output_dir,
    )


# ── Summary table ────────────────────────────────────────────────────
def print_summary_table(df: pd.DataFrame) -> None:
    """Pretty-print a comparison table to stdout."""
    experiments = sorted(df["exp_id"].unique())
    approaches = [a for a in APPROACH_ORDER if a in df["approach"].unique()]

    hdr = f"{'Exp':<6}" + "".join(
        f"{'T('+a+')':>12}{'Spd':>7}{'Thr':>10}{'E(J)':>10}" for a in approaches
    )
    print("\n" + "=" * len(hdr))
    print("RESUMEN COMPARATIVO  (T=seg, Spd=speedup, Thr=samples/s, E=joules)")
    print("=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    for exp in experiments:
        row = f"{exp:<6}"
        for appr in approaches:
            sub = df[(df["exp_id"] == exp) & (df["approach"] == appr)]
            if sub.empty:
                row += f"{'—':>12}{'—':>7}{'—':>10}{'—':>10}"
            else:
                t = sub["T_group"].mean()
                s = sub["speedup"].mean() if "speedup" in sub.columns else float("nan")
                thr = sub["throughput_group"].mean()
                e = sub["energy_group"].mean()
                row += f"{t:>12.1f}{s:>7.2f}{thr:>10.0f}{e:>10.0f}"
        print(row)

    print("=" * len(hdr) + "\n")


# ── Main ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Generate benchmark comparison plots")
    parser.add_argument(
        "--runs-dir", type=str, default="runs", help="Directory with master CSVs"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (default: runs/plots)",
    )

    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    output_dir = Path(args.output) if args.output else runs_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {runs_dir}")
    groups_df, individual_df = load_data(runs_dir)

    if groups_df.empty:
        print("No data to plot")
        return

    print(f"Found {len(groups_df)} groups, {len(individual_df)} individual runs")

    groups_df = compute_speedup(groups_df)

    print_summary_table(groups_df)

    print(f"Generating plots in {output_dir}")
    plot_speedup(groups_df, output_dir)
    plot_throughput(groups_df, output_dir)
    plot_wallclock(groups_df, output_dir)
    plot_energy(groups_df, output_dir)
    plot_energy_efficiency(groups_df, output_dir)
    plot_gpu_utilization(individual_df, output_dir)
    plot_vram_peak(individual_df, output_dir)
    plot_individual_throughput(individual_df, output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
