#!/usr/bin/env python3
"""
Generate comparison plots from benchmark results.

Reads master_groups.csv and generates:
1. Speedup by experiment and executor
2. Throughput comparison
3. Energy efficiency (samples/joule)
4. GPU utilization boxplot

Usage:
    python scripts/plot_results.py [--output runs/plots]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def load_data(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load master CSVs."""
    groups_path = runs_dir / "master_groups.csv"
    individual_path = runs_dir / "master_individual.csv"
    
    if not groups_path.exists():
        raise FileNotFoundError(f"Groups CSV not found: {groups_path}")
    
    groups_df = pd.read_csv(groups_path)
    individual_df = pd.read_csv(individual_path) if individual_path.exists() else pd.DataFrame()
    
    return groups_df, individual_df


def compute_speedup(groups_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute speedup for each experiment.
    
    Speedup = T_group_seq / T_group_method
    
    Requires sequential baseline (executor='seq') for each experiment.
    """
    # Get sequential baselines (T_group for seq executor)
    seq_df = groups_df[groups_df["executor"] == "seq"].copy()
    
    if seq_df.empty:
        print("Warning: No sequential baselines found")
        return groups_df
    
    # Average T_group per experiment for seq
    seq_baseline = seq_df.groupby("exp_id")["T_group"].mean().reset_index()
    seq_baseline.columns = ["exp_id", "T_seq"]
    
    # Merge baseline with all groups
    merged = groups_df.merge(seq_baseline, on="exp_id", how="left")
    merged["speedup"] = merged["T_seq"] / merged["T_group"]
    
    return merged


def plot_speedup(df: pd.DataFrame, output_dir: Path) -> None:
    """Bar plot of speedup by experiment and executor."""
    if "speedup" not in df.columns or df["speedup"].isna().all():
        print("Skipping speedup plot: no speedup data")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    experiments = sorted(df["exp_id"].unique())
    executors = sorted(df["executor"].unique())
    
    x = np.arange(len(experiments))
    width = 0.8 / len(executors)
    
    for i, executor in enumerate(executors):
        subset = df[df["executor"] == executor]
        speedups = [subset[subset["exp_id"] == exp]["speedup"].mean() 
                    for exp in experiments]
        ax.bar(x + i * width, speedups, width, label=executor)
    
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Speedup (vs Sequential)")
    ax.set_title("Speedup by Experiment and Executor")
    ax.set_xticks(x + width * (len(executors) - 1) / 2)
    ax.set_xticklabels(experiments)
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "speedup.png", dpi=150)
    plt.close()
    print(f"  Saved: speedup.png")


def plot_throughput(df: pd.DataFrame, output_dir: Path) -> None:
    """Bar plot of throughput_group by experiment and executor."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    experiments = sorted(df["exp_id"].unique())
    executors = sorted(df["executor"].unique())
    
    x = np.arange(len(experiments))
    width = 0.8 / len(executors)
    
    for i, executor in enumerate(executors):
        subset = df[df["executor"] == executor]
        throughputs = [subset[subset["exp_id"] == exp]["throughput_group"].mean() 
                       for exp in experiments]
        ax.bar(x + i * width, throughputs, width, label=executor)
    
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Throughput (samples/s)")
    ax.set_title("Group Throughput by Experiment and Executor")
    ax.set_xticks(x + width * (len(executors) - 1) / 2)
    ax.set_xticklabels(experiments)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "throughput.png", dpi=150)
    plt.close()
    print(f"  Saved: throughput.png")


def plot_energy_efficiency(df: pd.DataFrame, output_dir: Path) -> None:
    """Bar plot of energy efficiency (samples/joule) by experiment and executor."""
    # Compute samples per joule
    df = df.copy()
    df["samples_per_j"] = df["total_samples"] / df["energy_group"]
    df = df.replace([np.inf, -np.inf], np.nan)
    
    if df["samples_per_j"].isna().all():
        print("Skipping energy efficiency plot: no energy data")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    experiments = sorted(df["exp_id"].unique())
    executors = sorted(df["executor"].unique())
    
    x = np.arange(len(experiments))
    width = 0.8 / len(executors)
    
    for i, executor in enumerate(executors):
        subset = df[df["executor"] == executor]
        efficiency = [subset[subset["exp_id"] == exp]["samples_per_j"].mean() 
                      for exp in experiments]
        ax.bar(x + i * width, efficiency, width, label=executor)
    
    ax.set_xlabel("Experiment")
    ax.set_ylabel("Energy Efficiency (samples/J)")
    ax.set_title("Energy Efficiency by Experiment and Executor")
    ax.set_xticks(x + width * (len(executors) - 1) / 2)
    ax.set_xticklabels(experiments)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_dir / "energy_efficiency.png", dpi=150)
    plt.close()
    print(f"  Saved: energy_efficiency.png")


def plot_gpu_utilization(individual_df: pd.DataFrame, output_dir: Path) -> None:
    """Boxplot of GPU utilization by executor."""
    if individual_df.empty or "gpu_util_mean" not in individual_df.columns:
        print("Skipping GPU utilization plot: no individual data")
        return
    
    if individual_df["gpu_util_mean"].isna().all():
        print("Skipping GPU utilization plot: no GPU util data")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    executors = sorted(individual_df["executor"].unique())
    data = [individual_df[individual_df["executor"] == e]["gpu_util_mean"].dropna() 
            for e in executors]
    
    ax.boxplot(data, labels=executors)
    ax.set_xlabel("Executor")
    ax.set_ylabel("GPU Utilization (%)")
    ax.set_title("GPU Utilization Distribution by Executor")
    
    plt.tight_layout()
    plt.savefig(output_dir / "gpu_utilization.png", dpi=150)
    plt.close()
    print(f"  Saved: gpu_utilization.png")


def main():
    parser = argparse.ArgumentParser(description="Generate benchmark comparison plots")
    parser.add_argument("--runs-dir", type=str, default="runs", help="Directory with master CSVs")
    parser.add_argument("--output", type=str, default=None, help="Output directory (default: runs/plots)")
    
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
    
    # Compute speedup
    groups_df = compute_speedup(groups_df)
    
    print(f"\nGenerating plots in {output_dir}")
    plot_speedup(groups_df, output_dir)
    plot_throughput(groups_df, output_dir)
    plot_energy_efficiency(groups_df, output_dir)
    plot_gpu_utilization(individual_df, output_dir)
    
    print("\nDone!")


if __name__ == "__main__":
    main()
