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
  - unified_model: groups CSV

Usage:
    fugue plotter --executors seq mp --experiments E01 E02 E03
    fugue plotter -e seq mp ray -x E01 E03 E05 E07
    fugue plotter --group-by executor compile
    fugue plotter -e ray --group-by executor scheduler
    fugue plotter --filter compile=True
    fugue plotter --filter scheduler=asha --group-by executor scheduler
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullFormatter

from fugue.core.executors import (
    baseline_slug,
    executor_colors,
    executor_labels,
    executor_slugs,
    group_metric_slugs,
    scheduled_slugs,
)
from fugue.helpers import paths

matplotlib.use("Agg")

# ── Visual config ────────────────────────────────────────────────────────────

# Colour, label and baseline all come from the executor registry, so an
# executor registered by a plugin draws itself without editing this file. The
# import is cheap on purpose: core.executors.registry pulls no torch.
EXECUTOR_COLORS = executor_colors()
EXECUTOR_LABELS = executor_labels()

# Executors whose GPU util comes from the groups CSV (group-level device
# monitor) rather than from per-job sampling.
_GROUP_GPU_EXECUTORS = group_metric_slugs()

#: The executor every speedup is measured against.
BASELINE = baseline_slug()


# Workload modes that share a comparison. Ensemble and CV differ in what the
# jobs are, not in how they are compared: same executors, same metrics, one
# figure. HPO gets its own because Ray's schedulers only exist there.
BASE_MODES = ("ensemble", "cv", "multi_model")
HPO_MODES = ("hpo",)


def experiments_for_modes(groups_df: pd.DataFrame, modes: Sequence[str]) -> list[str]:
    """Experiment ids present in the results whose workload mode is in ``modes``.

    Derived rather than listed: a hardcoded ``["E01", …, "E11"]`` is a claim
    about one registry, and it goes stale the moment somebody adds an
    experiment of their own — silently, by leaving it out of every figure.
    """
    if groups_df.empty or "mode" not in groups_df.columns:
        return []
    rows = groups_df[groups_df["mode"].isin(modes)]
    return sorted(rows["exp_id"].dropna().unique())


# ── Data loading ─────────────────────────────────────────────────────────────


def extract_gpu_name(df: pd.DataFrame) -> str | None:
    """Return the most common non-empty gpu_name in df, or None."""
    if "gpu_name" not in df.columns:
        return None
    vals = df["gpu_name"].dropna()
    vals = vals[vals != ""]
    if vals.empty:
        return None
    return str(vals.mode().iloc[0])


def filter_by_gpu(df: pd.DataFrame, gpu_filter: str | None) -> pd.DataFrame:
    """Return df filtered to gpu_name == gpu_filter, or df unchanged if filter is None.

    Raises when a filter is asked for and the column is absent. It used to
    return the whole frame in that case, so ``--gpu "Tesla T4"`` quietly mixed
    T4 runs with L4 ones.
    """
    if gpu_filter is None:
        return df
    if "gpu_name" not in df.columns:
        raise ValueError(
            f"Asked to filter by GPU ({gpu_filter!r}) but the data has no "
            "'gpu_name' column."
        )
    out = df[df["gpu_name"] == gpu_filter].copy()
    if out.empty:
        disponibles = sorted(df["gpu_name"].dropna().unique())
        raise ValueError(
            f"Ninguna fila con gpu_name == {gpu_filter!r}. Disponibles: {disponibles}"
        )
    return out


def resolve_gpu_filter(
    groups_df: pd.DataFrame,
    requested: str | None,
    subset: pd.Series | None = None,
    label: str = "",
) -> str | None:
    """Turn a ``--gpu`` argument into a concrete GPU name.

    ``""`` or None disables filtering. ``"auto"`` picks the GPU that most of
    the relevant rows ran on. Anything else is used verbatim.

    WHY ``auto`` IS THE DEFAULT.  Wall-clock is not comparable across different
    GPUs, so a comparison does need to pin one — but *which* card a study ran
    on is a property of the data, not of the framework.  The defaults used to
    be the literal strings "Tesla T4" and "NVIDIA L4", which made every figure
    script silently specific to this project's two rented machines.
    """
    if not requested:
        return None
    if requested != "auto":
        return requested
    if "gpu_name" not in groups_df.columns:
        # A CSV written before the column existed. Filtering is impossible, but
        # so is a meaningful error at this point — leave it unfiltered and let
        # the caller decide, rather than dying with a KeyError.
        return None
    rows = groups_df if subset is None else groups_df[subset]
    counts = rows["gpu_name"].value_counts()
    if counts.empty:
        return None
    choice = str(counts.index[0])
    if len(counts) > 1:
        print(
            f"[plotter] {label or 'gpu filter'}: auto -> {choice!r} "
            f"(rows per GPU: {counts.to_dict()})"
        )
    return choice


def slice_by_compile(
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    experiments: list[str],
    compile_: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter to one (experiment-set, compile) view with seq fallback for compile=True."""
    gdf = groups_raw[groups_raw["exp_id"].isin(experiments)].copy()
    idf = (
        individual_raw[individual_raw["exp_id"].isin(experiments)].copy()
        if not individual_raw.empty
        else individual_raw
    )
    matching_mask = gdf["compile"] == compile_
    if compile_:
        seq = gdf[gdf["executor"] == BASELINE]
        seq_with_compile = set(seq[seq["compile"]]["exp_id"].unique())
        seq_fallback_mask = (
            (gdf["executor"] == BASELINE)
            & ~gdf["compile"]
            & (~gdf["exp_id"].isin(seq_with_compile))
        )
        gdf = gdf[matching_mask | seq_fallback_mask]
    else:
        gdf = gdf[matching_mask]
    if not idf.empty and "compile" in idf.columns:
        i_match = idf["compile"] == compile_
        if compile_:
            iseq = idf[idf["executor"] == BASELINE]
            iseq_with_compile = set(iseq[iseq["compile"]]["exp_id"].unique())
            i_fallback = (
                (idf["executor"] == BASELINE)
                & ~idf["compile"]
                & (~idf["exp_id"].isin(iseq_with_compile))
            )
            idf = idf[i_match | i_fallback]
        else:
            idf = idf[i_match]
    return gdf, idf


def load_data(runs_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and return (groups_df, individual_df)."""
    groups_path = runs_dir / "master_groups.csv"
    individual_path = runs_dir / "master_individual.csv"

    if not groups_path.exists():
        raise FileNotFoundError(f"Not found: {groups_path}")

    groups_df = pd.read_csv(groups_path)
    # ``gpu_name`` is a column of the results file. It used to be reconstructed
    # by walking per-run group_summary.json files, and rows that resolved to
    # nothing were filled in as "Tesla T4" — true of this project's campaign,
    # silently wrong for anyone else's. Unresolved rows are now left as NaN and
    # reported.
    if "gpu_name" not in groups_df.columns:
        groups_df["gpu_name"] = pd.NA
    unresolved = int(groups_df["gpu_name"].isna().sum())
    if unresolved:
        print(
            f"[plotter] {unresolved}/{len(groups_df)} group rows have no gpu_name "
            f"(missing from the CSV and from group_summary.json). They will be "
            f"dropped by any --gpu filter."
        )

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


# ── Series-key helpers ───────────────────────────────────────────────────────


def _parse_filters(filter_args: list[str]) -> dict[str, object]:
    """
    Parse a list of ``"KEY=VALUE"`` strings into a dict, coercing values:
      ``"True"``/``"False"`` → bool, then int, then float, else str.
    """
    result: dict[str, object] = {}
    for item in filter_args:
        if "=" not in item:
            print(f"  Warning: ignoring malformed filter {item!r} (expected KEY=VALUE)")
            continue
        key, raw = item.split("=", 1)
        if raw == "True":
            val: object = True
        elif raw == "False":
            val = False
        else:
            try:
                val = int(raw)
            except ValueError:
                try:
                    val = float(raw)
                except ValueError:
                    val = raw
        result[key.strip()] = val
    return result


def apply_col_filters(df: pd.DataFrame, filters: dict[str, object]) -> pd.DataFrame:
    """Keep only rows where every (col, val) in *filters* matches."""
    for col, val in filters.items():
        if col not in df.columns:
            print(f"  Warning: filter column {col!r} not found — skipping")
            continue
        df = df[df[col] == val]
    return df


def apply_exclude_filters(df: pd.DataFrame, filters: dict[str, object]) -> pd.DataFrame:
    """Drop rows where any (col, val) in *filters* matches (complement of apply_col_filters)."""
    mask = pd.Series(False, index=df.index)
    for col, val in filters.items():
        if col not in df.columns:
            print(f"  Warning: exclude column {col!r} not found — skipping")
            continue
        mask |= df[col] == val
    return df[~mask]


def add_series_key(df: pd.DataFrame, group_by: list[str]) -> pd.DataFrame:
    """
    Return a copy of *df* with a ``series_key`` column that serves as the
    plot-series identifier.

    - ``group_by == ["executor"]``  →  series_key = executor label (e.g. "Ray")
    - ``group_by`` includes "executor" + extras  →
          ``"Ray (compile=True, scheduler=asha)"``
    - ``group_by`` has no "executor"  →
          ``"compile=True"`` / ``"compile=True, scheduler=asha"`` etc.
    """
    df = df.copy()
    has_executor = "executor" in group_by
    extras = [c for c in group_by if c != "executor"]

    if not extras:
        # Default mode: series_key == executor label
        df["series_key"] = df["executor"].map(lambda e: EXECUTOR_LABELS.get(e, e))
    elif has_executor:

        def _label(row: pd.Series) -> str:
            base = EXECUTOR_LABELS.get(row["executor"], row["executor"])
            parts = [
                str(row[c])
                for c in extras
                if not (
                    pd.isna(row[c])
                    if not isinstance(row[c], str)
                    else row[c] in ("", "nan", "None")
                )
            ]
            return f"{base} ({', '.join(parts)})" if parts else base

        df["series_key"] = df.apply(_label, axis=1)
    else:

        def _label_no_exec(row: pd.Series) -> str:
            parts = [
                str(row[c])
                for c in group_by
                if not (
                    pd.isna(row[c])
                    if not isinstance(row[c], str)
                    else row[c] in ("", "nan", "None")
                )
            ]
            return ", ".join(parts) if parts else "(all)"

        df["series_key"] = df.apply(_label_no_exec, axis=1)

    return df


def make_series_palette(series_keys: list[str], group_by: list[str]) -> dict[str, str]:
    """
    Return a colour mapping for each series key.

    - Default mode (``group_by == ["executor"]``): use ``EXECUTOR_COLORS`` via
      reverse-lookup of the label back to the executor token.
    - Compound mode: cycle through ``tab10``.
    """
    if group_by == ["executor"]:
        label_to_color = {
            EXECUTOR_LABELS.get(e, e): c for e, c in EXECUTOR_COLORS.items()
        }
        return {sk: label_to_color.get(sk, "#999999") for sk in series_keys}

    cmap = matplotlib.colormaps["tab10"]
    return {
        sk: matplotlib.colors.to_hex(cmap(i % 10)) for i, sk in enumerate(series_keys)
    }


def series_order(
    groups_df: pd.DataFrame,
    requested_executors: list[str],
    group_by: list[str],
) -> list[str]:
    """
    Return the ordered list of unique series keys present in *groups_df*,
    sorted first by the position of their executor in *requested_executors*,
    then alphabetically by the full key string.
    """
    if "series_key" not in groups_df.columns:
        return []

    exec_rank = {e: i for i, e in enumerate(requested_executors)}

    def _sort_key(sk: str) -> tuple[int, str]:
        # Find which executor this series belongs to (executor col is still present)
        sub = groups_df[groups_df["series_key"] == sk]
        if sub.empty or "executor" not in sub.columns:
            return (999, sk)
        exec_val = sub["executor"].iloc[0]
        return (exec_rank.get(exec_val, 999), sk)

    unique_keys = sorted(groups_df["series_key"].dropna().unique(), key=_sort_key)
    return unique_keys


# ── GPU util: unified view ───────────────────────────────────────────────────


def build_gpu_util_df(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    executors: list[str],
) -> pd.DataFrame:
    """
    Return a DataFrame with columns [exp_id, series_key, gpu_util_mean, gpu_util_max]
    aggregated at group level, using the right source per executor:

      - seq (and any executor NOT in _GROUP_GPU_EXECUTORS):
            individual CSV → mean of per-job gpu_util_mean, weighted by total_time_s.
            Peak = mean of per-job gpu_util_max.
      - mp / ray / unified_model:
            groups CSV → gpu_util_mean / gpu_util_max already at device level.

    Groups by ``series_key`` when present, falls back to ``executor``.
    """
    series_col = "series_key" if "series_key" in groups_df.columns else "executor"
    ind_series_col = (
        "series_key"
        if not individual_df.empty and "series_key" in individual_df.columns
        else "executor"
    )
    rows: list[pd.DataFrame] = []

    # --- executors that use individual-level GPU monitoring (seq) ---
    ind_executors = [e for e in executors if e not in _GROUP_GPU_EXECUTORS]
    if ind_executors and not individual_df.empty:
        ind_sub = individual_df[individual_df["executor"].isin(ind_executors)].copy()
        if (
            "gpu_util_mean" in ind_sub.columns
            and ind_sub["gpu_util_mean"].notna().any()
        ):
            # Time-weighted mean of gpu_util_mean per (exp_id, series_key)
            ind_sub["w"] = ind_sub["total_time_s"].fillna(1.0)
            ind_sub["weighted_util"] = ind_sub["gpu_util_mean"] * ind_sub["w"]
            agg = (
                ind_sub.groupby(["exp_id", ind_series_col])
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
                .rename(columns={ind_series_col: "series_key"})
            )
            rows.append(agg)

    # --- executors that use group-level GPU monitoring ---
    grp_executors = [e for e in executors if e in _GROUP_GPU_EXECUTORS]
    if grp_executors:
        grp_sub = groups_df[
            groups_df["executor"].isin(grp_executors)
            & groups_df[["gpu_util_mean", "gpu_util_max"]].notna().any(axis=1)
        ][["exp_id", series_col, "gpu_util_mean", "gpu_util_max"]].copy()
        if not grp_sub.empty:
            grp_agg = (
                grp_sub.groupby(["exp_id", series_col])[
                    ["gpu_util_mean", "gpu_util_max"]
                ]
                .mean()
                .reset_index()
                .rename(columns={series_col: "series_key"})
            )
            rows.append(grp_agg)

    if not rows:
        return pd.DataFrame(
            columns=["exp_id", "series_key", "gpu_util_mean", "gpu_util_max"]
        )

    return pd.concat(rows, ignore_index=True)


def build_vram_df(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    executors: list[str],
) -> pd.DataFrame:
    """
    Return DataFrame with [exp_id, series_key, vram_peak_mb]:
      - seq : max vram_peak_mb across individual jobs in the group.
      - mp/ray/unified_model: vram_peak_mb from groups CSV (device-wide peak).

    Groups by ``series_key`` when present, falls back to ``executor``.
    """
    series_col = "series_key" if "series_key" in groups_df.columns else "executor"
    ind_series_col = (
        "series_key"
        if not individual_df.empty and "series_key" in individual_df.columns
        else "executor"
    )
    rows: list[pd.DataFrame] = []

    ind_executors = [e for e in executors if e not in _GROUP_GPU_EXECUTORS]
    if ind_executors and not individual_df.empty:
        ind_sub = individual_df[individual_df["executor"].isin(ind_executors)].copy()
        if "vram_peak_mb" in ind_sub.columns and ind_sub["vram_peak_mb"].notna().any():
            agg = (
                ind_sub.groupby(["exp_id", ind_series_col])["vram_peak_mb"]
                .max()
                .reset_index()
                .rename(columns={ind_series_col: "series_key"})
            )
            rows.append(agg)

    grp_executors = [e for e in executors if e in _GROUP_GPU_EXECUTORS]
    if grp_executors:
        grp_sub = groups_df[
            groups_df["executor"].isin(grp_executors)
            & groups_df["vram_peak_mb"].notna()
        ][["exp_id", series_col, "vram_peak_mb"]].copy()
        if not grp_sub.empty:
            agg = (
                grp_sub.groupby(["exp_id", series_col])["vram_peak_mb"]
                .mean()
                .reset_index()
                .rename(columns={series_col: "series_key"})
            )
            rows.append(agg)

    if not rows:
        return pd.DataFrame(columns=["exp_id", "series_key", "vram_peak_mb"])
    return pd.concat(rows, ignore_index=True)


# ── Groups-level aggregation (mean + std across multiple runs) ───────────────


def agg_groups(groups_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """
    Return DataFrame with [exp_id, series_key, mean, std] for a groups metric.
    Multiple runs of the same (exp_id, series_key) are averaged.
    Uses ``series_key`` when present, falls back to ``executor``.
    """
    series_col = "series_key" if "series_key" in groups_df.columns else "executor"
    return (
        groups_df.groupby(["exp_id", series_col])[metric]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )


def compute_speedup(groups_df: pd.DataFrame) -> pd.DataFrame:
    """Add 'speedup' column relative to seq baseline (per exp_id).
    Returns df unchanged (without 'speedup') if no seq rows are present.
    """
    if BASELINE not in groups_df["executor"].unique():
        return groups_df.copy()
    df = groups_df.copy()
    seq_T = (
        df[df["executor"] == BASELINE]
        .groupby("exp_id")["T_group"]
        .mean()
        .rename("T_seq")
    )
    df = df.merge(seq_T, on="exp_id", how="left")
    df["speedup"] = df["T_seq"] / df["T_group"]
    return df


# ── Plotting helpers ─────────────────────────────────────────────────────────


def _bar_plot(
    ax: plt.Axes,
    df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    metric_mean: str,
    metric_std: str | None = None,
    fmt: str = ".1f",
    show_labels: bool = True,
    log_scale: bool = False,
) -> None:
    """Draw a grouped-bar chart on *ax*.

    *df* must have a ``series_key`` column identifying each plot series.
    """
    series_col = "series_key" if "series_key" in df.columns else "executor"
    present = [sk for sk in series_keys if sk in df[series_col].unique()]
    n = len(present)
    x = np.arange(len(experiments))
    width = 0.75 / max(n, 1)

    if log_scale:
        ax.set_yscale("log")

    all_tops: list[float] = []

    for i, sk in enumerate(present):
        sub = df[df[series_col] == sk].set_index("exp_id")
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

        bar_vals = [
            v if (not pd.isna(v) and v > 0) else (1e-3 if log_scale else 0)
            for v in vals
        ]
        bars = ax.bar(
            x + i * width,
            bar_vals,
            width,
            label=sk,
            color=series_colors.get(sk, "#999999"),
            yerr=errs_clean if errs_clean else None,
            capsize=3,
            error_kw={"elinewidth": 1, "alpha": 0.7},
        )

        for bar, v, e in zip(
            bars, vals, errs_clean if errs_clean else [0.0] * len(vals)
        ):
            top = bar.get_height() + (e or 0)
            if not pd.isna(v) and v > 0:
                all_tops.append(top)

        if show_labels:
            for bar, v in zip(bars, vals):
                if not pd.isna(v) and v > 0:
                    h = bar.get_height()
                    y_pos = h * 1.04 if log_scale else h * 1.01
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        y_pos,
                        f"{v:{fmt}}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=45,
                        clip_on=False,
                    )

    # Expand ylim so error bars and labels don't clip
    if all_tops:
        y_max = max(all_tops)
        if log_scale:
            ax.set_ylim(top=y_max * 3)
        else:
            ax.set_ylim(top=y_max * 1.25)

    ax.set_xticks(x + width * (n - 1) / 2)
    ax.set_xticklabels(experiments, fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def _save(
    fig: plt.Figure,
    output_dir: Path,
    fname: str,
    gpu_name: str | None = None,  # kept for call-site compat; unused
    tight_rect: tuple[float, float, float, float] | None = None,
) -> None:
    fig.tight_layout(rect=tight_rect)
    fig.savefig(output_dir / fname, dpi=150)
    plt.close(fig)
    print(f"  Saved: {fname}")


# ── Individual plot functions ────────────────────────────────────────────────


def plot_wallclock(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    agg = agg_groups(groups_df, "T_group")
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax,
        agg,
        experiments,
        series_keys,
        series_colors,
        "mean",
        "std",
        fmt=".1f",
        log_scale=True,
    )
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("wallclock_ylabel"))
    ax.set_title(pt("wallclock_title"))
    _save(fig, output_dir, "wallclock.png", gpu_name=gpu_name)


def plot_throughput(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    agg = agg_groups(groups_df, "throughput_group")
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax,
        agg,
        experiments,
        series_keys,
        series_colors,
        "mean",
        "std",
        fmt=".0f",
        log_scale=True,
    )
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("throughput_ylabel"))
    ax.set_title(pt("throughput_title"))
    _save(fig, output_dir, "throughput.png", gpu_name=gpu_name)


def plot_energy(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    agg = agg_groups(groups_df, "energy_group")
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax,
        agg,
        experiments,
        series_keys,
        series_colors,
        "mean",
        "std",
        fmt=".0f",
        log_scale=True,
    )
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("energy_ylabel"))
    ax.set_title(pt("energy_title"))
    _save(fig, output_dir, "energy.png", gpu_name=gpu_name)


def plot_energy_efficiency(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    df = groups_df.copy()
    df["samples_per_j"] = df["total_samples"] / df["energy_group"].replace(0, np.nan)
    series_col = "series_key" if "series_key" in df.columns else "executor"
    agg = (
        df.groupby(["exp_id", series_col])["samples_per_j"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax,
        agg,
        experiments,
        series_keys,
        series_colors,
        "mean",
        "std",
        fmt=".1f",
        log_scale=True,
    )
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("energy_eff_ylabel"))
    ax.set_title(pt("energy_eff_title"))
    _save(fig, output_dir, "energy_efficiency.png", gpu_name=gpu_name)


def plot_speedup(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    if BASELINE not in groups_df["executor"].unique():
        print("  Skipping speedup plot: no seq baseline in data")
        return
    df = compute_speedup(groups_df)
    if "speedup" not in df.columns:
        print("  Skipping speedup plot: speedup could not be computed")
        return
    series_col = "series_key" if "series_key" in df.columns else "executor"
    # The bar is the ratio of means (mean T_seq / mean T_group), same as the
    # tables. Averaging each run's ratio gives a different number as soon as
    # there is spread -- 2.46x against the table's 2.43x on E05 -- and biases
    # upwards by Jensen's inequality. The deviation is computed over the
    # per-run ratios: it describes the variability observed across repeats.
    agg = (
        df.groupby(["exp_id", series_col])
        .agg(
            T_group_mean=("T_group", "mean"),
            T_seq_mean=("T_seq", "mean"),
            std=("speedup", "std"),
        )
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )
    agg["mean"] = agg["T_seq_mean"] / agg["T_group_mean"]
    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax, agg, experiments, series_keys, series_colors, "mean", "std", fmt=".2f"
    )
    from fugue.figs.i18n import pt

    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.6)
    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("speedup_ylabel"))
    ax.set_title(pt("speedup_title"))
    ax.legend(fontsize=8)
    _save(fig, output_dir, "speedup.png", gpu_name=gpu_name)


def plot_ratio(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    ratio_base_executor: str,
    output_dir: Path,
) -> None:
    """
    Bar plot of T_base / T_other per experiment, matched by compile value when available.

    Ratio > 1 means the other executor is faster than the base.
    The base executor rows are identified by ``executor == ratio_base_executor``.
    """
    df = groups_df.copy()
    series_col = "series_key" if "series_key" in df.columns else "executor"

    join_cols = ["exp_id"]
    if "compile" in df.columns:
        join_cols.append("compile")

    base_df = (
        df[df["executor"] == ratio_base_executor]
        .groupby(join_cols)["T_group"]
        .mean()
        .reset_index()
        .rename(columns={"T_group": "T_base"})
    )
    if base_df.empty:
        print(
            f"  Skipping ratio plot: no data for base executor '{ratio_base_executor}'"
        )
        return

    other_df = df[df["executor"] != ratio_base_executor].copy()
    other_df = other_df.merge(base_df, on=join_cols, how="left")
    other_df["ratio"] = other_df["T_base"] / other_df["T_group"]

    agg = (
        other_df.groupby(["exp_id", series_col])["ratio"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )

    other_series = [sk for sk in series_keys if sk in agg["series_key"].unique()]
    if not other_series:
        print("  Skipping ratio plot: no other series found")
        return

    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax, agg, experiments, other_series, series_colors, "mean", "std", fmt=".2f"
    )
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.6, linewidth=1.0)
    base_label = EXECUTOR_LABELS.get(ratio_base_executor, ratio_base_executor)
    ax.set_xlabel("Experiment")
    ax.set_ylabel(f"T_{ratio_base_executor} / T_other   (>1 → other is faster)")
    ax.set_title(
        f"Relative Speed vs {base_label}\n"
        f"Ratio > 1 → other executor is faster than {base_label}"
    )
    ax.legend(fontsize=8)
    _save(fig, output_dir, f"ratio_vs_{ratio_base_executor}.png")


def plot_gpu_util(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    executors: list[str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    gpu_df = build_gpu_util_df(groups_df, individual_df, executors)
    if gpu_df.empty or gpu_df["gpu_util_mean"].isna().all():
        print("  Skipping GPU util plot: no data")
        return

    series_col = "series_key" if "series_key" in gpu_df.columns else "executor"
    agg = (
        gpu_df.groupby(["exp_id", series_col])["gpu_util_mean"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )

    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax, agg, experiments, series_keys, series_colors, "mean", "std", fmt=".1f"
    )
    ax.set_ylim(0, 105)
    ax.axhline(y=100, color="red", linestyle=":", alpha=0.4, linewidth=1)
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("gpu_util_ylabel"))
    ax.set_title(pt("gpu_util_title"))
    _save(fig, output_dir, "gpu_util.png", gpu_name=gpu_name)


def plot_vram(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    executors: list[str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    vram_df = build_vram_df(groups_df, individual_df, executors)
    if vram_df.empty or vram_df["vram_peak_mb"].isna().all():
        print("  Skipping VRAM plot: no data")
        return

    series_col = "series_key" if "series_key" in vram_df.columns else "executor"
    agg = (
        vram_df.groupby(["exp_id", series_col])["vram_peak_mb"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )

    fig, ax = plt.subplots(figsize=(max(8, len(experiments) * 1.4), 5))
    _bar_plot(
        ax,
        agg,
        experiments,
        series_keys,
        series_colors,
        "mean",
        "std",
        fmt=".0f",
        log_scale=True,
    )
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("vram_ylabel"))
    ax.set_title(pt("vram_title"))
    _save(fig, output_dir, "vram_peak.png", gpu_name=gpu_name)


# ── Scatter helpers ──────────────────────────────────────────────────────────


def _scheduled_rows(df: pd.DataFrame) -> pd.Series:
    """Rows produced by an executor that schedules, under a named scheduler.

    From the registry rather than ``executor == "ray"``: which executors
    schedule is something the registry knows, and Ray was simply the only one
    that did when this was written.
    """
    return (
        df["executor"].isin(scheduled_slugs())
        & df["scheduler"].notna()
        & (df["scheduler"].astype(str).str.strip() != "")
    )


def _best_scheduler(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only each experiment's fastest scheduler, per scheduling executor.

    A scheduler that prunes trades accuracy for time on purpose; drawing all
    four as separate series buried the comparison the figure is about. Rows
    from executors that do not schedule pass through unchanged.
    """
    if "scheduler" not in df.columns:
        return df
    is_ray_hpo = _scheduled_rows(df)
    if not is_ray_hpo.any():
        return df
    non_hpo = df[~is_ray_hpo]
    ray_hpo = df[is_ray_hpo].copy()
    best_sched = (
        ray_hpo.groupby(["exp_id", "scheduler"])["T_group"]
        .mean()
        .reset_index()
        .sort_values("T_group")
        .drop_duplicates("exp_id")
        .set_index("exp_id")["scheduler"]
    )
    keep = ray_hpo.apply(
        lambda r: best_sched.get(r["exp_id"]) == r["scheduler"], axis=1
    )
    return pd.concat([non_hpo, ray_hpo[keep]], ignore_index=True)


# ── Scatter: GPU util vs wall-clock time ─────────────────────────────────────

SIZE_MARKERS = {"small": "o", "medium": "s", "large": "^"}

# Experiments drawn in the utilisation-vs-time scatter, chosen by hand.
#
# Every experiment at once produced 40-odd arrows that could not be read. These
# four carry the whole argument between them: one per size category showing the
# clean move down and to the right (less time, more utilisation), plus E09,
# where the unified model moves down and to the *left* -- faster while the GPU reports
# less activity. That counterexample is the reason the figure exists, so it is
# selected on purpose and not by any "clearest descent" rule.
SCATTER_FOCUS = [
    "E06",  # small,  ensemble K=15 -- the largest drop in the campaign
    "E09",  # small,  CV K=5        -- counterexample: down and to the left
    "E01",  # medium, ensemble K=3
    "E11",  # large,  CV K=5
]
# E10 would serve as well as E01 for the medium slot, but its baseline sits at
# 59.7 % utilisation against E11's 58.5 %: the two start on top of each other
# and their six arrows become impossible to tell apart. E01 starts at 50 %.

#: How many experiments the scatter can hold before the arrows overlap.
SCATTER_MAX = 4


def scatter_experiments(df: pd.DataFrame) -> list[str]:
    """Which experiments the scatter draws: what fits, the curated four, or a spread.

    A set already small enough to draw is drawn whole. That is the case when
    somebody asked for particular experiments — ``--experiments E02 E03`` used
    to be intersected with the curated list and come back as one of them, or
    as none, without saying so.

    Past that, the four above are a deliberate selection for this thesis and
    they stay preferred. They are not a requirement: results that contain none
    of them used to print "skipping" and produce no figure at all, which is a
    strange way to tell somebody their data is fine. Failing that, take one
    experiment per size class — the spread is what the figure is about — and
    fill the remaining slots in id order.
    """
    present = set(df["exp_id"].dropna().unique())
    if len(present) <= SCATTER_MAX:
        return sorted(present)

    chosen = [e for e in SCATTER_FOCUS if e in present]
    if chosen:
        return chosen

    sizes = exp_sizes(df)
    by_size: dict[str, list[str]] = {}
    for exp_id, size in zip(df["exp_id"], sizes):
        by_size.setdefault(str(size), []).append(exp_id)
    for members in by_size.values():
        candidate = sorted(set(members))[0]
        if candidate not in chosen:
            chosen.append(candidate)
    for exp_id in sorted(present):
        if len(chosen) >= SCATTER_MAX:
            break
        if exp_id not in chosen:
            chosen.append(exp_id)
    return sorted(chosen)[:SCATTER_MAX]


def _size_labels(df: pd.DataFrame, gpu_name: str | None) -> dict[str, str]:
    """Size class → legend entry, with what that class costs per job.

    The figure is looked up per class in the profiles of the GPU these runs
    were recorded on (see :mod:`figs.sizes`), not written into the legend
    string: an unprofiled card, or a re-profile, changes the number and the
    legend has to change with it. When there is no profile the class is named
    and nothing is claimed about its memory.
    """
    from fugue.figs.i18n import pt
    from fugue.figs.sizes import vram_note

    names = {
        "small": pt("size_small"),
        "medium": pt("size_medium"),
        "large": pt("size_large"),
    }
    sizes = exp_sizes(df)
    labels: dict[str, str] = {}
    for size, name in names.items():
        exps = sorted(set(df.loc[sizes == size, "exp_id"]))
        note = vram_note(exps, gpu_name)
        labels[size] = f"{name}  ({note})" if note else name
    return labels


@lru_cache(maxsize=1)
def _exp_size_map() -> dict[str, str]:
    """exp_id -> size, from the registry. Fallback only; see :func:`exp_sizes`."""
    from fugue.helpers.experiments import catalogue

    return {eid: cfg.get("size", "?") for eid, cfg in catalogue().items()}


def _get_exp_size(exp_id: str) -> str:
    return _exp_size_map().get(exp_id, "?")


def exp_sizes(df: pd.DataFrame) -> pd.Series:
    """Size class of each row's experiment, preferring what the run recorded.

    ``size`` is a column of the results file, so it says what the experiment
    was when it ran.  Deriving it from ``experiments.json`` instead means that
    editing an experiment silently relabels every historical figure — the
    registry describes the present, the results describe the past.  The
    registry is still the fallback for results files written before the column
    existed.
    """
    if "size" in df.columns and df["size"].notna().any():
        return df["size"].fillna(df["exp_id"].map(_exp_size_map()))
    return df["exp_id"].apply(_get_exp_size)


# ── Frontier scatters ────────────────────────────────────────────────────────
#
# Both two-metric figures read the same way: one axis is what a strategy costs,
# the other what it achieves, and the question is which points nobody beats on
# both. That is a Pareto frontier, so it is drawn as one — a dotted line through
# the non-dominated points, a shaded rectangle for the region where a point is
# better than the reference on both counts, and a name on every point.

#: Dotted line through the non-dominated points.
FRONTIER_COLOR = "#3f3f3f"
#: Fill of the region that beats the reference on both axes.
QUADRANT_FACE = "#ecf5ea"
#: Points off the frontier fade back so the frontier reads first.
OFF_FRONT_ALPHA = 0.45
#: Ticks a log ratio axis can use: a halving and a doubling read alike.
RATIO_TICKS = (0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10)


def pareto_front(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    x_lower_better: bool = True,
    y_lower_better: bool = True,
) -> list:
    """Index labels of the non-dominated rows, ordered along the frontier.

    A row is dominated when some other row is at least as good on both axes.
    Sweeping in the preferred x order and keeping only the rows that improve on
    the best y seen so far leaves exactly the non-dominated set, already sorted
    for a line plot. Ties on x keep the better y, which is why y is the second
    sort key.
    """
    xs = df[x_col].astype(float)
    ys = df[y_col].astype(float)
    sx = 1.0 if x_lower_better else -1.0
    sy = 1.0 if y_lower_better else -1.0
    order = sorted(df.index, key=lambda i: (sx * xs.loc[i], sy * ys.loc[i]))
    front: list = []
    best = float("inf")
    for i in order:
        y = sy * ys.loc[i]
        if y < best:
            best = y
            front.append(i)
    return front


def draw_frontier(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    x_lower_better: bool = True,
    y_lower_better: bool = True,
) -> list:
    """Draw the Pareto line and return the index labels it passes through."""
    front = pareto_front(
        df,
        x_col,
        y_col,
        x_lower_better=x_lower_better,
        y_lower_better=y_lower_better,
    )
    if len(front) >= 2:
        ax.plot(
            df.loc[front, x_col],
            df.loc[front, y_col],
            linestyle=":",
            lw=1.3,
            color=FRONTIER_COLOR,
            zorder=2,
        )
    return front


def shade_quadrant(
    ax: plt.Axes,
    x_range: tuple[float | None, float | None],
    y_range: tuple[float | None, float | None],
) -> None:
    """Shade the attractive region, freezing the limits so it fills the corner.

    ``None`` means "out to the edge of the axes". The limits are read and then
    set back, because a patch drawn to the current edge would otherwise make
    the autoscaler widen the axes and leave a white strip.
    """
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    left = max(x0, x_range[0] if x_range[0] is not None else x0)
    right = min(x1, x_range[1] if x_range[1] is not None else x1)
    bottom = max(y0, y_range[0] if y_range[0] is not None else y0)
    top = min(y1, y_range[1] if y_range[1] is not None else y1)
    # Nothing on screen is inside the region — every point is worse than the
    # reference on that axis. Drawing it anyway would paint a strip along the
    # frame where the region is not, so it is left undrawn.
    if right <= left or top <= bottom:
        return
    ax.add_patch(
        Rectangle(
            (left, bottom),
            right - left,
            top - bottom,
            facecolor=QUADRANT_FACE,
            edgecolor="none",
            zorder=0,
        )
    )


def log_ratio_axis(ax: plt.Axes, which: str, values: pd.Series) -> None:
    """Put one axis on a log scale, labelled in multiples of the baseline.

    A ratio belongs on a log axis: halving and doubling then sit the same
    distance from 1, which is the comparison these figures are for. The round
    multiples in :data:`RATIO_TICKS` are preferred because they read as
    quantities; when a results file lands entirely outside them — ratios
    beyond an order of magnitude — matplotlib picks the ticks and they are
    still labelled as multiples rather than as powers of ten.
    """
    axis = ax.xaxis if which == "x" else ax.yaxis
    ax.set_xscale("log") if which == "x" else ax.set_yscale("log")
    lo, hi = float(values.min()), float(values.max())
    ticks = [t for t in RATIO_TICKS if lo * 0.9 <= t <= hi * 1.1]
    if ticks:
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{t:g}×" for t in ticks])
    else:
        axis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}×"))
    axis.set_minor_formatter(NullFormatter())


def frontier_handles() -> list:
    """Legend entries for the quadrant and the Pareto line."""
    from fugue.figs.i18n import pt

    return [
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=QUADRANT_FACE,
            edgecolor="none",
            label=pt("frontier_quadrant"),
        ),
        plt.Line2D(
            [0],
            [0],
            linestyle=":",
            lw=1.3,
            color=FRONTIER_COLOR,
            label=pt("frontier_pareto"),
        ),
    ]


def point_label(
    ax: plt.Axes, x: float, y: float, text: str, *, muted: bool
) -> plt.Text:
    """One point's name, outlined so it survives crossing a marker or the shading."""
    return ax.text(
        x,
        y,
        text,
        fontsize=6.5,
        color="#777777" if muted else "#333333",
        zorder=5,
        path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")],
    )


def place_labels(ax: plt.Axes, texts: list, xs: object, ys: object) -> None:
    """Push the labels off their own markers and off each other.

    The default forces barely move a label, which with one name per point
    leaves them sitting on top of the markers they name. These are strong
    enough to separate a cluster and still short enough that a label stays
    next to its point; anything the solver has to drag further gets a leader
    line.
    """
    adjust_text(
        texts,
        x=xs,
        y=ys,
        ax=ax,
        expand=(1.5, 1.8),
        force_text=(0.5, 0.9),
        force_static=(0.3, 0.5),
        max_move=(30, 30),
        min_arrow_len=6,
        time_lim=5,
        arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5),
    )


def style_frontier_axes(ax: plt.Axes) -> None:
    """The clean frame the reference charts use: no box, grid behind."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors="#555555", labelsize=9)
    ax.grid(alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)


def plot_energy_vs_vram(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    """Scatter: peak VRAM against energy, both relative to the baseline.

    The two costs of concurrency that are not time. Absolute values cannot
    share a pair of axes -- across the suite memory spans 600 MB to 8 GB and
    energy 400 J to 114 kJ -- so each point is divided by its own experiment's
    sequential baseline. That puts the baseline at (1, 1) and makes the
    quadrants meaningful: bottom-left is cheaper than running the jobs one at
    a time on both counts, top-right is more expensive on both.
    """
    from fugue.figs.i18n import pt

    grp = _best_scheduler(groups_df.drop(columns=["series_key"], errors="ignore"))
    ind = individual_df.drop(columns=["series_key"], errors="ignore")

    vram = build_vram_df(grp, ind, executors)
    if vram.empty:
        print("  Skipping energy-vs-VRAM plot: no VRAM data")
        return
    col = "series_key" if "series_key" in vram.columns else "executor"
    vram = (
        vram.groupby(["exp_id", col])["vram_peak_mb"]
        .mean()
        .reset_index()
        .rename(columns={col: "executor"})
    )
    energy = grp.groupby(["exp_id", "executor"])["energy_group"].mean().reset_index()
    df = vram.merge(energy, on=["exp_id", "executor"], how="inner")
    df = df[df["exp_id"].isin(experiments) & df["executor"].isin(executors)]
    df = df.dropna(subset=["vram_peak_mb", "energy_group"])

    base = df[df["executor"] == BASELINE].set_index("exp_id")
    if base.empty:
        print("  Skipping energy-vs-VRAM plot: no sequential baseline")
        return
    df = df[df["exp_id"].isin(base.index) & (df["executor"] != BASELINE)].copy()
    df["x"] = [
        v / base.loc[e, "vram_peak_mb"]
        for e, v in zip(df["exp_id"], df["vram_peak_mb"])
    ]
    df["y"] = [
        j / base.loc[e, "energy_group"]
        for e, j in zip(df["exp_id"], df["energy_group"])
    ]
    if df.empty:
        print("  Skipping energy-vs-VRAM plot: nothing left after normalising")
        return

    df = df.reset_index(drop=True)
    df["size"] = exp_sizes(df)

    fig, ax = plt.subplots(figsize=(9.6, 6.4), layout="constrained")
    ax.axhline(1.0, color="0.72", lw=0.9, ls="--", zorder=1)
    ax.axvline(1.0, color="0.72", lw=0.9, ls="--", zorder=1)
    ax.scatter([1.0], [1.0], marker="*", s=220, color="#444444", zorder=4)
    ax.annotate(
        pt("evram_baseline"),
        (1.0, 1.0),
        textcoords="offset points",
        xytext=(10, 8),
        fontsize=8,
        color="#444444",
        zorder=6,
    )

    # Cheaper on both axes is better, so the frontier runs down and to the
    # left. Computing it before the points are drawn is what lets the ones
    # nobody dominates carry full colour while the rest fade behind them.
    front = set(pareto_front(df, "x", "y"))

    labels: list = []
    for idx, r in df.iterrows():
        on_front = idx in front
        ax.scatter(
            r["x"],
            r["y"],
            color=EXECUTOR_COLORS.get(r["executor"], "#999999"),
            marker=SIZE_MARKERS.get(r["size"], "D"),
            s=115 if on_front else 90,
            alpha=0.95 if on_front else OFF_FRONT_ALPHA,
            edgecolors="#3f3f3f" if on_front else "white",
            linewidths=0.9 if on_front else 0.6,
            zorder=3,
        )
        # Every point is named, as in the reference chart. The label carries
        # the experiment only: colour already says which executor drew it, and
        # repeating that in text is what made the earlier version unreadable.
        labels.append(point_label(ax, r["x"], r["y"], r["exp_id"], muted=not on_front))
    draw_frontier(ax, df, "x", "y")

    # VRAM spans a factor of seven across this suite, so a linear axis packs
    # two thirds of the points against the baseline line.
    log_ratio_axis(ax, "x", df["x"])

    place_labels(ax, labels, df["x"].values, df["y"].values)

    present = [e for e in executors if e in df["executor"].unique()]
    handles = [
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
        for e in present
    ]
    size_labels = _size_labels(df, gpu_name)
    handles += [plt.Line2D([0], [0], linestyle="none", label=" ")] + [
        plt.Line2D(
            [0],
            [0],
            marker=SIZE_MARKERS[s],
            linestyle="none",
            markerfacecolor="#666666",
            markeredgecolor="white",
            markersize=9,
            label=size_labels[s],
        )
        for s in ("small", "medium", "large")
        if s in exp_sizes(df).unique()
    ]
    handles = (
        frontier_handles()
        + [plt.Line2D([0], [0], linestyle="none", label=" ")]
        + handles
    )
    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        fontsize=8,
        handlelength=1.5,
        labelspacing=0.3,
    )

    ax.set_xlabel(pt("evram_xlabel"), fontsize=11)
    ax.set_ylabel(pt("evram_ylabel"), fontsize=11)
    ax.set_title(pt("evram_title"), fontsize=11)
    style_frontier_axes(ax)
    # Below the baseline on both axes: less memory *and* less energy than
    # running the same jobs one at a time.
    shade_quadrant(ax, (None, 1.0), (None, 1.0))
    _save(fig, output_dir, "energy_vs_vram.png", gpu_name=gpu_name)


def plot_scatter_util_vs_time(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
    gpu_name: str | None = None,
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
    # Strip series_key so build_gpu_util_df groups by bare executor.
    # For Ray HPO: keep only the best-performing scheduler per exp_id so the
    # scatter shows one representative Ray point (not an average of all schedulers).
    _grp_bare = groups_df.drop(columns=["series_key"], errors="ignore")
    _ind_bare = (
        individual_df.drop(columns=["series_key"], errors="ignore")
        if not individual_df.empty
        else individual_df
    )
    _grp_scatter = _best_scheduler(_grp_bare)

    gpu_df = build_gpu_util_df(_grp_scatter, _ind_bare, executors)
    if gpu_df.empty or gpu_df["gpu_util_mean"].isna().all():
        print("  Skipping scatter plot: no GPU util data")
        return

    gpu_df = gpu_df.rename(columns={"series_key": "executor"})
    time_agg = (
        _grp_scatter.groupby(["exp_id", "executor"])["T_group"].mean().reset_index()
    )

    scatter_df = (
        gpu_df.merge(time_agg, on=["exp_id", "executor"], how="inner")
        .query("exp_id in @experiments and executor in @executors")
        .dropna(subset=["gpu_util_mean", "T_group"])
    )

    if scatter_df.empty:
        print("  Skipping scatter plot: no complete data after merge")
        return

    scatter_df = scatter_df.copy()
    scatter_df["size"] = exp_sizes(scatter_df)

    # Attach the winning scheduler name to Ray HPO rows for point annotation
    if "scheduler" in _grp_scatter.columns:
        sched_info = (
            _grp_scatter[_scheduled_rows(_grp_scatter)]
            .groupby(["exp_id", "executor"])["scheduler"]
            .first()
            .reset_index()
        )
        scatter_df = scatter_df.merge(sched_info, on=["exp_id", "executor"], how="left")
    if "scheduler" not in scatter_df.columns:
        scatter_df["scheduler"] = pd.NA

    focus = scatter_experiments(scatter_df)
    # Say what the cap dropped. A figure that quietly draws four of fifteen
    # experiments reads as a figure of everything there is.
    dropped = sorted(set(scatter_df["exp_id"].dropna().unique()) - set(focus))
    if dropped:
        print(
            f"  Scatter: drawing {', '.join(focus)} "
            f"({len(dropped)} more not shown: {', '.join(dropped)})"
        )
    scatter_df = scatter_df[scatter_df["exp_id"].isin(focus)]
    if scatter_df.empty:
        print("  Skipping scatter plot: no experiment has rows to draw")
        return

    # Time relative to each experiment's own sequential baseline. Absolute
    # seconds cannot share an axis here: the selected experiments span 14 s to
    # 1900 s, so on a linear scale the short ones collapse onto zero and the
    # descent this figure is about stops being visible. Normalised, every
    # baseline sits at 1.0 and each arrow's drop is directly comparable.
    base_t = (
        scatter_df[scatter_df["executor"] == BASELINE]
        .set_index("exp_id")["T_group"]
        .to_dict()
    )
    scatter_df = scatter_df[scatter_df["exp_id"].isin(base_t)].copy()
    scatter_df["T_group"] = [
        t / base_t[e] for e, t in zip(scatter_df["exp_id"], scatter_df["T_group"])
    ]

    fig, ax = plt.subplots(figsize=(9.6, 6.8), layout="constrained")

    # ── One frontier per experiment ────────────────────────────────────────
    #
    # This replaces the arrows that used to leave each baseline. They answered
    # "where does this strategy move the experiment" but not "which strategies
    # are worth considering", and the frontier answers both: it starts at the
    # baseline — slowest, least occupied — and steps through the points nobody
    # beats on time *and* occupancy, leaving the dominated ones off the line.
    #
    # One frontier per experiment, never a single one across all four: the
    # vertical axis is relative to each experiment's own baseline, so a point
    # of E06 and a point of E11 are not comparable and a shared frontier would
    # invent a ranking between them.
    front_idx: set = set()
    for _exp_id, grp in scatter_df.groupby("exp_id"):
        front_idx.update(draw_frontier(ax, grp, "gpu_util_mean", "T_group"))

    # ── Scatter points ────────────────────────────────────────────────────────
    _label_texts: list = []
    for idx, row in scatter_df.iterrows():
        exc = row["executor"]
        size = row["size"]
        on_front = idx in front_idx
        ax.scatter(
            row["gpu_util_mean"],
            row["T_group"],
            color=EXECUTOR_COLORS.get(exc, "#999999"),
            marker=SIZE_MARKERS.get(size, "D"),
            s=115 if on_front else 90,
            alpha=0.95 if on_front else OFF_FRONT_ALPHA,
            zorder=3,
            edgecolors="#3f3f3f" if on_front else "white",
            linewidths=0.9 if on_front else 0.5,
        )
        # Every point is named — without the arrows, the label is what says
        # which experiment a point belongs to. The scheduler goes in the label
        # of the Ray HPO points, otherwise four indistinguishable dots.
        sched = row.get("scheduler", "")
        is_ray_hpo = (
            exc in scheduled_slugs() and isinstance(sched, str) and bool(sched.strip())
        )
        ann_label = f"{row['exp_id']} ({sched})" if is_ray_hpo else row["exp_id"]
        _label_texts.append(
            point_label(
                ax,
                row["gpu_util_mean"],
                row["T_group"],
                ann_label,
                muted=not on_front,
            )
        )

    # Relative time spans a factor of six here and the interesting half of it
    # sits below 0.5, where a linear axis leaves no room.
    log_ratio_axis(ax, "y", scatter_df["T_group"])
    lo, hi = float(scatter_df["T_group"].min()), float(scatter_df["T_group"].max())
    # A log axis autoscales to the data, which puts the fastest point on the
    # frame; the padding keeps its marker and its label inside the figure.
    ax.set_ylim(lo * 0.88, hi * 1.08)

    place_labels(
        ax,
        _label_texts,
        scatter_df["gpu_util_mean"].values,
        scatter_df["T_group"].values,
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
    size_labels = _size_labels(scatter_df, gpu_name)
    size_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=SIZE_MARKERS[s],
            linestyle="none",
            markerfacecolor="#666666",
            markeredgecolor="white",
            markersize=9,
            label=size_labels[s],
        )
        for s in present_sizes
    ]

    # Merge both legend sections with a blank separator between them
    _blank = plt.Line2D([0], [0], linestyle="none", label=" ")
    from fugue.figs.i18n import pt

    _exec_header = plt.Line2D(
        [0], [0], linestyle="none", label=pt("executor_legend_header")
    )
    _size_header = plt.Line2D(
        [0], [0], linestyle="none", label=pt("size_legend_header")
    )
    # ── Which way is better ───────────────────────────────────────────────
    #
    # There is no "sweet spot" in the usual sense: utilisation is not a goal,
    # it is what the time achieved cost in occupancy. Better is the bottom
    # left rather than the bottom right — at equal time, the strategy that
    # occupies the device less leaves room for more work. It rides in the
    # legend rather than in a corner of the axes: with a name on every point
    # there is no corner left that some experiment does not reach.
    _ideal = plt.Line2D([0], [0], linestyle="none", label=pt("scatter_ideal"))
    combined_handles = (
        frontier_handles()
        + [_blank, _exec_header]
        + exec_handles
        + [_blank, _size_header]
        + size_handles
        + [_blank, _ideal]
    )
    combined_labels = [h.get_label() for h in combined_handles]

    leg = ax.legend(
        handles=combined_handles,
        labels=combined_labels,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        borderaxespad=0,
        fontsize=8,
        handlelength=1.5,
        labelspacing=0.3,
    )
    for text, handle in zip(leg.get_texts(), combined_handles):
        if handle in (_exec_header, _size_header):
            text.set_fontweight("bold")
        elif handle is _ideal:
            text.set_fontstyle("italic")
            text.set_color("#2e7d32")

    ax.set_xlabel(pt("scatter_xlabel"), fontsize=11)
    ax.set_ylabel(pt("scatter_ylabel"), fontsize=11)
    ax.set_title(pt("scatter_title"), fontsize=11)
    ax.set_xlim(left=0)
    style_frontier_axes(ax)
    # Faster than the sequential baseline, and taking no more of the device
    # than the sequential runs already took. Each experiment has its own
    # baseline occupancy, so the box reaches the highest of them: every point
    # inside it is better than its own baseline on both counts.
    base_util = scatter_df.loc[scatter_df["executor"] == BASELINE, "gpu_util_mean"]
    if not base_util.empty:
        shade_quadrant(ax, (None, float(base_util.max())), (None, 1.0))
    _save(fig, output_dir, "scatter_util_vs_time.png", gpu_name=gpu_name)


def run_all_plots(
    gdf: pd.DataFrame,
    idf: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    executors: list[str],
    out_dir: Path,
    gpu_name: str | None = None,
) -> None:
    """Run all 8 standard comparison plots for one (experiments, compile) slice."""
    plot_wallclock(
        gdf, experiments, series_keys, series_colors, out_dir, gpu_name=gpu_name
    )
    plot_throughput(
        gdf, experiments, series_keys, series_colors, out_dir, gpu_name=gpu_name
    )
    plot_energy(
        gdf, experiments, series_keys, series_colors, out_dir, gpu_name=gpu_name
    )
    plot_energy_efficiency(
        gdf, experiments, series_keys, series_colors, out_dir, gpu_name=gpu_name
    )
    plot_speedup(
        gdf, experiments, series_keys, series_colors, out_dir, gpu_name=gpu_name
    )
    plot_gpu_util(
        gdf,
        idf,
        experiments,
        series_keys,
        series_colors,
        executors,
        out_dir,
        gpu_name=gpu_name,
    )
    plot_vram(
        gdf,
        idf,
        experiments,
        series_keys,
        series_colors,
        executors,
        out_dir,
        gpu_name=gpu_name,
    )
    plot_scatter_util_vs_time(
        gdf, idf, experiments, executors, out_dir, gpu_name=gpu_name
    )
    plot_energy_vs_vram(gdf, idf, experiments, executors, out_dir, gpu_name=gpu_name)


# ── Summary table ────────────────────────────────────────────────────────────


def print_summary(
    groups_df: pd.DataFrame,
    series_keys: list[str],
    experiments: list[str],
) -> None:
    df = (
        compute_speedup(groups_df)
        if BASELINE in groups_df["executor"].unique()
        else groups_df.copy()
    )
    has_speedup = "speedup" in df.columns
    series_col = "series_key" if "series_key" in df.columns else "executor"

    # Detect whether scheduler / compile metadata columns are present
    has_meta = "scheduler" in df.columns or "compile" in df.columns
    SCH_W = 6  # width for scheduler abbreviation column
    CMP_W = 4  # width for compile flag column

    _SCHED_ABBR: dict[str, str] = {
        "asha": "asha",
        "median": "med",
        "hyperband": "hband",
        "fifo": "fifo",
    }

    def _meta(sub: pd.DataFrame) -> str:
        """Return compact 'Sch Cmp' string for a subset of rows."""
        if sub.empty:
            sch = "—"
            cmp = "—"
        else:
            raw_sch = (
                sub["scheduler"].iloc[0] if "scheduler" in sub.columns else float("nan")
            )
            raw_cmp = (
                sub["compile"].iloc[0] if "compile" in sub.columns else float("nan")
            )
            sch = (
                _SCHED_ABBR.get(str(raw_sch), str(raw_sch))
                if not (isinstance(raw_sch, float) and pd.isna(raw_sch))
                else "—"
            )
            cmp = (
                ("T" if raw_cmp else "F")
                if not (isinstance(raw_cmp, float) and pd.isna(raw_cmp))
                else "—"
            )
        return f"{sch:>{SCH_W}}{cmp:>{CMP_W}}"

    col_w = 14
    meta_w = (SCH_W + CMP_W) if has_meta else 0

    sub_hdr = f"{'':6}" + "".join(
        f"{'T(s)':>{col_w}}{'Thr':>{col_w}}{'E(J)':>{col_w}}"
        + (f"{'Sch':>{SCH_W}}{'Cmp':>{CMP_W}}" if has_meta else "")
        for sk in series_keys
        if sk in df[series_col].unique()
    )

    sep = "─" * len(sub_hdr)
    print(f"\n{sep}")
    print(
        "BENCHMARK SUMMARY  (T=wall-clock, Thr=samples/s, E=joules, Sch=scheduler, Cmp=compile)"
    )
    print(sep)
    # Header row: series key names above their columns
    hdr = f"{'Exp':<6}" + "".join(
        f"{sk:>{col_w * 3 + meta_w}}"
        for sk in series_keys
        if sk in df[series_col].unique()
    )
    print(hdr)
    print(sub_hdr)
    print(sep)

    for exp in experiments:
        row = f"{exp:<6}"
        for sk in series_keys:
            sub = df[(df["exp_id"] == exp) & (df[series_col] == sk)]
            if sub.empty:
                row += f"{'—':>{col_w}}{'—':>{col_w}}{'—':>{col_w}}"
                if has_meta:
                    row += f"{'—':>{SCH_W}}{'—':>{CMP_W}}"
            else:
                t = sub["T_group"].mean()
                thr = sub["throughput_group"].mean()
                e = sub["energy_group"].mean()
                row += f"{t:>{col_w}.1f}{thr:>{col_w}.0f}{e:>{col_w}.0f}"
                if has_meta:
                    row += _meta(sub)
        print(row)

    if has_speedup:
        print(sep)
        print(f"{'Speedup':6}", end="")
        for sk in series_keys:
            sub = df[df[series_col] == sk]
            if sub.empty:
                print(f"{'—':>{col_w}}{'':>{col_w}}{'':>{col_w}}", end="")
                if has_meta:
                    print(f"{'':>{meta_w}}", end="")
            elif sub["executor"].iloc[0] == BASELINE:
                print(f"{'1.00×':>{col_w}}{'':>{col_w}}{'':>{col_w}}", end="")
                if has_meta:
                    print(f"{'':>{meta_w}}", end="")
            elif "speedup" in sub.columns:
                # Ratio of means, as in plot_speedup and in the tables.
                spd = sub["T_seq"].mean() / sub["T_group"].mean()
                print(f"{f'{spd:.2f}×':>{col_w}}{'':>{col_w}}{'':>{col_w}}", end="")
                if has_meta:
                    print(f"{'':>{meta_w}}", end="")
        print()

    print(f"{sep}\n")


# ── Main ─────────────────────────────────────────────────────────────────────


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate comparison plots from benchmark results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-e",
        "--executors",
        nargs="+",
        default=executor_slugs(),
        choices=executor_slugs(),
        metavar="EXECUTOR",
        help="Executors to include (default: every registered one).",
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
        default=str(paths.runs_dir()),
        help="Directory containing master_groups.csv and master_individual.csv (default: runs)",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing the summary table",
    )
    parser.add_argument(
        "--group-by",
        nargs="+",
        default=["executor"],
        metavar="COL",
        dest="group_by",
        help=(
            "Columns to use as series keys (default: executor). "
            "Any column from master_groups.csv is valid, e.g. '--group-by executor compile' "
            "or '--group-by executor scheduler'."
        ),
    )
    parser.add_argument(
        "--filter",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        dest="filter",
        help=(
            "Pre-filter rows before plotting. Each value is KEY=VALUE. "
            "Values 'True'/'False' are coerced to bool. "
            "Example: --filter compile=True scheduler=asha"
        ),
    )
    parser.add_argument(
        "--exclude",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        dest="exclude",
        help=(
            "Drop rows matching any of these KEY=VALUE filters (complement of --filter). "
            "Example: --exclude scheduler=fifo scheduler=median"
        ),
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        metavar="TAG",
        dest="output_tag",
        help="Append TAG to the output directory name for easier identification.",
    )
    parser.add_argument(
        "--ratio-base",
        type=str,
        default=None,
        metavar="EXECUTOR",
        dest="ratio_base",
        help=(
            "If set, add a ratio plot: T_base / T_other per experiment, "
            "matched by compile value. Example: --ratio-base mp"
        ),
    )

    args = parser.parse_args(argv)
    runs_dir = Path(args.runs_dir)
    now = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    tag = f"_{args.output_tag}" if args.output_tag else ""
    output_dir = Path(f"figs/{now.replace(':', '-').replace(' ', '_')}{tag}")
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

    # Apply column filters (--filter KEY=VALUE ...)
    filters = _parse_filters(args.filter or [])
    if filters:
        print(f"Applying filters: {filters}")
        groups_f = apply_col_filters(groups_f, filters)
        if not individual_f.empty:
            # individual CSV may not have all columns (e.g. 'scheduler') — filter
            # only on columns that exist; silently ignore missing ones here.
            ind_filters = {
                k: v for k, v in filters.items() if k in individual_f.columns
            }
            individual_f = apply_col_filters(individual_f, ind_filters)

    # Apply exclude filters (--exclude KEY=VALUE ...)
    excludes = _parse_filters(args.exclude or [])
    if excludes:
        print(f"Applying excludes: {excludes}")
        groups_f = apply_exclude_filters(groups_f, excludes)
        if not individual_f.empty:
            ind_excludes = {
                k: v for k, v in excludes.items() if k in individual_f.columns
            }
            individual_f = apply_exclude_filters(individual_f, ind_excludes)

    # Build series keys from --group-by
    groups_f = add_series_key(groups_f, args.group_by)

    # Propagate series_key to individual_f via group_id join
    # (needed so seq GPU util aggregation uses correct series keys)
    if not individual_f.empty and "group_id" in individual_f.columns:
        individual_f = individual_f.merge(
            groups_f[["group_id", "series_key"]].drop_duplicates(),
            on="group_id",
            how="left",
        )

    series_keys = series_order(groups_f, executors, args.group_by)
    series_colors = make_series_palette(series_keys, args.group_by)

    # After all filters, trim experiments to those that actually have data.
    # This avoids empty-bar columns when --filter removes whole experiments.
    experiments = [e for e in experiments if e in groups_f["exp_id"].unique()]

    # For compound group-by, further restrict x-axis to experiments where at least
    # one of the extra grouping columns has a non-null value.  This ensures only
    # experiments relevant to the comparison appear (e.g. --group-by executor
    # scheduler shows only HPO experiments where scheduler is set, not all ray runs).
    non_exec_cols = [c for c in args.group_by if c != "executor"]
    if non_exec_cols:

        def _has_groupby_data(exp_id: str) -> bool:
            sub = groups_f[groups_f["exp_id"] == exp_id]
            return any(
                col in sub.columns and sub[col].notna().any() for col in non_exec_cols
            )

        experiments = [e for e in experiments if _has_groupby_data(e)]

    # Recompute series_keys from only the experiments that will be shown,
    # so series absent from the visible x-axis don't appear in the legend.
    visible_groups = groups_f[groups_f["exp_id"].isin(experiments)]
    series_keys = series_order(visible_groups, executors, args.group_by)
    series_colors = make_series_palette(series_keys, args.group_by)

    print(f"Executors : {executors}")
    print(f"Group-by  : {args.group_by}")
    if filters:
        print(f"Filters   : {filters}")
    print(f"Series    : {series_keys}")
    print(f"Experiments: {experiments}")
    print(f"Groups found: {len(groups_f)}")
    print(f"Individual jobs found: {len(individual_f)}")

    if groups_f.empty:
        print("No data after filtering. Check --executors and --experiments.")
        return

    if not args.no_summary:
        print_summary(groups_f, series_keys, experiments)

    print(f"Generating plots → {output_dir}")
    # The same set `fugue plots` draws, called the same way: this used to be a
    # second copy of the nine calls, so a figure added to one entry point was
    # missing from the other until somebody noticed.
    run_all_plots(
        groups_f,
        individual_f,
        experiments,
        series_keys,
        series_colors,
        executors,
        output_dir,
        gpu_name=extract_gpu_name(groups_f),
    )
    if args.ratio_base:
        plot_ratio(
            groups_f,
            experiments,
            series_keys,
            series_colors,
            args.ratio_base,
            output_dir,
        )

    print("\nDone!")
