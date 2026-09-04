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
import textwrap
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Literal

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib import patheffects
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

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

# ── House style ──────────────────────────────────────────────────────────────
# Set once, here, rather than per figure: every plot in this package should
# come out of the same press. Helvetica if the machine has it, DejaVu Sans —
# which matplotlib ships — if it does not, so a render on the VM and one on a
# laptop differ in the face and in nothing else.
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "axes.labelcolor": "#4a4a4a",
        "text.color": "#2b2b2b",
        "axes.linewidth": 0.8,
        # 150 dpi is soft on a modern screen and softer once LaTeX scales the
        # image down to the column width.
        "savefig.dpi": 300,
        "figure.dpi": 300,
    }
)

#: Width of the page these figures are printed at, in inches. Every figure is
#: drawn at exactly this width so LaTeX includes it at natural size: a canvas
#: wider than the column is scaled down on the page, and the type with it —
#: 8.5 pt authored on a 9.6 in canvas arrives at 5.6 pt inside a 6.3 in text
#: block, which is the difference between a readable figure and a decorative
#: one. Measured from the document's geometry (A4, 2.5 cm margins).
FIG_WIDTH_IN = 6.3

#: Tallest a small-multiple grid may be drawn, in inches. Two of them stack as
#: a compile/no-compile pair inside a text block of 9.5, and the caption and the
#: subfigure labels take their share of that.
PANEL_GRID_MAX_IN = 3.6

#: Ink for the furniture: grid, spines, ticks, notes.
GRID_COLOR = "#efefef"
SPINE_COLOR = "#e2e2e2"
TICK_COLOR = "#8a8a8a"
NOTE_COLOR = "#a0a0a0"

# ── Visual config ────────────────────────────────────────────────────────────

# Colour, label and baseline all come from the executor registry, so an
# executor registered by a plugin draws itself without editing this file. The
# import is cheap on purpose: core.executors.registry pulls no torch.
EXECUTOR_COLORS = executor_colors()
_REGISTRY_LABELS = executor_labels()


def executor_label(slug: str) -> str:
    """What to call an executor on a figure, in the figure's language.

    The registry's label is English, because the registry is core code and the
    rule for core code is English only. A thesis in Spanish needs the Spanish
    name, and reading the registry string verbatim is what put "Modelo
    Unificado" on the axes of `fugue plots --lang en`. The translation is keyed
    on the slug and optional: an executor from a plugin, with no entry, keeps
    the name it registered.
    """
    from fugue.figs.i18n import pt

    return pt(f"exec_{slug}", default=_REGISTRY_LABELS.get(slug, slug))


class _ExecutorLabels(dict):
    """``EXECUTOR_LABELS`` as it always read, resolved per lookup.

    A module-level dict was resolved at import, before ``set_lang`` had run, so
    it could only ever hold one language. Kept as a mapping because a dozen
    call sites do ``.get(slug, slug)`` and the language is the only thing that
    was wrong with them.
    """

    def get(self, key, default=None):  # type: ignore[override]
        return executor_label(key) if key else default

    def __getitem__(self, key):
        return executor_label(key)

    def items(self):
        return [(slug, executor_label(slug)) for slug in _REGISTRY_LABELS]


EXECUTOR_LABELS = _ExecutorLabels(_REGISTRY_LABELS)

# Executors whose GPU util comes from the groups CSV (group-level device
# monitor) rather than from per-job sampling.
_GROUP_GPU_EXECUTORS = group_metric_slugs()

#: The executor every speedup is measured against.
BASELINE = baseline_slug()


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


def _feature_rank(signature: str, keys: list[str]) -> tuple[int, tuple[int, ...]]:
    """How full a signature is: flags on first, the executor's own order after."""
    on = {
        token.split(":", 1)[0]: token.split(":", 1)[1] == "1"
        for token in str(signature).split(",")
        if ":" in token
    }
    return sum(on.values()), tuple(int(on.get(key, False)) for key in keys)


def _declared_keys(slug: str) -> list[str]:
    """The feature keys this executor declares, in declaration order."""
    from fugue.core.executors import get_executor

    try:
        features = get_executor(slug).features()
    except ValueError:
        return []
    return [] if features is None else [f.key for f in features.features]


def _fullest(signatures: list[str], keys: list[str]) -> str:
    """The signature with the most features on, ties by declaration order."""
    return max(signatures, key=lambda sig: _feature_rank(sig, keys))


def keep_fullest_features(
    groups: pd.DataFrame, individual: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Keep, per executor, only the fullest feature configuration it ran.

    An executor with optional behaviour records a signature on *every* run, so
    a results file that contains a sweep holds several configurations of the
    same executor for the same experiment — and every comparison averaged them
    together. The ``Modelo Unificado`` bar of E06 was drawn at 14.4 s, the mean
    of the paper-equivalent rung at 20.2 s and the three that follow it, while
    the configuration the figure claims to show runs in 13.3 s. The tables read
    the same way: ``table_base`` printed 5.48x where 5.92x was the number.

    Fullest is resolved per ``(executor, compile)`` and read off the data
    rather than off the declaration. With ``compile=True`` the unified model
    turns its ambient streams off, so ``vf:1,s:1,fl:1`` does not exist there:
    asking the declaration for "every flag on" would empty the compile half of
    the report. Ties break on the order the executor declares its features in,
    so the answer does not depend on how the strings happened to sort.

    Rows without a signature — every executor that declares no features — pass
    through untouched. The ablation is the one report that wants the other
    configurations, and it is the one that does not call this.
    """
    if "features" not in groups.columns:
        return groups, individual
    signed = groups["features"].notna() & (groups["features"].astype(str) != "")
    if not signed.any():
        return groups, individual

    by = ["executor", "compile"] if "compile" in groups.columns else ["executor"]
    keep = ~signed
    for key, sub in groups[signed].groupby(by, dropna=False):
        slug = key[0] if isinstance(key, tuple) else key
        options = sorted(sub["features"].unique())
        best = _fullest(options, _declared_keys(str(slug)))
        keep.loc[sub.index] = sub["features"] == best
        if len(options) > 1:
            where = f", compile={key[1]}" if isinstance(key, tuple) else ""
            print(
                f"  [features] {slug}{where}: keeping {best!r}, dropping "
                f"{len(options) - 1} other configuration(s)"
            )

    kept = groups[keep]
    if individual is None or individual.empty or "group_id" not in individual.columns:
        return kept, individual
    return kept, individual[individual["group_id"].isin(kept["group_id"])]


def compile_slices(df: pd.DataFrame) -> tuple[bool, ...]:
    """The ``compile`` values these results actually hold.

    Asked rather than assumed to be both: a lab that never passes ``--compile``
    used to get a ``*_compile`` directory for every comparison, created before
    anything checked whether there was data to put in it, and left empty.
    """
    if "compile" not in df.columns or df.empty:
        return (False,)
    present = sorted({bool(v) for v in df["compile"].dropna()})
    return tuple(present) if present else (False,)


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
      - seq : the peak of each run — the largest of its jobs — averaged over
        the runs.
      - mp/ray/unified_model: the device-wide peak each run recorded, averaged
        over the runs.

    Both sides answer the same question — what did one run of this cost at its
    peak — and are then averaged the same way. Taking the maximum over every
    job of every repetition for the baseline while averaging the repetitions
    of the others made the denominator of every VRAM ratio the larger
    estimator: on E11 that inflated it 1.75x, on E13 1.29x, and the ratios
    came out that much smaller.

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
            keys = ["exp_id", ind_series_col]
            per_run = (
                ind_sub.groupby([*keys, "group_id"])["vram_peak_mb"].max()
                if "group_id" in ind_sub.columns
                else ind_sub.groupby(keys)["vram_peak_mb"].max()
            )
            agg = (
                per_run.groupby(keys).mean().reset_index()
                if "group_id" in ind_sub.columns
                else per_run.reset_index()
            )
            rows.append(agg.rename(columns={ind_series_col: "series_key"}))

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
) -> None:
    """Draw one grouped series-per-experiment chart on *ax*.

    Bars, on a linear axis, always. A bar encodes its value as a length
    measured from zero, so it can only be drawn where zero is on the frame.
    The metrics that need orders of magnitude used to get a logarithmic axis
    here and the bars then started wherever the autoscale landed, which drew a
    run at 197 s against one at 289 s — a ratio of 0.68 — at a quarter of its
    height; the answer of the day was to swap them for markers, honest and
    unreadable. Those metrics moved to :func:`metric_panels`, which gives each
    experiment a linear axis of its own. What stays here is what one shared
    axis can carry: speedup, utilisation, ratios.

    *df* must have a ``series_key`` column identifying each plot series.
    """
    series_col = "series_key" if "series_key" in df.columns else "executor"
    present = [sk for sk in series_keys if sk in df[series_col].unique()]
    n = len(present)
    # A value printed on every bar stops being readable once the groups fill
    # the column: at print width, forty bars leave about eight points each.
    # Where that happens the table beside the figure carries the numbers.
    show_labels = show_labels and len(experiments) * max(n, 1) <= 24
    x = np.arange(len(experiments))
    width = 0.75 / max(n, 1)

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

        positions = x + i * width
        colour = series_colors.get(sk, "#999999")
        errors = errs_clean if errs_clean else [0.0] * len(vals)
        drawn = [(not pd.isna(v)) and v > 0 for v in vals]

        bars = ax.bar(
            positions,
            [v if keep else 0 for v, keep in zip(vals, drawn)],
            width,
            label=sk,
            color=colour,
            yerr=errs_clean if errs_clean else None,
            capsize=3,
            error_kw={"elinewidth": 1, "alpha": 0.7},
        )
        all_tops += [
            bar.get_height() + e for bar, e, keep in zip(bars, errors, drawn) if keep
        ]

        if show_labels:
            for pos, v, keep in zip(positions, vals, drawn):
                if keep:
                    ax.text(
                        pos,
                        v * 1.01,
                        f"{v:{fmt}}",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        rotation=45,
                        clip_on=False,
                    )

    # Expand ylim so error bars and labels don't clip
    # Headroom only for labels that are actually drawn. Reserving it anyway
    # left the tallest bar at a third of the panel on every chart dense enough
    # to have its labels suppressed.
    if all_tops and show_labels:
        ax.set_ylim(top=max(all_tops) * 1.25)

    # ax.bar centres each bar on its position (align="center" is the default),
    # so a group of n spans from the first position to the last and its centre
    # is the midpoint of those. The extra half-width came from assuming
    # align="edge": it put every tick and every value label 0.09 to the right
    # of the group it named, against a bar 0.19 wide.
    centre = width * (n - 1) / 2
    ax.set_xticks(x + centre)
    ax.set_xticklabels(experiments, fontsize=7.5)
    style_axes(ax, grid="y")
    keys_above(ax, ax.get_legend_handles_labels()[0])


def compact_number(value: float) -> str:
    """A number short enough to sit at the end of a bar two inches long.

    ``305902`` is nine characters wide at the tip of a bar in a panel that is
    one third of the page: it either overprints its neighbour or pushes the
    axis out. ``306k`` says the same thing to the precision this figure is
    read at, and the tables carry the digit that got rounded away.

    Each threshold is the value that *prints* at the boundary, not the round
    number beside it: rounding carries, and 999 999 formatted as thousands is
    ``1000k`` — a unit nobody writes, and three characters wider than the
    ``1.0M`` the branch above would have given it.
    """
    magnitude = abs(value)
    if magnitude >= 999_500:
        return f"{value / 1e6:.1f}M"
    # Three significant figures all the way down. Rounding thousands to the
    # unit put 10 545 and 10 029 samples/s on the page as the same "10k" in
    # panels where the bars are visibly different lengths.
    if magnitude >= 1e5:
        return f"{value / 1e3:.0f}k"
    if magnitude >= 9_999.5:
        return f"{value / 1e3:.1f}k"
    if magnitude >= 999.5:
        # Two decimals, not one: below ten thousand a single one leaves two
        # significant figures, and 1667, 1688, 1740 and 1743 samples/s then
        # print as four identical "1.7k" beside four bars of visibly
        # different length — in the panel whose only numeric channel is this
        # label, since the grids carry no per-bar axis.
        return f"{value / 1e3:.2f}k"
    if magnitude >= 99.95:
        return f"{value:.0f}"
    if magnitude >= 9.995:
        return f"{value:.1f}"
    return f"{value:.2f}"


def tick_number(value: float) -> str:
    """:func:`compact_number` for an axis tick, where a trailing zero is noise.

    Stripped by rstrip rather than by suffix: below ten the sibling returns two
    decimals, so removing the one literal ``".0"`` never fired in exactly the
    range this exists for and an axis came out reading ``0  6.00  12  18``.
    """
    if value == 0:
        return "0"
    text = compact_number(value)
    unit = ""
    if text[-1] in "kM":
        text, unit = text[:-1], text[-1]
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text + unit


def metric_panels(
    df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    label: str,
    *,
    metric_mean: str = "mean",
    metric_std: str | None = "std",
) -> plt.Figure | None:
    """One panel per experiment: bars from zero, on the panel's own axis.

    Everything drawn this way spans orders of magnitude across the suite —
    time from 14 s to 1900 s, throughput from 500 to 300 000 samples/s — and
    that used to put the whole campaign on one logarithmic axis. Nothing
    bar-shaped survives there: a bar is a length measured from zero and a log
    axis has no zero, so the bars began wherever the autoscale landed and
    encoded the frame rather than the data. Markers were the honest answer and
    a poor figure: forty dots in a row, with nothing saying which four belong
    to the same workload.

    Small multiples settle both. Each experiment gets a panel and a linear
    axis of its own, so every bar is again a length from zero, and the
    comparison the figure exists for — which strategy wins *this* workload —
    is the one comparison inside a panel. What it gives up is reading absolute
    values across panels, which the shared log axis could not support either.

    Series are drawn top to bottom in the order of the key above, and are not
    named per panel: eleven repetitions of the same four names is the width of
    a column spent on something the colours already say.
    """
    series_col = "series_key" if "series_key" in df.columns else "executor"
    seen = set(df[series_col].unique())
    present = [sk for sk in series_keys if sk in seen]
    if not present or not experiments:
        return None

    n = len(present)
    # How wide the grid is, is a question about the page and not about the
    # data: two of these are stacked as a compile/no-compile pair at text
    # width, so the whole grid has to stay under about half the text block or
    # LaTeX gives the pair a page of its own and empties the one before it.
    # More columns is the cheap way to buy that height back — the panels get
    # narrower, and what a panel needs is a bar and the number at its tip.
    cols = 2 if len(experiments) <= 4 else (3 if len(experiments) <= 6 else 4)
    rows = -(-len(experiments) // cols)
    small = cols >= 4
    # And a ceiling on the result. The height follows the data — the series
    # count and the row count both feed it — and two of these are stacked as a
    # compile/no-compile pair at text width, so an unbounded grid is a pair
    # that outgrows the page. Seven series over nine experiments would reach
    # 4.5 in, i.e. 9.1 in for the pair against a text block of 9.5. Past the
    # ceiling the panels compress, which is the part that degrades gracefully.
    height = min(rows * (0.40 + 0.145 * n) + 0.30, PANEL_GRID_MAX_IN)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(FIG_WIDTH_IN, height),
        squeeze=False,
        layout="constrained",
    )
    flat = [axes[r][c] for r in range(rows) for c in range(cols)]
    for spare in flat[len(experiments) :]:
        spare.axis("off")

    positions = np.arange(n)
    has_std = bool(metric_std) and metric_std in df.columns
    for ax, exp_id in zip(flat, experiments):
        sub = df[df["exp_id"] == exp_id].set_index(series_col)
        values, errors, colours, ys = [], [], [], []
        for y, sk in zip(positions, present):
            if sk not in sub.index:
                continue
            value = sub.loc[sk, metric_mean]
            if pd.isna(value) or value <= 0:
                continue
            spread = sub.loc[sk, metric_std] if has_std else 0.0
            ys.append(y)
            values.append(float(value))
            errors.append(0.0 if pd.isna(spread) else float(spread))
            colours.append(series_colors.get(sk, "#999999"))

        if not values:
            ax.axis("off")
            continue

        ax.barh(
            ys,
            values,
            height=0.68,
            color=colours,
            xerr=errors,
            error_kw={"elinewidth": 0.8, "alpha": 0.6, "capsize": 1.6},
        )
        top = max(v + e for v, e in zip(values, errors))
        for y, value, spread in zip(ys, values, errors):
            ax.text(
                value + spread + top * 0.03,
                y,
                compact_number(value),
                va="center",
                ha="left",
                fontsize=6.0 if small else 6.5,
                color="#3a3a3a",
            )
        # Room for the number at the tip. Without it the longest bar's label
        # is the thing that widens the axes, and every panel ends up with a
        # different amount of air on its right.
        ax.set_xlim(0, top * 1.30)
        # A missing series leaves its slot empty rather than closing the gap:
        # the rows have to mean the same thing in every panel for the key
        # above to identify them.
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks([])
        ax.set_title(exp_id, fontsize=7.5 if small else 8, color="#4a4a4a", pad=3)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=2 if small else 3, min_n_ticks=2))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: tick_number(v)))
        style_axes(ax, grid="x")
        ax.tick_params(labelsize=6.0 if small else 6.5)

    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor=series_colors.get(sk, "#999999"),
            markeredgecolor="white",
            markersize=6,
            label=sk,
        )
        for sk in present
    ]
    keys_above(flat[0], handles)
    fig.supxlabel(label, fontsize=8.5)
    return fig


def _save(
    fig: plt.Figure,
    output_dir: Path,
    fname: str,
    gpu_name: str | None = None,  # kept for call-site compat; unused
    tight_rect: tuple[float, float, float, float] | None = None,
    pad_inches: float = 0.02,
) -> None:
    # A figure that lays itself out constrained must not be told to do it
    # again: matplotlib warns and the second pass discards the first.
    if not isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        fig.tight_layout(rect=tight_rect)
    # bbox_inches so the key strip above the axes lands inside the file.
    # pad_inches: the default 0.1 in on every side widens the file past
    # FIG_WIDTH_IN, and LaTeX then scales the figure — and its type — back
    # down, which is the whole thing drawing at print width was meant to stop.
    # A grid of panels asks for a little more, since there the tight box lands
    # on a panel title and on the bottom row's labels rather than on a margin.
    fig.savefig(output_dir / fname, bbox_inches="tight", pad_inches=pad_inches)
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
    from fugue.figs.i18n import pt

    agg = agg_groups(groups_df, "T_group")
    fig = metric_panels(
        agg, experiments, series_keys, series_colors, pt("wallclock_ylabel")
    )
    if fig is None:
        print("  Skipping wall-clock plot: no series to draw")
        return
    _save(fig, output_dir, "wallclock.png", gpu_name=gpu_name)


def plot_throughput(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    from fugue.figs.i18n import pt

    agg = agg_groups(groups_df, "throughput_group")
    fig = metric_panels(
        agg, experiments, series_keys, series_colors, pt("throughput_ylabel")
    )
    if fig is None:
        print("  Skipping throughput plot: no series to draw")
        return
    _save(fig, output_dir, "throughput.png", gpu_name=gpu_name)


def plot_energy(
    groups_df: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    output_dir: Path,
    gpu_name: str | None = None,
) -> None:
    from fugue.figs.i18n import pt

    agg = agg_groups(groups_df, "energy_group")
    fig = metric_panels(
        agg, experiments, series_keys, series_colors, pt("energy_ylabel")
    )
    if fig is None:
        print("  Skipping energy plot: no series to draw")
        return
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
    from fugue.figs.i18n import pt

    fig = metric_panels(
        agg, experiments, series_keys, series_colors, pt("energy_eff_ylabel")
    )
    if fig is None:
        print("  Skipping energy-efficiency plot: no series to draw")
        return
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
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.3), layout="constrained")
    _bar_plot(
        ax, agg, experiments, series_keys, series_colors, "mean", "std", fmt=".2f"
    )
    from fugue.figs.i18n import pt

    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.6)
    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("speedup_ylabel"))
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

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.3), layout="constrained")
    _bar_plot(
        ax, agg, experiments, other_series, series_colors, "mean", "std", fmt=".2f"
    )
    ax.axhline(y=1.0, color="gray", linestyle="--", alpha=0.6, linewidth=1.0)
    ax.set_xlabel("Experiment")
    ax.set_ylabel(f"T_{ratio_base_executor} / T_other   (>1 → other is faster)")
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

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 3.3), layout="constrained")
    _bar_plot(
        ax, agg, experiments, series_keys, series_colors, "mean", "std", fmt=".1f"
    )
    ax.set_ylim(0, 105)
    ax.axhline(y=100, color="red", linestyle=":", alpha=0.4, linewidth=1)
    from fugue.figs.i18n import pt

    ax.set_xlabel(pt("xlabel_experiment"))
    ax.set_ylabel(pt("gpu_util_ylabel"))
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

    from fugue.figs.i18n import pt

    fig = metric_panels(agg, experiments, series_keys, series_colors, pt("vram_ylabel"))
    if fig is None:
        print("  Skipping VRAM plot: no series to draw")
        return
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
    from fugue.figs.sizes import class_experiments, vram_note

    names = {
        "small": pt("size_small"),
        "medium": pt("size_medium"),
        "large": pt("size_large"),
    }
    sizes = exp_sizes(df)
    labels: dict[str, str] = {}
    for size, name in names.items():
        drawn = sorted(set(df.loc[sizes == size, "exp_id"]))
        # The class as the campaign defines it, not as this figure samples it:
        # two figures drawing different subsets would otherwise disagree about
        # what the same named class costs.
        exps = class_experiments(size, gpu_name) or drawn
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
# the other what it costs somewhere else, the good corner is the bottom left
# one, and the question is which points nobody beats on both. So both carry the
# same furniture — a pale thread joining the points of one experiment, full
# colour on the ones nothing beats on both counts, an arrow at the corner every
# strategy is heading for, and a name on every point.

#: Fill of the region that beats the reference on both axes.
QUADRANT_FACE = "#ecf5ea"
#: Points off the frontier fade back so the frontier reads first.
OFF_FRONT_ALPHA = 0.3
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


#: The thread that joins the points of one experiment. Pale and thin on
#: purpose: it is a handle for the eye, not a claim about the space between
#: two strategies.
LINK_COLOR = "#cfcfcf"

#: Ink for the corner every strategy is trying to reach.
TARGET_COLOR = "#5b8f57"


def link_by_experiment(
    ax: plt.Axes,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    *,
    group_col: str = "exp_id",
) -> None:
    """Join the points of one experiment, for identification and nothing else.

    A scatter of thirty-odd points carries three strategies for each of eleven
    workloads and, without this, no way to tell which three go together short
    of reading every label. The line is sorted along x so it never crosses
    itself, which also stops it from suggesting an order it does not have:
    the segments mean *same experiment*, not *this became that*.
    """
    for _key, grp in df.groupby(group_col):
        if len(grp) < 2:
            continue
        ordered = grp.sort_values(x_col)
        ax.plot(
            ordered[x_col],
            ordered[y_col],
            color=LINK_COLOR,
            lw=0.7,
            alpha=0.85,
            zorder=1,
            solid_capstyle="round",
        )


def mark_target_corner(ax: plt.Axes, text: str) -> None:
    """Say which way is better, as a direction rather than as a threshold.

    Both scatters put cost on one axis and cost on the other, so the corner
    every strategy should be heading for is the bottom left one, and it is the
    same corner on every figure that reads this way. An arrow states that
    without having to claim where "good" starts — which is what a shaded
    region claims, and what only a figure with two comparable axes can.
    """
    ax.annotate(
        "",
        xy=(0.035, 0.035),
        xytext=(0.175, 0.135),
        xycoords="axes fraction",
        textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", color=TARGET_COLOR, lw=1.4, alpha=0.8),
        # Behind the data and behind the names. Drawn on top, the shaft ran
        # through the label of the very point that reached the corner it
        # points at — the arrow is furniture, and furniture loses.
        zorder=2,
    )
    ax.text(
        0.19,
        0.135,
        text,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=6.5,
        style="italic",
        color=TARGET_COLOR,
        zorder=2,
        path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")],
    )


def fit_labels(
    ax: plt.Axes,
    texts: list,
    *,
    pad: float = 3.0,
    axis: Literal["both", "x", "y"] = "both",
) -> None:
    """Widen the frame until every name is inside it.

    The label solver is told to keep its results inside the axes and mostly
    manages, but a cluster it cannot fit spills over the top edge — which is
    how one experiment's name ended up above the panel, joined to its point by
    a leader line crossing the whole figure. Pushing the label back would
    leave that line pointing at where the label used to be; moving the *frame*
    moves the marker, the label and the line together.

    *axis* narrows which limits may move, for a panel whose other axis was
    deliberately sized and must not be widened by a name hanging off an end.
    """
    if not texts:
        return
    box = ax.get_window_extent()
    left = right = bottom = top = 0.0
    for text in texts:
        extent = text.get_window_extent()
        left = min(left, extent.x0 - box.x0 - pad)
        right = max(right, extent.x1 - box.x1 + pad)
        bottom = min(bottom, extent.y0 - box.y0 - pad)
        top = max(top, extent.y1 - box.y1 + pad)
    if not (left or right or bottom or top):
        return
    inverse = ax.transData.inverted()
    x0, y0 = inverse.transform((box.x0 + left, box.y0 + bottom))
    x1, y1 = inverse.transform((box.x1 + right, box.y1 + top))
    if axis in ("both", "x"):
        ax.set_xlim(x0, x1)
    if axis in ("both", "y"):
        ax.set_ylim(y0, y1)


def log_ratio_axis(
    ax: plt.Axes,
    which: str,
    values: pd.Series,
    *,
    mark_one: bool = True,
    ticks: Sequence[float] | None = None,
) -> None:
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
    candidates = RATIO_TICKS if ticks is None else ticks
    ticks = [t for t in candidates if lo * 0.9 <= t <= hi * 1.1]
    # 1x is the origin of a ratio and these figures draw a rule there, so it
    # gets a label even when no point is near it: an unlabelled reference line
    # is a boundary the reader cannot place.
    if mark_one and ticks and 1 not in ticks:
        ticks = sorted(ticks + [1])
        setter = ax.set_xlim if which == "x" else ax.set_ylim
        setter(min(lo, 1.0) * 0.93, max(hi, 1.0) * 1.07)
    if ticks:
        axis.set_ticks(ticks)
        axis.set_ticklabels([f"{t:g}×" for t in ticks])
    else:
        axis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}×"))
    axis.set_minor_formatter(NullFormatter())


def point_label(
    ax: plt.Axes, x: float, y: float, text: str, *, muted: bool
) -> plt.Text:
    """One point's name, outlined so it survives crossing a marker or the shading."""
    return ax.text(
        x,
        y,
        text,
        fontsize=5.5,
        color="#9a9a9a" if muted else "#2b2b2b",
        zorder=5,
        path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")],
    )


def place_labels(
    ax: plt.Axes, texts: list, xs: object, ys: object, *, max_move: int = 30
) -> None:
    """Push the labels off their own markers and off each other.

    The default forces barely move a label, which with one name per point
    leaves them sitting on top of the markers they name. These are strong
    enough to separate a cluster and still short enough that a label stays
    next to its point; anything the solver has to drag further gets a leader
    line. A caller with few labels and room to spare lowers *max_move*: with
    space available the solver flings them, and a name floating in white is
    worse than one slightly overlapping its own marker.
    """
    adjust_text(
        texts,
        x=xs,
        y=ys,
        ax=ax,
        expand=(1.5, 1.8),
        force_text=(0.5, 0.9),
        force_static=(0.3, 0.5),
        max_move=(max_move, max_move),
        # Any label that moved gets a line back to its point. At the default
        # threshold a short move drew none, and in a cluster that is enough to
        # read a name against the marker next to the one it belongs to.
        min_arrow_len=1,
        time_lim=5,
        arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5),
    )


def style_axes(ax: plt.Axes, *, grid: Literal["both", "x", "y"] = "both") -> None:
    """The frame every figure here wears: no box, one rule, grid behind.

    Only the bottom spine survives. A closed rectangle is ink that encodes
    nothing, and the left spine duplicates the leftmost grid line; what the
    reader needs is the baseline the bars or the points sit on. Ticks lose
    their marks and keep their labels, in grey, so the numbers read as
    reference rather than as data.
    """
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    # which="both": a log axis keeps its minor ticks, and at this weight they
    # read as stray dashes along the frame.
    ax.tick_params(which="both", colors=TICK_COLOR, labelsize=7.5, length=0, pad=4)
    ax.grid(axis=grid, color=GRID_COLOR, lw=0.8)
    ax.set_axisbelow(True)


def keys_above(ax: plt.Axes, handles: list) -> None:
    """The key as one frameless strip above the plot, left aligned.

    A boxed column outside the right edge costs a third of the width of a
    figure this wide and puts the key where it is read last. ``loc="outside
    upper left"`` is what makes constrained layout reserve the strip; a legend
    anchored to the axes gets clipped on save instead.
    """
    if not handles:
        return
    fig = ax.figure
    limit = fig.get_window_extent().width
    for ncol in range(len(handles), 0, -1):
        leg = fig.legend(
            handles=_reading_order(handles, ncol),
            loc="outside upper left",
            ncol=ncol,
            frameon=False,
            fontsize=7.5,
            handletextpad=0.3,
            columnspacing=1.8,
            borderaxespad=0,
            labelcolor="#333333",
        )
        # The Agg canvas this module draws on always has a renderer; the base
        # class it is typed as does not promise one.
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        if ncol == 1 or leg.get_window_extent(renderer).width <= limit:
            return
        # Wider than the figure. Left alone it would not be clipped — saving
        # with a tight bounding box widens the *canvas* to fit it, and LaTeX
        # then scales the whole figure down to the column. So it wraps.
        leg.remove()


def _reading_order(handles: list, ncol: int) -> list:
    """Reorder a key so that ``ncol`` columns read left to right, then down.

    Matplotlib fills a multi-column legend column by column, which turns four
    executors over two rows into an order nobody reads. Transposing the list
    puts them back: entry ``k`` lands where the eye expects it. The blanks pad
    the last column so the grid stays rectangular.
    """
    if ncol >= len(handles):
        return handles
    rows = -(-len(handles) // ncol)
    padded: list = [plt.Line2D([0], [0], linestyle="none", label=" ")] * (ncol * rows)
    for index, handle in enumerate(handles):
        row, col = divmod(index, ncol)
        padded[col * rows + row] = handle
    return padded


def figure_note(fig: plt.Figure, text: str) -> None:
    """A line under the axes for what the marks mean.

    Encodings that are not obvious — what a faded point is, what the line
    joins — belong on the figure rather than only in the caption: a reader
    who has to leave the figure to know whether pale means "worse" or
    "discarded" has already guessed.
    """
    note = fig.supxlabel(text, fontsize=6, color=NOTE_COLOR, x=0.01, ha="left")
    # And it wraps rather than run off the canvas: a note wider than the
    # figure is what a tight bounding box turns into a wider file, which LaTeX
    # answers by scaling the figure down.
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    # The note is inset from the left edge, so the room it has is the figure
    # less that inset — measuring against the full width let a line end a
    # couple of points past the frame, and a tight bounding box answers that
    # by widening the file.
    limit = fig.get_window_extent().width * 0.97
    width = len(text)
    while note.get_window_extent(renderer).width > limit and width > 20:
        width = int(width * 0.9)
        note.set_text("\n".join(textwrap.wrap(text, width)))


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

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 4.4), layout="constrained")
    ax.axhline(1.0, color="0.72", lw=0.9, ls="--", zorder=1)
    ax.axvline(1.0, color="0.72", lw=0.9, ls="--", zorder=1)
    ax.scatter([1.0], [1.0], marker="*", s=110, color="#444444", zorder=4)
    ax.annotate(
        pt("evram_baseline"),
        (1.0, 1.0),
        textcoords="offset points",
        xytext=(10, 8),
        fontsize=6,
        color="#444444",
        zorder=6,
    )

    # Which points nobody beats on both axes — computed inside each
    # experiment, never across the suite.
    #
    # A Pareto front only means something over alternatives for one decision,
    # and the decision here is which executor runs a given experiment; the
    # experiment itself is not something anybody chooses. A single front over
    # all 33 points crossed workloads: it put E03's unified model on the
    # frontier at 1.4x its own energy, purely because nothing else used less
    # relative memory, and the segments between its vertices joined runs of
    # different experiments — a curve nobody can move along.
    #
    # The frontier is not drawn as a line here — eleven dotted paths of three
    # points each over a cloud of 33 is a hatch pattern. What survives of it
    # is the emphasis: full colour for a point no sibling beats on memory
    # *and* energy, faded for one that is beaten on both.
    front = set()
    for _exp_id, grp in df.groupby("exp_id"):
        front.update(pareto_front(grp, "x", "y"))

    # The pale thread is a different thing from the frontier: it says which
    # points belong to the same workload, and only that.
    link_by_experiment(ax, df, "x", "y")

    labels: list = []
    for idx, r in df.iterrows():
        on_front = idx in front
        ax.scatter(
            r["x"],
            r["y"],
            color=EXECUTOR_COLORS.get(r["executor"], "#999999"),
            marker=SIZE_MARKERS.get(r["size"], "D"),
            s=34,
            alpha=1.0 if on_front else OFF_FRONT_ALPHA,
            edgecolors="white",
            linewidths=0.9,
            zorder=3,
        )
        # Every point is named, as in the reference chart. The label carries
        # the experiment only: colour already says which executor drew it, and
        # repeating that in text is what made the earlier version unreadable.
        labels.append(point_label(ax, r["x"], r["y"], r["exp_id"], muted=not on_front))

    # Both axes are ratios to the run's own baseline, so both are logarithmic:
    # the natural origin of a ratio is 1 rather than 0, and 2x and 0.5x are
    # the same distance from it — on a linear axis an overshoot to 1.4x looks
    # larger than a saving to 0.7x, which is the same factor. (SIGPLAN's
    # empirical evaluation checklist asks for log scales on normalised data
    # for exactly this reason.)
    log_ratio_axis(ax, "x", df["x"])
    log_ratio_axis(ax, "y", df["y"])

    place_labels(ax, labels, df["x"].values, df["y"].values)
    fit_labels(ax, labels)
    # After the frame has stopped moving: the shading is painted out to the
    # edges and freezes the limits, so anything that widens them has to have
    # happened already.
    #
    # Below the baseline on both axes is less memory *and* less energy than
    # running the same jobs one at a time. It is drawn whether or not anything
    # reached it — the corner is where every strategy is trying to get to, and
    # a reader who cannot see the target cannot see that nothing hit it.
    shade_quadrant(ax, (None, 1.0), (None, 1.0))
    mark_target_corner(ax, pt("corner_better"))

    present = [e for e in executors if e in df["executor"].unique()]
    handles = [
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
        for e in present
    ]
    size_labels = _size_labels(df, gpu_name)
    handles += [
        plt.Line2D(
            [0],
            [0],
            marker=SIZE_MARKERS[s],
            linestyle="none",
            markerfacecolor="#8a8a8a",
            markeredgecolor="white",
            markersize=6,
            label=size_labels[s],
        )
        for s in ("small", "medium", "large")
        if s in exp_sizes(df).unique()
    ]
    keys_above(ax, handles)

    ax.set_xlabel(pt("evram_xlabel"), fontsize=8.5, labelpad=6)
    ax.set_ylabel(pt("evram_ylabel"), fontsize=8.5, labelpad=6)
    style_axes(ax)
    figure_note(fig, pt("evram_note"))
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

    The good corner is the **bottom left**: utilisation is not a goal, it is
    what the time achieved cost in occupancy, so at equal time the strategy
    that occupies the device less is the better one. This said "bottom-right,
    high GPU utilization" while the code computed the frontier with
    ``x_lower_better=True`` — the reading the figure is written to refute.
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

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 4.6), layout="constrained")

    # ── One thread per experiment ─────────────────────────────────────────
    #
    # The line joins the points of one experiment and says nothing else. It
    # was a dotted Pareto frontier for a while, which is a stronger claim than
    # a reader takes it for: a segment between two vertices is not a path
    # anybody can move along, and the same ink then had to carry both "these
    # belong together" and "these are the ones worth considering". The second
    # of those survives as the emphasis — full colour for a point no sibling
    # beats on time *and* occupancy — computed per experiment, never across
    # them: the vertical axis is relative to each experiment's own baseline,
    # so a point of E06 and one of E11 are not comparable.
    front_idx: set = set()
    for _exp_id, sub in scatter_df.groupby("exp_id"):
        front_idx.update(pareto_front(sub, "gpu_util_mean", "T_group"))
    link_by_experiment(ax, scatter_df, "gpu_util_mean", "T_group")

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
            s=34,
            alpha=1.0 if on_front else OFF_FRONT_ALPHA,
            zorder=3,
            edgecolors="white",
            linewidths=0.9,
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
    # Both limits are set before the labels are placed, never after: the
    # solver works against the frame in force when it runs, and moving it
    # afterwards carries every name it parked near an edge straight out of the
    # panel.
    ax.set_ylim(lo * 0.88, hi * 1.08)
    ax.set_xlim(left=0)

    place_labels(
        ax,
        _label_texts,
        scatter_df["gpu_util_mean"].values,
        scatter_df["T_group"].values,
    )
    # Only y. The x axis is a percentage of one device and was set to start at
    # zero on purpose; letting a name widen it drew a utilisation frame that
    # ran past 100 %.
    fit_labels(ax, _label_texts, axis="y")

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
            markersize=6,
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
            markerfacecolor="#8a8a8a",
            markeredgecolor="white",
            markersize=6,
            label=size_labels[s],
        )
        for s in present_sizes
    ]

    from fugue.figs.i18n import pt

    keys_above(ax, exec_handles + size_handles)

    ax.set_xlabel(pt("scatter_xlabel"), fontsize=8.5, labelpad=6)
    ax.set_ylabel(pt("scatter_ylabel"), fontsize=8.5, labelpad=6)
    style_axes(ax)
    figure_note(fig, pt("scatter_note"))
    # The bottom-left corner is marked with an arrow and not with a shaded
    # rectangle, unlike the energy-vs-VRAM figure. A shaded region claims
    # where "good" starts, and that needs both axes measured against the same
    # reference; here only the vertical one is — time is relative to each
    # experiment's own baseline, occupancy is an absolute percentage of one
    # device. A rectangle would have to pick one occupancy threshold for every
    # experiment, and whichever it picks is wrong for most of them: drawn at
    # the highest baseline occupancy of the set (58.5 %) it called E06's Ray
    # run "attractive" at 50.8 % while E06's own baseline sits at 9.3 %. The
    # direction survives that objection — less time at less occupancy is
    # better for every experiment on the figure — so the direction is what
    # gets drawn.
    mark_target_corner(ax, pt("corner_better"))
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
