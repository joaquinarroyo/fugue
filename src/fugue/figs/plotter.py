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
import colorsys
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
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
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter

from fugue.core.executors import (
    baseline_slug,
    executor_colors,
    executor_labels,
    executor_markers,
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

#: Height of a figure, in inches, and one number for the whole package. Every
#: figure here is drawn at the same size, so that two of them side by side in
#: the document are two readings of the same picture rather than two pictures.
#: 3.3 in is what the bar charts have always been, and it is the height at
#: which a group of seven bars is still seven bars rather than a comb: the
#: shorter figures were the ones that read worst.
FIG_HEIGHT_IN = 3.3

# ── Bar grammar ──────────────────────────────────────────────────────────────
#
# One rule, no clause that begins with "unless":
#
#   Bars stand up. The category goes on the horizontal axis, the series in the
#   key above, and the value is read off the vertical axis.
#
# That is `_bar_plot` — every metric, a group of bars per experiment —
# `figs/gen_quality.py` and the feature ladder in
# `figs/gen_features.py`, which was the last one lying down: its
# configurations are named under their own bars, tilted, which costs less than
# the second orientation cost the reader.
#
# Every bar carries its own value, abbreviated: `1.67k`, `455k`, `1.2M`
# (`compact_number`, three significant figures). What the crowd changes is how
# the number is set and not whether it is there — at print width forty bars
# leave about eight points each, less than "10.5k" is wide, so past two dozen
# bars the labels stand on their side and cost their line height instead of
# their length. They matter most exactly where they are hardest to fit: on a
# logarithmic axis, where the eye cannot read a length off the frame.
#
# It used to be "a bar lies down when it carries its own name beside it", and
# the result was three bar languages in one document.

#: How far the experiments may spread before the shared axis goes logarithmic.
#: Under it a linear axis reads fine; over it the campaign is two bars and nine
#: hairlines — E06 runs at 455 000 samples/s and E11 at 526, and on a linear
#: axis nine of the eleven experiments are a pixel tall.
LOG_SPREAD = 20.0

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
EXECUTOR_MARKERS = executor_markers()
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


def has_feature_signature(groups: pd.DataFrame) -> pd.Series:
    """Which rows were run by an executor that declares features.

    "The row carries a signature" was written out in three places. Empty is
    the test, not blank: a cell of spaces is a malformed signature, and the
    reader that drops all but the fullest configuration has to compare it
    and discard it rather than read it as a run that declares no features
    and keep it beside the one it duplicates.

    Results with no ``features`` column at all are somebody else's campaign,
    and the answer there is no row rather than a KeyError.
    """
    if "features" not in groups.columns:
        return pd.Series(False, index=groups.index)
    return groups["features"].notna() & (groups["features"].astype(str) != "")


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
    through untouched. The sweep figures are the one report that wants the
    other configurations, and they are the ones that do not call this.
    """
    if "features" not in groups.columns:
        return groups, individual
    signed = has_feature_signature(groups)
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


def shades_of(color: str, n: int) -> list[str]:
    """*n* readable variants of *color*, same hue and saturation.

    Only the lightness moves, and inside a band that keeps every shade a bar
    on white paper: too light and it disappears against the grid, too dark and
    two of them stop being distinguishable. The point is that the family still
    reads as one executor.
    """
    if n == 1:
        return [color]
    h, lightness, sat = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(color))
    lo = max(0.30, lightness - 0.15)
    hi = min(0.76, lightness + 0.15)
    return [
        matplotlib.colors.to_hex(
            colorsys.hls_to_rgb(h, lo + (hi - lo) * i / (n - 1), sat)
        )
        for i in range(n)
    ]


def make_series_palette(series_keys: list[str], group_by: list[str]) -> dict[str, str]:
    """
    Return a colour mapping for each series key.

    Every series keeps the colour of the executor it belongs to. A series is
    an executor plus whatever tells its runs apart -- in HPO, the scheduler --
    so the four Ray series come out as shades of Ray rather than as four
    unrelated hues.

    Compound grouping used to cycle ``tab10`` over every key, which repainted
    the baseline, MPS and the unified model in the HPO figures: the same three
    executors carried one colour in the base figures and another two pages
    later, and the four Ray schedulers looked like four more executors.

    A key that names no declared executor -- grouping by compile alone, say --
    still falls back to the categorical map, and one that names an executor
    without a colour falls back to grey.
    """
    label_to_color = {EXECUTOR_LABELS.get(e, e): c for e, c in EXECUTOR_COLORS.items()}

    if group_by == ["executor"]:
        return {sk: label_to_color.get(sk, "#999999") for sk in series_keys}

    def executor_of(series_key: str) -> str:
        """The declared label this key starts with, longest first.

        Longest, so "Modelo Unificado" is not read as a variant of a "Modelo"
        executor if one is ever registered.
        """
        named = [
            label
            for label in label_to_color
            if series_key == label or series_key.startswith(f"{label} (")
        ]
        return max(named, key=len) if named else ""

    families: dict[str, list[str]] = {}
    for sk in series_keys:
        families.setdefault(executor_of(sk), []).append(sk)

    cmap = matplotlib.colormaps["tab10"]
    palette: dict[str, str] = {}
    for label, keys in families.items():
        if not label:
            for sk in keys:
                palette[sk] = matplotlib.colors.to_hex(cmap(series_keys.index(sk) % 10))
            continue
        for sk, shade in zip(keys, shades_of(label_to_color[label], len(keys))):
            palette[sk] = shade
    return {sk: palette[sk] for sk in series_keys}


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


def compute_speedup(
    groups_df: pd.DataFrame, reference: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Add 'speedup' column relative to seq baseline (per exp_id).

    Returns df unchanged (without 'speedup') if no seq rows are present.

    *reference* is where the sequential run comes from, when that is not
    *groups_df* itself. A figure that draws both compile configurations at once
    needs **one** denominator for all of them: matched by configuration, the
    two baseline bars are both 1 by construction and the compile factor is the
    one thing the reference cannot show. Fixed at the sequential run that did
    not compile, every bar on the figure — the baseline's own included — is a
    multiple of the same measurement.
    """
    if BASELINE not in groups_df["executor"].unique():
        return groups_df.copy()
    df = groups_df.copy()
    ref = df if reference is None else reference
    seq_T = (
        ref[ref["executor"] == BASELINE]
        .groupby("exp_id")["T_group"]
        .mean()
        .rename("T_seq")
    )
    df = df.merge(seq_T, on="exp_id", how="left")
    df["speedup"] = df["T_seq"] / df["T_group"]
    return df


# ── Plotting helpers ─────────────────────────────────────────────────────────


#: Wrapping the groups over more rows buys width and pays for it in row
#: height: the figure stays at :data:`FIG_HEIGHT_IN`, always. It was tried the
#: other way — a taller figure per extra row — and the document answered: at
#: 4.2 in a compile/no-compile pair stops sharing a page with text, which cost
#: two pages and three half-empty ones; at 3.5 in the speedup pair cost one
#: more. At the house height nothing moves, because nothing is a different
#: size than it was.

#: The number over a bar, in points: as large as the house sets a tick, and
#: never smaller than this. Below five points a figure printed at natural size
#: stops being readable, and the answer is fewer bars per row rather than
#: smaller type — see :func:`fit_bar_labels`.
LABEL_PT_MAX = 7.0
LABEL_PT_MIN = 5.0

#: White between two neighbouring labels, in inches. Not "do they overlap" —
#: `2.31 2.54 2.31` with a hair between them is legible and reads as one
#: number three times as long. A twentieth of an inch is about the width of the
#: space in the type the labels are set in, which is the least that reads as a
#: gap on the page.
LABEL_GAP_IN = 0.05


def fit_bar_labels(ax: plt.Axes) -> float:
    """Set the value labels as large as they can be without touching.

    Returns the size used, or 0 when even :data:`LABEL_PT_MIN` leaves two of
    them overlapping — which is the caller's cue to wrap the groups over
    another row.

    Overlap is asked of the drawn boxes rather than computed from the bar
    pitch: two labels side by side at very different heights do not collide,
    and on a logarithmic axis that is most of them. The alternative is what
    this replaced — a font size and a row count chosen by looking at one
    figure, which is how "5.5 pt over two rows" ends up in the code.
    """
    if not ax.texts:
        return 0.0
    fig = ax.figure
    for size in (7.0, 6.5, 6.0, 5.5, LABEL_PT_MIN):
        for text in ax.texts:
            text.set_fontsize(size)
        fig.canvas.draw()
        # The Agg canvas this module draws on always has a renderer; the base
        # class it is typed as does not promise one.
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        boxes = [t.get_window_extent(renderer) for t in ax.texts]
        pad = LABEL_GAP_IN * fig.dpi
        if not any(
            a.expanded(1.0, 1.0).overlaps(b.padded(pad))
            for i, a in enumerate(boxes)
            for b in boxes[i + 1 :]
        ):
            return size
    for text in ax.texts:
        text.remove()
    return 0.0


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
    keys: list | None = None,
) -> None:
    """Draw one grouped series-per-experiment chart on *ax*.

    Bars, on a linear axis, always. A bar encodes its value as a length
    measured from zero, so it can only be drawn where zero is on the frame.
    A logarithmic axis was tried and the bars then started wherever the
    autoscale landed, which drew a run at 197 s against one at 289 s — a ratio
    of 0.68 — at a quarter of its height; the answer of the day was to swap
    them for markers, honest and unreadable.

    Every metric is drawn here now: wall-clock, throughput, energy, efficiency
    and VRAM used to get a panel each, a second chart language for the same
    data. What one shared axis costs on a metric that spans two orders of
    magnitude is that the small experiments sit near the floor — which is what
    the campaign looks like, and the axis says so.

    *df* must have a ``series_key`` column identifying each plot series.
    """
    series_col = "series_key" if "series_key" in df.columns else "executor"
    # Drawn in the order of the key above, which is :func:`key_rank`'s and not
    # the caller's: the bars and the names of the bars cannot be allowed to
    # disagree, and the key is the one a reader carries between figures.
    present = sorted(
        (sk for sk in series_keys if sk in df[series_col].unique()), key=key_rank
    )
    n = len(present)
    # Every bar carries its value, abbreviated: `1.67k`, `455k`, `1.2M`. How
    # large the number is set is not decided here — :func:`fit_bar_labels`
    # measures what was drawn and shrinks it to the room between two bars.
    x = np.arange(len(experiments))
    width = 0.92 / max(n, 1)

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

        ax.bar(
            positions,
            [v if keep else 0 for v, keep in zip(vals, drawn)],
            width,
            label=sk,
            color=colour,
            yerr=errs_clean if errs_clean else None,
            capsize=3,
            error_kw={"elinewidth": 1, "alpha": 0.7},
        )
        all_tops += [v + e for v, e, keep in zip(vals, errors, drawn) if keep]

        if show_labels:
            for pos, v, e, keep in zip(positions, vals, errors, drawn):
                if keep:
                    # Offset in points rather than a factor on the value: the
                    # gap above the bar has to be the same on a linear axis and
                    # on a logarithmic one, and `v * 1.01` is a hair on one and
                    # a centimetre on the other. It also has to clear the error
                    # bar, which is drawn from the same tip.
                    ax.annotate(
                        compact_number(v),
                        (pos, v + (e or 0.0)),
                        textcoords="offset points",
                        xytext=(0, 3),
                        ha="center",
                        va="bottom",
                        fontsize=LABEL_PT_MAX,
                        rotation=0,
                        color="#3a3a3a",
                        annotation_clip=False,
                    )

    # Room above the tallest bar for its own label.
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
    keys_above(ax, keys if keys is not None else ax.get_legend_handles_labels()[0])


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


@dataclass(frozen=True)
class Scale:
    """One vertical scale, detached from the figure that will carry it.

    Separating it from the drawing is what lets it be measured over exactly the
    rows a figure draws, and what makes the rule below testable without
    rendering anything.
    """

    log: bool
    bottom: float
    top: float
    #: Distance between ticks, when the scale picked a round one. ``None``
    #: leaves the locator to matplotlib, which is right for a logarithmic axis.
    step: float | None = None

    def apply(self, ax: plt.Axes) -> None:
        if self.log:
            ax.set_yscale("log")
        ax.set_ylim(self.bottom, self.top)
        if self.step:
            ax.yaxis.set_major_locator(MultipleLocator(self.step))


#: Room over the tallest bar for the number that sits on it, before the top is
#: rounded up to a tick. The rounding usually adds more; this is the floor.
LABEL_HEADROOM = 1.08

#: How many ticks a linear axis may carry. Under four the frame says nothing
#: between its ends; over eight, a 3.3 in figure crowds them.
TICK_RANGE = (4, 8)

#: Round distances between ticks, as a factor on a power of ten. Ordered by
#: preference, which breaks ties between two steps that waste the same room:
#: an axis counting in halves reads better than one counting in 2.5s.
STEP_FACTORS = (1.0, 2.0, 5.0, 2.5)


def nice_top(highest: float) -> tuple[float, float]:
    """Where a linear axis ends, and how far apart its ticks are.

    The top used to be the tallest bar plus a flat 25 %, which lands wherever
    the data happens to leave it: a figure whose bars reached 2.29 got an axis
    to 7.4 and spent two thirds of the panel on nothing. The rule now is the
    one anybody drawing an axis by hand would use — stop at the first round
    number above the tallest bar, leaving room for the number printed on it.

    Every round step within a decade of the data is tried, and the one that
    ends the axis *soonest* wins, provided it leaves between four and eight
    ticks. Choosing the step first and rounding afterwards overshoots: for a
    campaign topping out at 5.78 the natural step is 2, which ends the axis at
    8, while a step of 1 ends it at 7 and reads the same.

    Returned together because they are one decision: the top has to *be* a
    tick, or the frame ends between two of them.
    """
    if not math.isfinite(highest) or highest <= 0:
        return 1.0, 0.5
    target = highest * LABEL_HEADROOM
    decade = math.floor(math.log10(target))
    candidates = []
    for exponent in (decade - 2, decade - 1, decade):
        for rank, factor in enumerate(STEP_FACTORS):
            step = factor * 10.0**exponent
            top = math.ceil(target / step) * step
            if TICK_RANGE[0] <= round(top / step) <= TICK_RANGE[1]:
                candidates.append((top, rank, step))
    if not candidates:
        return target, 0.0
    top, _rank, step = min(candidates)
    return top, step


def metric_scale(agg: pd.DataFrame, *, top: float | None = None) -> Scale:
    """The scale *agg* asks for: linear, unless it does not fit on one.

    The threshold is :data:`LOG_SPREAD` and it is asked of the data, not
    decided per figure: throughput across the eleven base experiments spans
    215x, and drawn linearly nine of them are a hairline under E05 and E06.
    Speedup, utilisation and the ratios never come near it and stay linear.

    What a logarithmic axis costs is that a bar's *length* stops being its
    value — the axis has no zero, so the bars start where the frame does. What
    it buys is that every experiment is visible and the comparison the figure
    exists for, which strategy wins *this* workload, is back on the page. The
    tip is what to read, and the ticks say so.

    *top* is a ceiling the metric itself knows about — 105 % for a utilisation
    that cannot pass 100 — and it applies to the linear case only, which is the
    only case that reaches it.
    """
    spread = agg["mean"] + agg.get("std", 0).fillna(0)
    values = agg.loc[agg["mean"] > 0, "mean"]
    if values.empty or values.max() / values.min() <= LOG_SPREAD:
        if top is not None:
            return Scale(log=False, bottom=0.0, top=top)
        ceiling, step = nice_top(float(spread.max()))
        return Scale(log=False, bottom=0.0, top=ceiling, step=step)
    # The top is where the tallest label ends, not where the tallest bar does:
    # a number set on its side is as tall as it is long, and on a log axis that
    # is a factor rather than a distance. Two and a half is about a third of a
    # decade, which is what "455k" at 6 pt takes on a figure this tall.
    return Scale(
        log=True, bottom=float(values.min()) * 0.55, top=float(values.max()) * 2.5
    )


def _relative_to_baseline(
    agg: pd.DataFrame, reference_key: str | None = None
) -> pd.DataFrame:
    """Divide every series by the baseline of its own experiment.

    The deviation travels with it: a ratio of means is what the bar shows, and
    the spread it carries has to be on the same scale as the bar or the whisker
    means something else. An experiment with no baseline row drops out — there
    is nothing to divide by, and a bar of NaN reads as a missing measurement
    rather than as a missing reference.

    *reference_key* names which drawn series is that baseline, for a figure
    whose series are more than the executor: with the compile factor inside the
    panel the baseline appears twice, and only the run that did not compile is
    the reference the whole figure is read against.
    """
    base = agg[agg["series_key"] == (reference_key or EXECUTOR_LABELS.get(BASELINE))]
    reference = base.set_index("exp_id")["mean"]
    out = agg.copy()
    divisor = out["exp_id"].map(reference)
    out["mean"] = out["mean"] / divisor
    if "std" in out.columns:
        out["std"] = out["std"] / divisor
    return out.dropna(subset=["mean"])


def crossed_keys(
    strategies: list[tuple[str, str]], levels: list[tuple[str, str]]
) -> list:
    """A key for a figure whose series are two factors crossed.

    Eight compound names — "Modelo Unificado (sin compilar)" and its seven
    siblings — take three lines above a 3.3 in figure and leave the figure two
    thirds of itself. Naming the factors separately is one line: the strategies
    by colour, the two configurations by shade. What the reader has to learn is
    that the pale bar of a pair is the compiled one, which is a sentence rather
    than eight names.

    The shade swatches carry no hue on purpose. They stand for a lightness that
    every colour in the figure applies to itself, and drawn in one strategy's
    colour they would read as that strategy.
    """
    from matplotlib.patches import Patch

    return [Patch(facecolor=colour, label=name) for name, colour in strategies + levels]


def _metric_rows(experiments: list[str], rows: int) -> list[list[str]]:
    """The experiments split into *rows* runs of consecutive groups."""
    per_row = -(-len(experiments) // rows)
    return [experiments[i : i + per_row] for i in range(0, len(experiments), per_row)]


def _draw_metric(
    agg: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    label: str,
    rows: int,
    fmt: str,
    reference: float | None,
    scale: Scale,
    keys: list | None,
) -> tuple[plt.Figure, bool]:
    """One figure with *rows* rows of groups, or None if the numbers do not fit.

    Every row shares one axis — the scale is what makes the rows comparable —
    and the value labels are set at one size across the figure, the smallest
    any row could take.
    """
    chunks = _metric_rows(experiments, rows)
    fig, axes = plt.subplots(
        len(chunks),
        1,
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    flat = [row[0] for row in axes]
    for ax, chunk in zip(flat, chunks):
        _bar_plot(
            ax,
            agg,
            chunk,
            series_keys,
            series_colors,
            "mean",
            "std",
            fmt=fmt,
            keys=keys,
        )
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: tick_number(v)))
        if reference is not None:
            # The line every bar is read against — the baseline at 1, the
            # device at 100 % — behind the bars and on every row.
            ax.axhline(y=reference, color="gray", linestyle="--", alpha=0.6, zorder=0)
    # One key for the figure, not one per row: the rows are one chart.
    for legend in list(fig.legends)[1:]:
        legend.remove()

    # One scale for the figure, from every row rather than from the last one to
    # draw. `_bar_plot` reserves headroom over the tallest bar it was handed,
    # and with the rows sharing an axis that left the whole figure scaled to
    # its final row: on the HPO VRAM pair the bars of the first row ran out
    # through the top of the frame.
    scale.apply(flat[0])  # shared, so the first sets all of them

    # The axis labels first, the fitting after. Constrained layout gives the
    # left strip to the y label and the bottom one to the x label, which
    # narrows the axes — measuring the labels before that is measuring a
    # figure that is about to change, and the numbers then overlap in the file
    # while fitting in the measurement.
    from fugue.figs.i18n import pt

    flat[-1].set_xlabel(pt("xlabel_experiment"))
    fig.supylabel(label, fontsize=8.5)

    sizes = [fit_bar_labels(ax) for ax in flat]
    if all(sizes):
        for ax in flat:
            for text in ax.texts:
                text.set_fontsize(min(sizes))
    else:
        # All or none. `fit_bar_labels` clears the row it could not fit, which
        # on a figure whose other rows did fit ships one row of numbers and two
        # without — and a reader who finds values over E09 and none over E01
        # reads that as a property of E01. Eight series over eleven
        # experiments is where this started happening.
        for ax in flat:
            for text in list(ax.texts):
                text.remove()
    return fig, all(sizes)


def _metric_figure(
    agg: pd.DataFrame,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    label: str,
    output_dir: Path,
    fname: str,
    gpu_name: str | None = None,
    fmt: str = ".1f",
    reference: float | None = None,
    top: float | None = None,
    keys: list | None = None,
) -> None:
    """The house bar chart: one axis, a group of bars per experiment.

    Every metric is drawn this way — wall-clock, throughput, energy, energy
    efficiency, VRAM, speedup, utilisation — so that two figures read side by
    side are two readings of one picture. They used to be small multiples, a
    panel per experiment with its own axis, which is a second chart language
    for the same data.

    How many rows of groups it takes is not a decision, it is what the numbers
    over the bars need: eleven experiments by four strategies is forty-four
    labels along 5.8 inches, and "10.7k" set at a readable size does not fit in
    the eighth of an inch that leaves per bar. So the figure is drawn again
    with the groups wrapped over two rows, and again over three, until the
    labels fit — the rows sharing one axis, because the scale is what makes
    them comparable.

    What one shared axis costs is what it always cost: a metric that spans two
    orders of magnitude across the suite puts the small experiments near the
    floor. :func:`metric_scale` answers that with a logarithmic scale, and the
    labels are then the only exact numbers on the figure.

    One figure now carries both compile configurations, so the scale is one
    scale and there is nothing to keep in step with anything else: what used to
    be a pair of panels sized on their own numbers — 3.58 in (a) against 2.93
    in (b) on the HPO speedup — is a single axis both halves of the factor are
    drawn on.
    """
    if agg.empty or not experiments:
        print(f"  Skipping {fname}: no series to draw")
        return
    # Measured over the rows this figure draws and not over everything the
    # caller aggregated. A comparison split into figures — `base` is drawn a
    # size class at a time — hands the same frame to each of them, and scaled
    # on all of it the large-model figure got the small-model figure's ceiling:
    # bars reaching 2.29 under an axis to 7.4.
    drawn = agg[agg["exp_id"].isin(experiments)]
    if drawn.empty:
        print(f"  Skipping {fname}: no series to draw")
        return
    scale = metric_scale(drawn, top=top)
    for rows in (1, 2, 3):
        fig, fitted = _draw_metric(
            agg,
            experiments,
            series_keys,
            series_colors,
            label,
            rows,
            fmt,
            reference,
            scale,
            keys,
        )
        # Three rows and still no room is a figure that goes without its
        # numbers rather than one that does not get drawn: the axis and the
        # tables carry the values either way.
        if fitted or rows == 3:
            _save(fig, output_dir, fname, gpu_name=gpu_name)
            return
        plt.close(fig)


@dataclass(frozen=True)
class MetricInput:
    """The rows a bar figure draws, and the reference its ratios are taken against.

    The reference is a field rather than an assumption because the figures draw
    both compile configurations at once. A ratio matched *within* a
    configuration makes the baseline 1 in both of them by construction, and the
    compile factor becomes the one thing the reference cannot show. Fixed
    instead at the runs that did not compile, every bar — the baseline's own
    included — is a multiple of the same measurement, and the figure reports
    what compiling did to the reference too.
    """

    groups: pd.DataFrame
    individual: pd.DataFrame
    executors: list[str]
    #: Rows whose sequential runs every ratio is divided by. ``None`` means
    #: *groups* itself, which is right for a frame that is already one
    #: configuration.
    reference: pd.DataFrame | None = None
    #: Series key that reference carries on the drawn figure, for the metrics
    #: that divide by a drawn series rather than by a column.
    reference_key: str | None = None


def _agg_wallclock(mi: MetricInput) -> pd.DataFrame:
    return agg_groups(mi.groups, "T_group")


def _agg_throughput(mi: MetricInput) -> pd.DataFrame:
    return agg_groups(mi.groups, "throughput_group")


def _agg_energy(mi: MetricInput) -> pd.DataFrame:
    return agg_groups(mi.groups, "energy_group")


def _agg_energy_efficiency(mi: MetricInput) -> pd.DataFrame:
    df = mi.groups.copy()
    df["samples_per_j"] = df["total_samples"] / df["energy_group"].replace(0, np.nan)
    series_col = "series_key" if "series_key" in df.columns else "executor"
    agg = (
        df.groupby(["exp_id", series_col])["samples_per_j"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )
    # Relative to each experiment's own baseline, like the speedup it is read
    # beside. Absolute, samples/J spans 1900x across the suite — E11 trains a
    # ResNet-50 at 8 samples/J and E06 fifteen MLPs at 15 000 — which put the
    # figure on a logarithmic axis to say something the chapter never argues:
    # what it argues, in these words, is "the unified model spends 45 % of the
    # sequential energy against 71 % for MPS". That is this figure. The
    # magnitude is in the tables.
    return _relative_to_baseline(agg, mi.reference_key)


def _agg_speedup(mi: MetricInput) -> pd.DataFrame:
    if BASELINE not in mi.groups["executor"].unique():
        return pd.DataFrame()
    df = compute_speedup(mi.groups, mi.reference)
    if "speedup" not in df.columns:
        return pd.DataFrame()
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
    return agg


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

    _metric_figure(
        agg,
        experiments,
        other_series,
        series_colors,
        f"T_{ratio_base_executor} / T_other   (>1 → other is faster)",
        output_dir,
        f"ratio_vs_{ratio_base_executor}.png",
        reference=1.0,
    )


def _agg_gpu_util(mi: MetricInput) -> pd.DataFrame:
    gpu_df = build_gpu_util_df(mi.groups, mi.individual, mi.executors)
    if gpu_df.empty or gpu_df["gpu_util_mean"].isna().all():
        return pd.DataFrame()

    series_col = "series_key" if "series_key" in gpu_df.columns else "executor"
    return (
        gpu_df.groupby(["exp_id", series_col])["gpu_util_mean"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )


def _agg_vram(mi: MetricInput) -> pd.DataFrame:
    vram_df = build_vram_df(mi.groups, mi.individual, mi.executors)
    if vram_df.empty or vram_df["vram_peak_mb"].isna().all():
        return pd.DataFrame()

    series_col = "series_key" if "series_key" in vram_df.columns else "executor"
    return (
        vram_df.groupby(["exp_id", series_col])["vram_peak_mb"]
        .agg(mean="mean", std="std")
        .reset_index()
        .rename(columns={series_col: "series_key"})
    )


@dataclass(frozen=True)
class Metric:
    """One bar figure of the standard set: what to aggregate, and how to draw it.

    The seven used to be seven functions that each computed their numbers and
    immediately drew them, from one compile configuration at a time. Naming
    them in a table is what lets the driver hand all of them the same
    :class:`MetricInput` — both configurations, one reference — instead of
    calling seven signatures twice each.
    """

    fname: str
    #: :mod:`fugue.figs.i18n` key of the y-axis label, resolved at draw time so
    #: that ``--lang`` still decides it.
    label_key: str
    aggregate: Callable[[MetricInput], pd.DataFrame]
    #: The line every bar is read against — the baseline at 1, the device at
    #: 100 % — or nothing, for a metric with no such rule.
    reference: float | None = None
    #: A ceiling the metric itself knows about, past which no bar can go.
    top: float | None = None


#: The standard set, in the order it is drawn.
METRICS: tuple[Metric, ...] = (
    Metric("wallclock.png", "wallclock_ylabel", _agg_wallclock),
    Metric("throughput.png", "throughput_ylabel", _agg_throughput),
    Metric("energy.png", "energy_ylabel", _agg_energy),
    Metric(
        "energy_efficiency.png",
        "energy_eff_rel_ylabel",
        _agg_energy_efficiency,
        reference=1.0,
    ),
    Metric("speedup.png", "speedup_ylabel", _agg_speedup, reference=1.0),
    Metric(
        "gpu_util.png",
        "gpu_util_ylabel",
        _agg_gpu_util,
        # The device itself, which several runs come within a point of.
        reference=100.0,
        top=105.0,
    ),
    Metric("vram_peak.png", "vram_ylabel", _agg_vram),
)


def run_metric_plots(
    mi: MetricInput,
    experiments: list[str],
    series_keys: list[str],
    series_colors: dict[str, str],
    out_dir: Path,
    gpu_name: str | None = None,
    keys: list | None = None,
    suffix: str = "",
) -> None:
    """The seven bar figures, from one frame that holds every configuration.

    They used to be drawn once per compile slice into a directory each, and the
    document stacked the two as (a) and (b). That is two reports of one crossed
    design: the reader is asked to compare panels sized on their own numbers,
    and on the HPO speedup pair those were 3.58 and 2.93, so two bars of equal
    height were two different numbers. The factor belongs inside the panel,
    which is where the closest related work puts it (HFTA, Fig. 4) and where
    one axis makes the comparison rather than promising it.

    *suffix* names a slice of the campaign, for a comparison drawn a few
    experiments at a time. Doubling the series doubled the bars per group, and
    eleven experiments by eight bars leaves an eighth of an inch each — under
    what a value label needs, so the whole figure shipped without any. Four
    experiments is the density that fits, wrapped two to a row, which is what
    HPO happens to be. Which slice a figure is stays in its file name and in
    the caption that includes it; a title would land in the key's band.
    """
    from fugue.figs.i18n import pt

    for metric in METRICS:
        stem, dot, extension = metric.fname.rpartition(".")
        _metric_figure(
            metric.aggregate(mi),
            experiments,
            series_keys,
            series_colors,
            pt(metric.label_key),
            out_dir,
            f"{stem}{suffix}{dot}{extension}",
            gpu_name=gpu_name,
            reference=metric.reference,
            top=metric.top,
            keys=keys,
        )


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


def _best_scheduler(
    df: pd.DataFrame, chosen_from: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Keep only each experiment's fastest scheduler, per scheduling executor.

    A scheduler that prunes trades accuracy for time on purpose; drawing all
    four as separate series buried the comparison the figure is about. Rows
    from executors that do not schedule pass through unchanged.

    *chosen_from* is where "fastest" is measured, when that is not *df*. A
    figure that draws both compile configurations has to pick the scheduler
    once and keep it for both, or the pair differs in two things at once and
    the factor is no longer what separates the bars.
    """
    if "scheduler" not in df.columns:
        return df
    is_ray_hpo = _scheduled_rows(df)
    if not is_ray_hpo.any():
        return df
    non_hpo = df[~is_ray_hpo]
    ray_hpo = df[is_ray_hpo].copy()
    judged = (
        ray_hpo if chosen_from is None else chosen_from[_scheduled_rows(chosen_from)]
    )
    best_sched = (
        judged.groupby(["exp_id", "scheduler"])["T_group"]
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


# ── Size classes ─────────────────────────────────────────────────────────────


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


#: Ticks a log ratio axis can use: a halving and a doubling read alike.
RATIO_TICKS = (0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7, 10)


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
        zorder=8,
        path_effects=[patheffects.withStroke(linewidth=2.2, foreground="white")],
    )


def place_labels(
    ax: plt.Axes,
    texts: list,
    xs: object,
    ys: object,
    *,
    max_move: int = 30,
    leader: bool = True,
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
        # A count, not a clock. With `time_lim` the solver stops when five
        # seconds are up, so how far it got depends on what else the machine
        # was doing: two renders of the same CSVs produced two different files,
        # and "copy the whole render at once" stopped being checkable by
        # comparing them. An iteration cap makes the same input give the same
        # figure.
        iter_lim=100,
        # A leader is for a label the solver had to drag away from its point.
        # Where only a handful are placed there is room to sit beside the
        # marker, and the line is then ink drawn between two things already
        # touching.
        arrowprops=(dict(arrowstyle="-", color="#bbbbbb", lw=0.5) if leader else None),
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


def key_rank(label: str) -> int:
    """Where an entry belongs in a key, judged by the name it carries.

    The registry declares the executors in the order the document introduces
    them — the reference first, then the strategies — and that is the order a
    reader has already learnt by the time they reach a figure. Everything that
    is not a strategy (a size class, a reference law, an isocurve, the star at
    the baseline's own point) ranks after all of them, keeping the order the
    caller appended it in.

    Matched on the prefix, so a series that adds a qualifier — ``Ray (asha)``,
    ``MPS (compile=True)`` — sorts with the executor it belongs to instead of
    falling to the end. Longest match wins, which is what decides it if one
    executor's label is ever a prefix of another's.
    """
    ranks: dict[str, int] = {}
    for i, slug in enumerate(executor_slugs()):
        ranks[executor_label(slug)] = i
        # The slug too, for the figures that group by the ``executor`` column
        # directly and never build a display key out of it.
        ranks.setdefault(slug, i)
    matched = [(len(name), i) for name, i in ranks.items() if label.startswith(name)]
    return max(matched)[1] if matched else len(executor_slugs())


def keys_above(ax: plt.Axes, handles: list) -> None:
    """The key as one frameless strip above the plot, left aligned.

    A boxed column outside the right edge costs a third of the width of a
    figure this wide and puts the key where it is read last. ``loc="outside
    upper left"`` is what makes constrained layout reserve the strip; a legend
    anchored to the axes gets clipped on save instead.

    The order is settled here rather than by each caller. A figure builds its
    key from whatever it happened to iterate over — ``groupby`` sorts by slug,
    ``unique`` follows the rows — so the same four names came out as *MPS,
    Ray, Baseline, Modelo Unificado* in one panel and in another order in the
    figure beside it, and the reader had to re-read a key they had already
    learnt. It is one order for the whole document, and it is
    :func:`key_rank`'s.
    """
    if not handles:
        return
    handles = sorted(handles, key=lambda h: key_rank(h.get_label()))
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


# ── The faceted scatters ─────────────────────────────────────────────────────
#
# Two figures, one drawing function. They ask the same shape of question — what
# does a strategy cost on one axis to save on another — over the same three
# categorical dimensions: the experiment, the size class it belongs to, and the
# executor that ran it. Two metrics and three categories do not fit in one
# panel: colour and shape stop separating past a couple of levels, and the
# guidance for adding a categorical dimension to a scatter past that point is
# to facet. So the size class becomes the panel, the executor stays the colour,
# and the experiment is a point.
#
# What the panels are drawn with is shared too, because the two figures were
# drifting apart on decisions neither of them owns: which points get a name,
# what the summary marker averages, whether the frame is logarithmic. One
# function, one set of answers.

#: The order the panels appear in, small to large. A class the results do not
#: contain is skipped rather than drawn empty.
SIZE_ORDER = ("small", "medium", "large")

#: Individual experiments recede; the per-class summary reads first.
POINT_ALPHA = 0.45

#: Marker area of one experiment, and of the ring that names it — one constant
#: so the two cannot drift apart. They did: the ring was carried over from an
#: earlier marker size and sat well outside the point it was meant to circle.
POINT_SIZE = 15

#: The per-class summary, big enough to read through the cloud it sits in.
SUMMARY_SIZE = 52


def geometric_mean(values: Iterable[float]) -> float:
    """The mean of a set of ratios.

    The arithmetic one is wrong here and not by a little: it is not
    self-normalising, so the answer depends on which run was called the
    baseline. Halving and doubling have to cancel, and only the geometric mean
    does that.
    """
    kept = np.asarray([v for v in values if v > 0], dtype=float)
    return float(np.exp(np.log(kept).mean())) if kept.size else float("nan")


def _panel_fraction(value, limits: tuple[float, float], is_log: bool):
    """Where a value sits across a panel, 0 to 1."""
    lo, hi = limits
    if is_log:
        return (np.log(value) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return (value - lo) / (hi - lo)


def _worth_naming(sub: pd.DataFrame) -> pd.DataFrame:
    """The best and the worst strategy of one panel, and nothing else.

    Read off the vertical axis alone. That is the outcome — time, energy,
    power, memory, each against the baseline — while the horizontal one is
    what the outcome cost, or the context it happened in. "Best" is the lowest
    y and "worst" the highest, and mixing the two axes into a distance made
    the answer depend on how the panel happened to be scaled.

    The baseline is not a competitor: it is the reference every ratio is taken
    against, so it cannot be the best or the worst of anything — and in the
    utilisation scatter, left in, it wins "worst" outright, since every other
    time is divided by its own.

    Nothing else disqualifies a point. Whether its neighbours are close, or a
    class summary would sit on top of it, does not change which run was the
    best: the two ends are what the panel is for, so they are named and drawn
    over everything instead of being skipped.

    Two names a panel, six a figure. Every rule that tried to add more —
    statistical outliers, the Pareto frontier, whatever happened to be
    isolated enough to fit a label — ended up naming half the cloud, and a
    figure that points at everything points at nothing.

    And nothing at all when there is only one candidate: "the best and the
    worst of this panel" is a comparison, and a panel holding one point has
    nobody to compare it against. Highlighted anyway, the single point came out
    ringed and labelled as if it had won something.
    """
    candidates = sub[sub["executor"] != BASELINE]
    if len(candidates) < 2:
        return candidates.iloc[:0]
    outcome = candidates["y"].astype(float)
    return candidates.loc[sorted({outcome.idxmin(), outcome.idxmax()})]


def faceted_scatter(
    df: pd.DataFrame,
    *,
    xlabel: str,
    ylabel: str,
    x_is_ratio: bool,
    gpu_name: str | None = None,
    baseline_star: bool = False,
    x_ticks: Sequence[float] | None = None,
    y_ticks: Sequence[float] | None = None,
    underlay: Callable[[plt.Axes, int], None] | None = None,
    extra_keys: list | None = None,
    limits_from: pd.DataFrame | None = None,
    facet: bool = True,
) -> plt.Figure | None:
    """One panel per size class, sharing both axes.

    *df* carries one row per (experiment, executor) with ``x``, ``y``,
    ``exp_id``, ``executor`` and ``size``. ``x_is_ratio`` says whether the
    horizontal axis is a multiple of the baseline — which decides both the
    scale it gets and whether it is a coordinate a point can be extreme on.

    Sharing the axes is what makes the panels comparable; without that they are
    three unrelated figures printed in a row.

    ``x_ticks`` and ``y_ticks`` override the default round multiples. The
    defaults mix halves and wholes — 0.75, 1, 1.5, 2, 3 — which reads as an
    irregular ruler on an axis whose values are mostly whole multiples; and
    power spans so little that the defaults would leave it two labels. ``underlay`` draws whatever reference belongs behind the points, and is
    handed the panel index so a reference can be named once instead of three
    times. ``extra_keys`` is where those references are identified. Which points are named is :func:`_worth_naming`'s business.

    ``limits_from`` is the frame the frame is measured on, when that is not the
    frame being drawn: the compile factor is drawn as two of these figures and
    the document stacks them, so the two are sized on the union of their points
    rather than each on its own.
    """
    from fugue.figs.i18n import pt as pt_

    # ``None`` is the whole campaign in one panel, for a comparison with too
    # few experiments to split: HPO has four across three classes, so faceting
    # it leaves panels holding a single point, where "the best and the worst of
    # this panel" are the same run and the figure names it twice.
    sizes: list[str | None] = (
        [s for s in SIZE_ORDER if s in set(df["size"])] if facet else [None]
    )
    if not sizes or df.empty:
        return None
    extent = df if limits_from is None or limits_from.empty else limits_from

    fig, axes = plt.subplots(
        1,
        len(sizes),
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    panels = list(axes[0])
    class_labels = _size_labels(df, gpu_name)

    # The frame comes from the data, with air at the right edge — a name on
    # the rightmost point needs somewhere to go, and a figure that ends flush
    # against its own border reads as cropped. Settled before anything is
    # drawn on it. Two reasons, both learned here: an `underlay` draws references that
    # run well past the points — the energy isocurves span the whole plane —
    # and left to autoscale they decide the limits, which squashed the power
    # panels into a band with six tick labels on top of each other. And the
    # label solver works against the limits in force while it runs, so a frame
    # that moves afterwards carries the names it placed out of the panel.
    # The axes are shared, so setting the first sets all of them.
    lo_y, hi_y = float(extent["y"].min()), float(extent["y"].max())
    panels[0].set_ylim(min(lo_y, 1.0) * 0.90, max(hi_y, 1.0) * 1.16)
    log_ratio_axis(panels[0], "y", extent["y"], ticks=y_ticks, mark_one=False)
    if x_is_ratio:
        lo_x, hi_x = float(extent["x"].min()), float(extent["x"].max())
        panels[0].set_xlim(min(lo_x, 1.0) * 0.82, max(hi_x, 1.0) * 1.34)
        log_ratio_axis(panels[0], "x", extent["x"], ticks=x_ticks, mark_one=False)
    else:
        panels[0].set_xlim(0, float(extent["x"].max()) * 1.12)

    for index, (ax, size) in enumerate(zip(panels, sizes)):
        sub = (df if size is None else df[df["size"] == size]).copy()
        # Where each point sits on the drawn panel, 0 to 1 on each side. The
        # naming rule asks whether two markers look adjacent, which is a
        # question about the picture and not about the numbers.
        sub["_nx"] = _panel_fraction(
            sub["x"].astype(float), panels[0].get_xlim(), x_is_ratio
        )
        sub["_ny"] = _panel_fraction(sub["y"].astype(float), panels[0].get_ylim(), True)
        if underlay is not None:
            underlay(ax, index)
        ax.axhline(1.0, color="#dcdcdc", lw=0.9, zorder=1)
        if x_is_ratio:
            ax.axvline(1.0, color="#dcdcdc", lw=0.9, zorder=1)
        if baseline_star:
            ax.scatter([1.0], [1.0], marker="*", s=34, color="#3a3a3a", zorder=5)

        for exc, grp in sub.groupby("executor"):
            colour = EXECUTOR_COLORS.get(exc, "#999999")
            shape = EXECUTOR_MARKERS.get(exc, "o")
            # The distribution, and then the summary on top of it — the
            # checklist asks for both, and a mean marker alone hides exactly
            # the spread the reader needs to judge it by.
            ax.scatter(
                grp["x"],
                grp["y"],
                color=colour,
                marker=shape,
                s=POINT_SIZE,
                alpha=POINT_ALPHA,
                linewidths=0,
                zorder=2,
            )
            ax.scatter(
                geometric_mean(grp["x"]) if x_is_ratio else float(grp["x"].mean()),
                geometric_mean(grp["y"]),
                color=colour,
                marker=shape,
                s=SUMMARY_SIZE,
                edgecolors="white",
                linewidths=1.1,
                zorder=4,
            )

        named = _worth_naming(sub)
        if not named.empty:
            # Redrawn on top, at full strength and ringed. Three things this
            # settles at once:
            #
            # The class summary is a derived marker and it was covering the
            # observations underneath it — including ones the figure had just
            # put a name on, so the name pointed at something invisible. A
            # summary must not hide the data it summarises.
            #
            # The ring goes over the label haloes too. Under them it read as a
            # white smudge.
            #
            # And it is drawn on every named point rather than only the
            # crowded ones, which had made the mark say two things at once —
            # "this is named" and "this one was ambiguous" — and left the
            # isolated names looking like a different convention.
            # Grouped, because ``scatter`` takes a list of colours but one
            # marker, and a named point has to keep the shape of its series.
            for exc, part in named.groupby("executor"):
                ax.scatter(
                    part["x"],
                    part["y"],
                    color=EXECUTOR_COLORS.get(exc, "#999999"),
                    edgecolors="#2b2b2b",
                    marker=EXECUTOR_MARKERS.get(exc, "o"),
                    s=POINT_SIZE,
                    linewidths=0.6,
                    # Over everything, summary included. The two ends are the
                    # point of the panel; a summary is derived from them and can
                    # afford to be the thing that gets covered.
                    zorder=6,
                )
            texts = [
                point_label(ax, r.x, r.y, r.exp_id, muted=False)
                for r in named.itertuples()
            ]
            # Only the named points are obstacles, and the solver is barely
            # allowed to move. Handed the whole panel it had to walk a label
            # right across the cloud to find empty space, and a name floating
            # two centimetres from anything belongs to nothing — there is no
            # leader line and no ring to say otherwise. Sitting on a faded
            # neighbour is the cheaper problem: the halo carries the text over
            # it, and the label stays visibly attached to the marker it names.
            place_labels(
                ax,
                texts,
                named["x"].values,
                named["y"].values,
                max_move=3,
                leader=False,
            )

        # How many experiments back the panel: four points and six do not carry
        # the same weight, and the reader cannot count them through the overlap.
        # Unfaceted there is no class to name, only the count.
        named_class = "" if size is None else f"{class_labels[size].split('  (')[0]}  "
        ax.set_title(
            f"{named_class}(n={sub['exp_id'].nunique()})",
            fontsize=7.5,
            color="#4a4a4a",
            pad=4,
        )
        style_axes(ax)
        ax.tick_params(labelsize=6.5)

    keys_above(
        panels[0],
        [
            plt.Line2D(
                [0],
                [0],
                marker=EXECUTOR_MARKERS.get(e, "o"),
                linestyle="none",
                markerfacecolor=EXECUTOR_COLORS.get(e, "#999"),
                markeredgecolor="white",
                markersize=6,
                label=EXECUTOR_LABELS.get(e, e),
            )
            for e in sorted(df["executor"].unique())
        ]
        # The star has been sitting at (1, 1) unnamed. It is the sequential
        # baseline every ratio on both axes is taken against, which is the one
        # thing a reader has to know to read the figure at all.
        + (
            [
                plt.Line2D(
                    [0],
                    [0],
                    marker="*",
                    linestyle="none",
                    markerfacecolor="#3a3a3a",
                    markeredgecolor="#3a3a3a",
                    markersize=7,
                    label=pt_("evram_baseline"),
                )
            ]
            if baseline_star
            else []
        )
        + (extra_keys or []),
    )
    fig.supxlabel(xlabel, fontsize=8.5)
    panels[0].set_ylabel(ylabel, fontsize=8.5, labelpad=6)
    return fig


def plot_energy_vs_vram(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
    gpu_name: str | None = None,
    facet: bool = True,
) -> None:
    """The two costs of concurrency that are not time, by size class.

    Absolute values cannot share a pair of axes — across the suite memory spans
    600 MB to 8 GB and energy 400 J to 114 kJ — so each point is divided by its
    own experiment's sequential baseline. That puts the baseline at (1, 1) and
    makes the quadrants meaningful: bottom-left is cheaper than running the
    jobs one at a time on both counts.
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
    # Reset first, then assign: `exp_sizes` returns a Series indexed from
    # zero, and this frame came out of a boolean filter with gaps in its
    # index. Assigning across the two lets pandas align them, which put a
    # NaN on most rows and the wrong class on the rest — panels that did
    # not add up to the campaign.
    df = df.reset_index(drop=True)
    df["size"] = exp_sizes(df)

    fig = faceted_scatter(
        df,
        xlabel=pt("evram_xlabel"),
        ylabel=pt("evram_ylabel"),
        x_is_ratio=True,
        # Whole multiples. The default ruler mixes halves and wholes and, on
        # an axis where a strategy costs two, three or five times the
        # baseline's memory, reads as irregular rather than as fine-grained.
        x_ticks=tuple(range(1, int(np.ceil(df["x"].max())) + 1)),
        gpu_name=gpu_name,
        baseline_star=True,
        facet=facet,
    )
    if fig is None:
        print("  Skipping energy-vs-VRAM plot: no size class to draw")
        return
    _save(fig, output_dir, "energy_vs_vram.png", gpu_name=gpu_name)


def plot_scatter_util_vs_time(
    groups_df: pd.DataFrame,
    individual_df: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    output_dir: Path,
    gpu_name: str | None = None,
    facet: bool = True,
) -> None:
    """What the time cost in occupancy, by size class.

    The good corner is the bottom left: utilisation is not a goal, it is what
    the time achieved cost in device occupancy, so at equal time the strategy
    that occupies the device less is the better one.

    Faceting is what let this figure stop being a selection. It used to draw
    four hand-picked experiments of fifteen, because a name on every point of
    all fifteen could not be read — and the four had to be defended in the text
    as representative. With the class as the panel and only the extremes named,
    the whole campaign fits and nobody has to choose.
    """
    from fugue.figs.i18n import pt

    grp = _best_scheduler(groups_df.drop(columns=["series_key"], errors="ignore"))
    ind = (
        individual_df.drop(columns=["series_key"], errors="ignore")
        if not individual_df.empty
        else individual_df
    )

    gpu_df = build_gpu_util_df(grp, ind, executors)
    if gpu_df.empty or gpu_df["gpu_util_mean"].isna().all():
        print("  Skipping scatter plot: no GPU util data")
        return
    gpu_df = gpu_df.rename(columns={"series_key": "executor"})
    times = grp.groupby(["exp_id", "executor"])["T_group"].mean().reset_index()

    df = (
        gpu_df.merge(times, on=["exp_id", "executor"], how="inner")
        .query("exp_id in @experiments and executor in @executors")
        .dropna(subset=["gpu_util_mean", "T_group"])
    )
    if df.empty:
        print("  Skipping scatter plot: no complete data after merge")
        return

    # Time relative to each experiment's own sequential baseline. Absolute
    # seconds cannot share an axis: the suite spans 14 s to 1900 s, so on a
    # linear scale the short ones collapse onto zero and the descent this
    # figure is about stops being visible.
    base = df[df["executor"] == BASELINE].set_index("exp_id")["T_group"].to_dict()
    df = df[df["exp_id"].isin(base)].copy()
    if df.empty:
        print("  Skipping scatter plot: no sequential baseline")
        return
    df["y"] = [t / base[e] for e, t in zip(df["exp_id"], df["T_group"])]
    df["x"] = df["gpu_util_mean"]
    # Reset first, then assign: `exp_sizes` returns a Series indexed from
    # zero, and this frame came out of a boolean filter with gaps in its
    # index. Assigning across the two lets pandas align them, which put a
    # NaN on most rows and the wrong class on the rest — panels that did
    # not add up to the campaign.
    df = df.reset_index(drop=True)
    df["size"] = exp_sizes(df)

    fig = faceted_scatter(
        df,
        xlabel=pt("scatter_xlabel"),
        ylabel=pt("scatter_ylabel"),
        # A percentage of one device, not a multiple of anything: it gets a
        # linear axis from zero, and a point cannot be "extreme" on it in the
        # sense the ratio axes mean.
        x_is_ratio=False,
        gpu_name=gpu_name,
        facet=facet,
    )
    if fig is None:
        print("  Skipping scatter plot: no size class to draw")
        return
    _save(fig, output_dir, "scatter_util_vs_time.png", gpu_name=gpu_name)


def run_scatter_plots(
    gdf: pd.DataFrame,
    idf: pd.DataFrame,
    experiments: list[str],
    executors: list[str],
    out_dir: Path,
    gpu_name: str | None = None,
    facet: bool = True,
    facet_energy: bool | None = None,
) -> None:
    """The two scatters, still drawn one compile configuration at a time.

    The bar figures take the factor inside the panel; these cannot. Both of
    their axes are already spent on metrics, so the only place left for a third
    variable is a second panel — which is why these keep a directory per
    configuration while the bars no longer do. The document includes one of
    each rather than stacking them, so they are each read on their own and
    nothing here has to make two of them agree; :func:`faceted_scatter` takes
    ``limits_from`` for the day that changes.

    The two take their own ``facet`` because they are read for opposite things.
    The utilisation one is read point by point — whether occupancy bought time,
    which turns on the size class — so cutting it by class is what makes it
    answerable. The energy/VRAM one is read as a single cloud, for how wide a
    band each strategy occupies; cutting it into panels of six, five and four
    points destroys the band it exists to show. ``facet_energy`` defaults to
    ``facet``, so a caller that does not care keeps them together.
    """
    plot_scatter_util_vs_time(
        gdf, idf, experiments, executors, out_dir, gpu_name=gpu_name, facet=facet
    )
    plot_energy_vs_vram(
        gdf,
        idf,
        experiments,
        executors,
        out_dir,
        gpu_name=gpu_name,
        facet=facet if facet_energy is None else facet_energy,
    )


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
    #
    # Whatever `--group-by` and `--filter` left is drawn as it stands. This
    # entry point exists to look at an arbitrary slice, so it takes no view on
    # what the reference should be: with a frame that holds both compile
    # configurations the ratios are matched inside each, which is the older
    # behaviour and the wrong one for a figure meant to report the factor —
    # that figure is `fugue plots`.
    gpu_name = extract_gpu_name(groups_f)
    run_metric_plots(
        MetricInput(groups_f, individual_f, executors),
        experiments,
        series_keys,
        series_colors,
        output_dir,
        gpu_name=gpu_name,
    )
    run_scatter_plots(
        groups_f, individual_f, experiments, executors, output_dir, gpu_name=gpu_name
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
