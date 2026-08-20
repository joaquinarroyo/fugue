"""
Base comparison generator: seq vs MPS vs Ray vs unified model, ensemble+CV (E01-E11).

Two comparisons:
  nocompile (1): without torch.compile
  compile   (2): with torch.compile

Outputs in out_dir/:
  base_nocompile/   -> 8 plots
  base_compile/     -> 8 plots
  table_base.tex, table_base.pdf

Called by ``fugue plots``; not a command of its own:
    fugue plots --comparison base
    fugue plots --comparison base --base-gpu "Tesla T4" --lang en
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from core.executors import executor_slugs
from figs.gen_tables import (
    BASE_PARALLEL,
    emit_table,
    gen_base_merged_tex,
    load_base,
    load_registry,
)
from figs.plotter import (
    BASE_MODES,
    add_series_key,
    experiments_for_modes,
    extract_gpu_name,
    filter_by_gpu,
    make_series_palette,
    print_summary,
    run_all_plots,
    series_order,
    slice_by_compile,
)

DEFAULT_EXECUTORS = executor_slugs()

# Maps alias/number -> (subfolder_name, compile_, group_by)
_COMPARISON_DEFS: dict[str, tuple[str, bool, list[str]]] = {
    "nocompile": ("base_nocompile", False, ["executor"]),
    "compile": ("base_compile", True, ["executor"]),
}
# Numeric aliases
_ALIAS_MAP = {"1": "nocompile", "2": "compile"}


def _resolve_comparisons(keys: list[str]) -> list[str]:
    """Normalise numeric and string aliases to canonical keys."""
    resolved: list[str] = []
    for k in keys:
        resolved.append(_ALIAS_MAP.get(k, k))
    return resolved


def _gen_plots_for_comparison(
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    compile_: bool,
    group_by: list[str],
    out_dir: Path,
    executors: list[str],
    no_summary: bool,
    exps: list[str],
) -> None:
    """Generate the 8-plot set for one (compile) slice."""
    out_dir.mkdir(parents=True, exist_ok=True)

    gdf, idf = slice_by_compile(groups_raw, individual_raw, exps, compile_)
    gdf = gdf[gdf["executor"].isin(executors)]
    if not idf.empty:
        idf = idf[idf["executor"].isin(executors)]

    gdf = add_series_key(gdf, group_by)
    if not idf.empty and "group_id" in idf.columns:
        idf = idf.merge(
            gdf[["group_id", "series_key"]].drop_duplicates(),
            on="group_id",
            how="left",
        )

    present_exps = [e for e in exps if e in gdf["exp_id"].unique()]
    series_keys = series_order(gdf, executors, group_by)
    series_colors = make_series_palette(series_keys, group_by)

    cmp_str = "compile" if compile_ else "no-compile"
    print(f"  Experiments : {present_exps}")
    print(f"  Executors   : {executors}  compile: {cmp_str}")
    print(f"  Series      : {series_keys}")

    if gdf.empty:
        print("  No data — skipping.")
        return

    gpu_name = extract_gpu_name(gdf)
    if gpu_name:
        print(f"  GPU         : {gpu_name}")

    if not no_summary:
        print_summary(gdf, series_keys, present_exps)

    run_all_plots(
        gdf,
        idf,
        present_exps,
        series_keys,
        series_colors,
        executors,
        out_dir,
        gpu_name=gpu_name,
    )


def generate(
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    out_dir: Path,
    *,
    gpu_filter: str | None = None,
    executors: list[str] | None = None,
    comparisons: list[str] | None = None,
    no_summary: bool = False,
    experiments: list[str] | None = None,
) -> None:
    """Generate base comparison plots and table.

    Parameters
    ----------
    groups_raw:
        Full master_groups DataFrame (unfiltered).
    individual_raw:
        Full master_individual DataFrame (unfiltered).
    out_dir:
        Root output directory; subdirs are created automatically.
    gpu_filter:
        If given, filter groups_raw to rows where gpu_name == gpu_filter.
    executors:
        Executor keys to include. Defaults to DEFAULT_EXECUTORS.
    comparisons:
        List of comparison keys: "nocompile", "compile", "1", "2".
        Defaults to both.
    no_summary:
        Skip printing the summary table.
    experiments:
        Experiment ids to draw. Defaults to every non-HPO experiment present
        in the results.
    """
    if executors is None:
        executors = DEFAULT_EXECUTORS
    if comparisons is None:
        comparisons = ["nocompile", "compile"]
    exps = experiments or experiments_for_modes(groups_raw, BASE_MODES)
    if not exps:
        print("  [base] No ensemble/CV/multi-model runs in the results — skipping.")
        return

    resolved = _resolve_comparisons(comparisons)

    filtered = filter_by_gpu(groups_raw, gpu_filter)

    for key in resolved:
        if key not in _COMPARISON_DEFS:
            print(f"  [base] Unknown comparison key {key!r} — skipping.")
            continue
        subfolder, compile_, group_by = _COMPARISON_DEFS[key]
        comp_dir = out_dir / subfolder
        print(f"{'=' * 60}")
        print(f"  [base/{key}] {subfolder}")
        _gen_plots_for_comparison(
            filtered,
            individual_raw,
            compile_,
            group_by,
            comp_dir,
            executors,
            no_summary,
            exps,
        )
        print()

    # Table: one merged file covering both compile variants.
    print(f"{'=' * 60}")
    print("  [base/tables] table_base (nocompile + compile)")
    reg = load_registry()
    agg_base = load_base(filtered, individual_raw)
    parallel = [(k, n) for k, n in BASE_PARALLEL if k in executors]
    if parallel and not agg_base.empty:
        emit_table(
            out_dir,
            "table_base",
            gen_base_merged_tex(agg_base, reg, parallel=parallel, out_format="tex"),
            gen_base_merged_tex(agg_base, reg, parallel=parallel, out_format="pdf"),
        )
    else:
        print("  No base data for table — skipping.")
    print()
