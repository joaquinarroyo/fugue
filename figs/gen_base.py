"""
Base comparison generator: seq vs MPS vs Ray vs unified model, ensemble+CV (E01-E11).

Two comparisons:
  nocompile (1): without torch.compile
  compile   (2): with torch.compile

Outputs in out_dir/:
  base_nocompile/   -> 8 plots
  base_compile/     -> 8 plots
  table_base.tex, table_base.pdf

Standalone usage:
    python -m figs.gen_base
    python -m figs.gen_base --comparison nocompile
    python -m figs.gen_base --gpu "Tesla T4"
    python -m figs.gen_base --lang en
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from figs.gen_tables import (
    BASE_PARALLEL,
    emit_table,
    gen_base_merged_tex,
    load_base,
    load_registry,
)
from figs.i18n import set_lang
from figs.plotter import (
    add_series_key,
    extract_gpu_name,
    filter_by_gpu,
    load_data,
    make_series_palette,
    print_summary,
    run_all_plots,
    series_order,
    slice_by_compile,
)
from helpers import paths

BASE_EXPS = [
    "E01",
    "E02",
    "E03",
    "E04",
    "E05",
    "E06",
    "E07",
    "E08",
    "E09",
    "E10",
    "E11",
]

DEFAULT_EXECUTORS = ["seq", "mp", "ray", "unified_model"]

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
) -> None:
    """Generate the 8-plot set for one (compile) slice."""
    out_dir.mkdir(parents=True, exist_ok=True)

    gdf, idf = slice_by_compile(groups_raw, individual_raw, BASE_EXPS, compile_)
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

    present_exps = [e for e in BASE_EXPS if e in gdf["exp_id"].unique()]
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
    """
    if executors is None:
        executors = DEFAULT_EXECUTORS
    if comparisons is None:
        comparisons = ["nocompile", "compile"]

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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--comparison",
        nargs="+",
        default=["nocompile", "compile"],
        metavar="KEY",
        help="nocompile compile (or numeric aliases 1 2). Default: both.",
    )
    parser.add_argument(
        "--executors",
        nargs="+",
        default=None,
        metavar="EXECUTOR",
        help="Executors to include (default: seq mp ray unified_model).",
    )
    parser.add_argument(
        "--runs-dir",
        default=str(paths.runs_dir()),
        help="Directory with master CSVs (default: runs).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(paths.figs_dir()),
        help="Where the timestamped render directory is created.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing the summary table.",
    )
    parser.add_argument(
        "--lang",
        choices=["es", "en"],
        default="es",
        help="Output language: es (default) or en.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        metavar="GPU_NAME",
        help="Filter runs by GPU name (e.g. 'Tesla T4'). Default: no filter.",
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
        executors=args.executors,
        comparisons=args.comparison,
        no_summary=args.no_summary,
    )

    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
