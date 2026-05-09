"""
Generate all 4 benchmark comparison plot sets + 2 merged tables.

Output structure:
    figs/{timestamp}/
        base_nocompile/   → *.png  (E01–E11, sin compile)
        base_compile/     → *.png  (E01–E11, con compile)
        hpo_nocompile/    → *.png  (E12–E15, sin compile)
        hpo_compile/      → *.png  (E12–E15, con compile)
        table_base.{tex,pdf}   → merged sin/con compile, ensemble+CV
        table_hpo.{tex,pdf}    → merged sin/con compile, HPO

Comparisons (plots only — tables are emitted once at the root):
  1. seq vs mps vs ray vs unifiednn — sin compile — ensemble + CV  (E01–E11)
  2. seq vs mps vs ray vs unifiednn — con compile — ensemble + CV  (E01–E11)
  3. seq vs mps vs ray + Ray schedulers + unifiednn — sin compile — HPO  (E12–E15)
  4. seq vs mps vs ray + Ray schedulers + unifiednn — con compile — HPO  (E12–E15)

For compiled comparisons (2 and 4) the seq baseline uses seq+compile=True
rows when available (apples-to-apples), and falls back to seq+compile=False
when those rows don't exist yet (legacy CSVs).

Usage:
    python -m figs.gen_all_plots
    python -m figs.gen_all_plots --comparison 1 2
    python -m figs.gen_all_plots --comparison base
    python -m figs.gen_all_plots --comparison hpo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from figs.gen_tables import (
    BASE_PARALLEL,
    HPO_SERIES,
    HPO_SERIES_EXECUTOR,
    emit_table,
    gen_base_merged_tex,
    gen_hpo_merged_tex,
    load_base,
    load_hpo,
    load_registry,
)
from figs.i18n import set_lang
from figs.plotter import (
    _add_series_key,
    _make_series_palette,
    _series_order,
    load_data,
    plot_energy,
    plot_energy_efficiency,
    plot_gpu_util,
    plot_scatter_util_vs_time,
    plot_speedup,
    plot_throughput,
    plot_vram,
    plot_wallclock,
    print_summary,
)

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
HPO_EXPS = ["E12", "E13", "E14", "E15"]
DEFAULT_EXECUTORS = ["seq", "mp", "ray", "unifiednn"]

# Each entry: (subfolder_name, experiments, compile_, group_by)
COMPARISONS: dict[str, tuple[str, list[str], bool, list[str]]] = {
    "1": ("base_nocompile", BASE_EXPS, False, ["executor"]),
    "2": ("base_compile", BASE_EXPS, True, ["executor"]),
    "3": ("hpo_nocompile", HPO_EXPS, False, ["executor", "scheduler"]),
    "4": ("hpo_compile", HPO_EXPS, True, ["executor", "scheduler"]),
}


# ── Data helpers ─────────────────────────────────────────────────────────────


def _slice(
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    experiments: list[str],
    compile_: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter to one (experiment-set, compile) view.

    All rows — including seq — are filtered by the requested compile flag so
    the Sequential baseline lives on the same compile axis as the parallel
    executors (and therefore renders as 1.0× in the speedup plot).  When seq
    rows for a given (exp_id, compile_=True) don't exist yet (legacy CSVs),
    fall back to seq+compile=False for those experiments only.
    """
    gdf = groups_raw[groups_raw["exp_id"].isin(experiments)].copy()
    idf = (
        individual_raw[individual_raw["exp_id"].isin(experiments)].copy()
        if not individual_raw.empty
        else individual_raw
    )

    matching_mask = gdf["compile"] == compile_
    if compile_:
        # Per-exp_id fallback: any experiment missing a seq+compile=True row
        # picks up its seq+compile=False row instead.
        seq = gdf[gdf["executor"] == "seq"]
        seq_with_compile = set(seq[seq["compile"] == True]["exp_id"].unique())
        seq_fallback_mask = (
            (gdf["executor"] == "seq")
            & (gdf["compile"] == False)
            & (~gdf["exp_id"].isin(seq_with_compile))
        )
        gdf = gdf[matching_mask | seq_fallback_mask]
    else:
        gdf = gdf[matching_mask]

    if not idf.empty and "compile" in idf.columns:
        i_match = idf["compile"] == compile_
        if compile_:
            iseq = idf[idf["executor"] == "seq"]
            iseq_with_compile = set(iseq[iseq["compile"] == True]["exp_id"].unique())
            i_fallback = (
                (idf["executor"] == "seq")
                & (idf["compile"] == False)
                & (~idf["exp_id"].isin(iseq_with_compile))
            )
            idf = idf[i_match | i_fallback]
        else:
            idf = idf[i_match]
    return gdf, idf


# ── Single-comparison generator ───────────────────────────────────────────────


def gen_plots(
    groups_raw: pd.DataFrame,
    individual_raw: pd.DataFrame,
    experiments: list[str],
    compile_: bool,
    group_by: list[str],
    out_dir: Path,
    *,
    executors: list[str] | None = None,
    no_summary: bool = False,
) -> None:
    """Generate the plot set for one (experiments, compile) slice."""
    if executors is None:
        executors = DEFAULT_EXECUTORS

    out_dir.mkdir(parents=True, exist_ok=True)

    gdf, idf = _slice(groups_raw, individual_raw, experiments, compile_)
    gdf = gdf[gdf["executor"].isin(executors)]
    if not idf.empty:
        idf = idf[idf["executor"].isin(executors)]

    gdf = _add_series_key(gdf, group_by)
    if not idf.empty and "group_id" in idf.columns:
        idf = idf.merge(
            gdf[["group_id", "series_key"]].drop_duplicates(),
            on="group_id",
            how="left",
        )

    present_exps = [e for e in experiments if e in gdf["exp_id"].unique()]
    series_keys = _series_order(gdf, executors, group_by)
    series_colors = _make_series_palette(series_keys, group_by)

    cmp_str = "compile" if compile_ else "no-compile"
    print(f"  Experiments : {present_exps}")
    print(f"  Executors   : {executors}  compile: {cmp_str}")
    print(f"  Series      : {series_keys}")

    if gdf.empty:
        print("  No data — skipping.")
        return

    if not no_summary:
        print_summary(gdf, series_keys, present_exps)

    plot_wallclock(gdf, present_exps, series_keys, series_colors, out_dir)
    plot_throughput(gdf, present_exps, series_keys, series_colors, out_dir)
    plot_energy(gdf, present_exps, series_keys, series_colors, out_dir)
    plot_energy_efficiency(gdf, present_exps, series_keys, series_colors, out_dir)
    plot_speedup(gdf, present_exps, series_keys, series_colors, out_dir)
    plot_gpu_util(
        gdf, idf, present_exps, series_keys, series_colors, executors, out_dir
    )
    plot_vram(gdf, idf, present_exps, series_keys, series_colors, executors, out_dir)
    plot_scatter_util_vs_time(gdf, idf, present_exps, executors, out_dir)


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--comparison",
        nargs="+",
        default=["all"],
        metavar="N",
        help="1 2 3 4 or aliases base/hpo/all (default: all)",
    )
    parser.add_argument(
        "--executors",
        nargs="+",
        default=None,
        metavar="EXECUTOR",
        help="Executors to include (default: seq mp ray)",
    )
    parser.add_argument(
        "--runs-dir",
        default="runs",
        help="Directory with master CSVs (default: runs)",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing the summary table",
    )
    parser.add_argument(
        "--lang",
        choices=["es", "en"],
        default="es",
        help="Output language: es (default) or en",
    )
    args = parser.parse_args()
    set_lang(args.lang)

    # Expand comparison aliases
    requested: set[str] = set()
    for c in args.comparison:
        if c == "all":
            requested.update({"1", "2", "3", "4"})
        elif c == "base":
            requested.update({"1", "2"})
        elif c == "hpo":
            requested.update({"3", "4"})
        else:
            requested.add(c)

    runs_dir = Path(args.runs_dir)

    print("Loading data ...")
    groups_raw, individual_raw = load_data(runs_dir)
    reg = load_registry()
    needs_base = bool({"1", "2"} & requested)
    needs_hpo = bool({"3", "4"} & requested)
    agg_base = load_base(groups_raw, individual_raw) if needs_base else None
    agg_hpo = load_hpo(groups_raw, individual_raw) if needs_hpo else None

    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_dir = Path("figs") / timestamp
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output → {root_dir}\n")

    for comp_id in sorted(requested):
        tag, exps, compile_, group_by = COMPARISONS[comp_id]
        out_dir = root_dir / tag
        print(f"{'=' * 60}")
        print(f"  [{comp_id}] {tag}")
        gen_plots(
            groups_raw,
            individual_raw,
            exps,
            compile_,
            group_by,
            out_dir,
            executors=args.executors,
            no_summary=args.no_summary,
        )
        print()

    # Tables: one merged file per type (base, hpo) at the timestamp root, since
    # each merged table already contains both compile variants side by side.
    executors = args.executors or DEFAULT_EXECUTORS
    if needs_base and agg_base is not None:
        parallel = [(k, n) for k, n in BASE_PARALLEL if k in executors]
        if parallel:
            print(f"{'=' * 60}")
            print("  [tables] tabla_base (sin/con compile)")
            emit_table(
                root_dir,
                "table_base",
                gen_base_merged_tex(agg_base, reg, parallel=parallel, out_format="tex"),
                gen_base_merged_tex(agg_base, reg, parallel=parallel, out_format="pdf"),
            )
            print()

    if needs_hpo and agg_hpo is not None:
        active_hpo = [
            (k, n) for k, n in HPO_SERIES if HPO_SERIES_EXECUTOR.get(k, k) in executors
        ]
        if active_hpo:
            print(f"{'=' * 60}")
            print("  [tables] tabla_hpo (sin/con compile)")
            emit_table(
                root_dir,
                "table_hpo",
                gen_hpo_merged_tex(
                    agg_hpo, reg, hpo_series=active_hpo, out_format="tex"
                ),
                gen_hpo_merged_tex(
                    agg_hpo, reg, hpo_series=active_hpo, out_format="pdf"
                ),
            )
            print()

    print(f"Done → {root_dir}")


if __name__ == "__main__":
    main()
