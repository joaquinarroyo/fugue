"""Executors compared on a set of runs, once without ``torch.compile`` and once with.

This was two modules, ``gen_base`` and ``gen_hpo``, 204 and 203 lines and 83%
identical: the same slicing, the same series construction, the same eight
plots, the same summary. They differed in five things — which workloads the
runs come from, what the output subfolder is called, whether the scheduler is
part of a series key, and which table to emit — so those are arguments now and
the body exists once.

Outputs, per comparison ``<slug>``:

    <slug>_nocompile/   -> the eight plots, without torch.compile
    <slug>_compile/     -> the same eight, with it
    table_<slug>.{tex,pdf}
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fugue.core.executors import executor_slugs
from fugue.core.workloads import scheduled_modes, unscheduled_modes
from fugue.figs.comparisons import Context
from fugue.figs.gen_tables import (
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
from fugue.figs.plotter import (
    add_series_key,
    compile_slices,
    experiments_for_modes,
    extract_gpu_name,
    filter_by_gpu,
    keep_fullest_features,
    make_series_palette,
    print_summary,
    run_all_plots,
    series_order,
    slice_by_compile,
)


@dataclass(frozen=True)
class Spec:
    """What makes one comparison different from another."""

    slug: str
    #: Workload types whose runs this comparison draws.
    modes: tuple[str, ...]
    #: Fields that make up a series key. An executor that schedules trials
    #: contributes one series per scheduler, so its comparison groups by both.
    group_by: tuple[str, ...]
    #: Emits the merged LaTeX table, or does nothing when there is no data.
    table: Callable[[Path, pd.DataFrame, pd.DataFrame, list[str]], None]
    #: What to say when the results contain nothing this comparison covers.
    empty_note: str


def _plots_for_slice(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    *,
    compile_: bool,
    spec: Spec,
    out_dir: Path,
    executors: list[str],
    exps: list[str],
    no_summary: bool,
) -> None:
    """The eight-plot set for one compile slice."""
    gdf, idf = slice_by_compile(groups, individual, exps, compile_)
    gdf = gdf[gdf["executor"].isin(executors)]
    if not idf.empty:
        idf = idf[idf["executor"].isin(executors)]

    group_by = list(spec.group_by)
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

    print(f"  Experiments : {present_exps}")
    print(
        f"  Executors   : {executors}  "
        f"compile: {'compile' if compile_ else 'no-compile'}"
    )
    print(f"  Series      : {series_keys}")

    if gdf.empty:
        print("  No data — skipping.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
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


def generate(ctx: Context, spec: Spec) -> None:
    """Draw both compile slices and the merged table."""
    executors = ctx.executors or executor_slugs()
    exps = ctx.experiments or experiments_for_modes(ctx.groups, spec.modes)
    if not exps:
        print(f"  [{spec.slug}] {spec.empty_note}")
        return

    # Before the slices and before the table, so both draw the one
    # configuration the comparison is about rather than the mean of every rung
    # a sweep left in the results.
    filtered, kept = keep_fullest_features(
        filter_by_gpu(ctx.groups, ctx.gpu_filter), ctx.individual
    )
    individual = ctx.individual if kept is None else kept

    for compile_ in compile_slices(filtered):
        subfolder = f"{spec.slug}_{'compile' if compile_ else 'nocompile'}"
        print("=" * 60)
        print(f"  [{spec.slug}/{'compile' if compile_ else 'nocompile'}] {subfolder}")
        _plots_for_slice(
            filtered,
            individual,
            compile_=compile_,
            spec=spec,
            out_dir=ctx.out_dir / subfolder,
            executors=executors,
            exps=exps,
            no_summary=ctx.no_summary,
        )
        print()

    print("=" * 60)
    print(f"  [{spec.slug}/tables] table_{spec.slug} (nocompile + compile)")
    spec.table(ctx.out_dir, filtered, individual, executors)
    print()


# ── The two that ship ────────────────────────────────────────────────────────


def _table_base(
    out_dir: Path, groups: pd.DataFrame, individual: pd.DataFrame, executors: list[str]
) -> None:
    agg = load_base(groups, individual)
    parallel = [(k, n) for k, n in BASE_PARALLEL if k in executors]
    if not parallel or agg.empty:
        print("  No base data for table — skipping.")
        return
    reg = load_registry()
    gpu_name = extract_gpu_name(groups)
    emit_table(
        out_dir,
        "table_base",
        gen_base_merged_tex(
            agg, reg, parallel=parallel, out_format="tex", gpu_name=gpu_name
        ),
        gen_base_merged_tex(
            agg, reg, parallel=parallel, out_format="pdf", gpu_name=gpu_name
        ),
    )


def _table_hpo(
    out_dir: Path, groups: pd.DataFrame, individual: pd.DataFrame, executors: list[str]
) -> None:
    agg = load_hpo(groups, individual)
    series = [
        (k, n) for k, n in HPO_SERIES if HPO_SERIES_EXECUTOR.get(k, k) in executors
    ]
    if not series or agg.empty:
        print("  No HPO data for table — skipping.")
        return
    reg = load_registry()
    gpu_name = extract_gpu_name(groups)
    emit_table(
        out_dir,
        "table_hpo",
        gen_hpo_merged_tex(
            agg, reg, hpo_series=series, out_format="tex", gpu_name=gpu_name
        ),
        gen_hpo_merged_tex(
            agg, reg, hpo_series=series, out_format="pdf", gpu_name=gpu_name
        ),
    )


BASE = Spec(
    slug="base",
    modes=unscheduled_modes(),
    group_by=("executor",),
    table=_table_base,
    empty_note="No ensemble/CV/multi-model runs in the results — skipping.",
)

HPO = Spec(
    slug="hpo",
    modes=scheduled_modes(),
    # An executor that schedules trials draws one series per scheduler.
    group_by=("executor", "scheduler"),
    table=_table_hpo,
    empty_note="No HPO runs in the results — skipping.",
)


def generate_base(ctx: Context) -> None:
    generate(ctx, BASE)


def generate_hpo(ctx: Context) -> None:
    generate(ctx, HPO)


def _rows_for(groups: pd.DataFrame, modes: tuple[str, ...]) -> pd.Series:
    return groups["exp_id"].isin(experiments_for_modes(groups, modes))


def rows_base(groups: pd.DataFrame) -> pd.Series:
    return _rows_for(groups, unscheduled_modes())


def rows_hpo(groups: pd.DataFrame) -> pd.Series:
    return _rows_for(groups, scheduled_modes())
