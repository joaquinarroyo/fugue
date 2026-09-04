"""Executors compared on a set of runs, once without ``torch.compile`` and once with.

This was two modules, ``gen_base`` and ``gen_hpo``, 204 and 203 lines and 83%
identical: the same slicing, the same series construction, the same nine
plots, the same summary. They differed in five things — which workloads the
runs come from, what the output subfolder is called, whether the scheduler is
part of a series key, and which table to emit — so those are arguments now and
the body exists once.

Outputs, per comparison ``<slug>``:

    <slug>_nocompile/   -> the nine plots, without torch.compile
    <slug>_compile/     -> the same nine, with it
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
    Scale,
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
    shared_scales,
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


@dataclass(frozen=True)
class _Slice:
    """One compile slice, sliced and keyed but not yet drawn.

    Preparing every slice before drawing any of them is what lets the scales be
    measured across all of them (:func:`shared_scales`). Drawn slice by slice,
    each figure asked its own numbers for an axis and the pair the document
    stacks came out on two — which is the comparison the text asks for, made
    unreadable.
    """

    compile_: bool
    gdf: pd.DataFrame
    idf: pd.DataFrame
    experiments: list[str]
    series_keys: list[str]
    series_colors: dict[str, str]
    out_dir: Path


def _prepare_slice(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    *,
    compile_: bool,
    spec: Spec,
    out_dir: Path,
    executors: list[str],
    exps: list[str],
) -> _Slice:
    """Slice the results by compile value and give every row its series key."""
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

    series_keys = series_order(gdf, executors, group_by)
    return _Slice(
        compile_=compile_,
        gdf=gdf,
        idf=idf,
        experiments=[e for e in exps if e in gdf["exp_id"].unique()],
        series_keys=series_keys,
        series_colors=make_series_palette(series_keys, group_by),
        out_dir=out_dir,
    )


def _draw_slice(
    sl: _Slice,
    *,
    executors: list[str],
    no_summary: bool,
    scales: dict[str, Scale],
) -> None:
    """The nine-plot set for one compile slice, on the shared scales."""
    print(f"  Experiments : {sl.experiments}")
    print(
        f"  Executors   : {executors}  "
        f"compile: {'compile' if sl.compile_ else 'no-compile'}"
    )
    print(f"  Series      : {sl.series_keys}")

    if sl.gdf.empty:
        print("  No data — skipping.")
        return

    sl.out_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = extract_gpu_name(sl.gdf)
    if gpu_name:
        print(f"  GPU         : {gpu_name}")

    if not no_summary:
        print_summary(sl.gdf, sl.series_keys, sl.experiments)

    run_all_plots(
        sl.gdf,
        sl.idf,
        sl.experiments,
        sl.series_keys,
        sl.series_colors,
        executors,
        sl.out_dir,
        gpu_name=gpu_name,
        scales=scales,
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

    slices = [
        _prepare_slice(
            filtered,
            individual,
            compile_=compile_,
            spec=spec,
            out_dir=ctx.out_dir
            / f"{spec.slug}_{'compile' if compile_ else 'nocompile'}",
            executors=executors,
            exps=exps,
        )
        for compile_ in compile_slices(filtered)
    ]

    # Measured over every slice, before any of them is drawn. Compilation is a
    # factor of this design and not a second study, so the figure that reports
    # it twice has to report it on one scale — otherwise two bars of the same
    # height are two different numbers and the reader cannot tell.
    scales = shared_scales(
        [(sl.gdf, sl.idf) for sl in slices if not sl.gdf.empty], executors
    )

    for sl in slices:
        print("=" * 60)
        print(
            f"  [{spec.slug}/{'compile' if sl.compile_ else 'nocompile'}] "
            f"{sl.out_dir.name}"
        )
        _draw_slice(sl, executors=executors, no_summary=ctx.no_summary, scales=scales)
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
