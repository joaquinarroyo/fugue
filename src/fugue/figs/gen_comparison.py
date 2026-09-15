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

import numpy as np
import pandas as pd

from fugue.core.executors import executor_slugs
from fugue.core.workloads import scheduled_modes, unscheduled_modes, workload_slugs
from fugue.figs.comparisons import Context
from fugue.figs.gen_tables import (
    HPO_SERIES,
    HPO_SERIES_EXECUTOR,
    _base_parallel,
    emit_table,
    gen_base_merged_tex,
    gen_hpo_merged_tex,
    load_base,
    load_hpo,
    load_registry,
)
from fugue.figs.plotter import (
    BASELINE,
    EXECUTOR_COLORS,
    EXECUTOR_LABELS,
    SIZE_ORDER,
    MetricInput,
    _best_scheduler,
    _exp_size_map,
    _size_labels,
    add_series_key,
    compile_slices,
    crossed_keys,
    experiments_for_modes,
    extract_gpu_name,
    filter_by_gpu,
    keep_fullest_features,
    make_series_palette,
    print_summary,
    run_metric_plots,
    run_scatter_plots,
    shades_of,
    slice_by_compile,
)


@dataclass(frozen=True)
class Spec:
    """What makes one comparison different from another."""

    slug: str
    #: Workload types whose runs this comparison draws.
    modes: tuple[str, ...]
    #: Collapse an executor that schedules trials to its fastest scheduler.
    #: With the compile factor inside the panel the series count doubles, and
    #: four schedulers times two configurations does not fit in a key.
    one_scheduler: bool
    #: What the comparison draws one figure per, instead of one for the whole
    #: of it: ``"size"`` for the size class, ``"type"`` for the workload type,
    #: ``None`` for a single figure. The cut exists because eleven experiments
    #: of eight bars each leave an eighth of an inch per bar; which axis it
    #: cuts along is the analytical choice on top of that.
    facet: str | None
    #: Emits the merged LaTeX table, or does nothing when there is no data.
    table: Callable[[Path, pd.DataFrame, pd.DataFrame, list[str]], None]
    #: What to say when the results contain nothing this comparison covers.
    empty_note: str
    #: Whether the *utilisation* scatter cuts into one panel per size class,
    #: independently of how the bars cut. It used to follow ``facet == "size"``,
    #: which tied two choices that are not the same one: the bars cut to keep a
    #: bar readable, the scatter cuts to say which class a point belongs to. A
    #: comparison can want the second without the first — and the text that
    #: reads that scatter asks for exactly that, since the class is what the
    #: cloud does not show. ``None`` keeps the old behaviour.
    scatter_facet: bool | None = None

    def scatters_by_size(self) -> bool:
        """Whether the utilisation scatter gets one panel per size class."""
        return (
            self.facet == "size" if self.scatter_facet is None else self.scatter_facet
        )


#: What tells the two halves of the factor apart on a bar figure, and the
#: column the series key is built from. Prose rather than the raw ``True`` /
#: ``False``: the key is read by somebody who has not seen the CSV.
CONFIGURATION = "configuration"


def _configurations(gdf: pd.DataFrame) -> pd.DataFrame:
    """Name each row's compile configuration in the figure's own language."""
    from fugue.figs.i18n import pt

    out = gdf.copy()
    out[CONFIGURATION] = np.where(out["compile"], pt("compile_on"), pt("compile_off"))
    return out


def _series(
    gdf: pd.DataFrame, executors: list[str]
) -> tuple[list[str], dict[str, str], str]:
    """The keys in reading order, their colours, and which one is the reference.

    Ordered here rather than by :func:`series_order`, which sorts the extras
    alphabetically: what decides this order is the factor, and its two levels
    have to come out un-compiled first — that one is the reference the whole
    figure is divided by, and a key that lists the treatment before the control
    reads backwards whatever the words happen to be.

    The shades follow from that order, so the reference is the solid one and
    the treatment the pale one.
    """
    from fugue.figs.i18n import pt

    present = set(gdf["series_key"].dropna())
    keys = [
        key
        for slug in executors
        for value in (pt("compile_off"), pt("compile_on"))
        if (key := f"{EXECUTOR_LABELS.get(slug, slug)} ({value})") in present
    ]
    reference = f"{EXECUTOR_LABELS.get(BASELINE, BASELINE)} ({pt('compile_off')})"
    return keys, make_series_palette(keys, ["executor", CONFIGURATION]), reference


def _key(gdf: pd.DataFrame, executors: list[str]) -> list:
    """The two factors named separately, which is what fits above the figure."""
    from fugue.figs.i18n import pt

    drawn = set(gdf["executor"])
    strategies = [
        (EXECUTOR_LABELS.get(slug, slug), EXECUTOR_COLORS.get(slug, "#999999"))
        for slug in executors
        if slug in drawn
    ]
    # The same two lightnesses every strategy's pair is drawn in, with the hue
    # taken out: what the swatches stand for is the shade, not a colour.
    dark, pale = shades_of("#8a8a8a", 2)
    return crossed_keys(
        strategies, [(pt("compile_off"), dark), (pt("compile_on"), pale)]
    )


def _draw_metrics(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    *,
    spec: Spec,
    out_dir: Path,
    executors: list[str],
    exps: list[str],
    no_summary: bool,
) -> None:
    """The seven bar figures, with the compile factor inside the panel.

    One directory and one figure per metric, where there used to be two of each
    and a document that stacked them. What the split cost is in
    :func:`~fugue.figs.plotter.run_metric_plots`; what it costs to merge them is
    that the key doubles, which is why an executor that schedules trials is
    down to one series here (:func:`_one_scheduler`) while the table keeps all
    four.
    """
    gdf = groups[groups["exp_id"].isin(exps) & groups["executor"].isin(executors)]
    idf = individual
    if not idf.empty:
        idf = idf[idf["executor"].isin(executors)]
    if spec.one_scheduler:
        gdf = _one_scheduler(gdf)
    gdf = add_series_key(_configurations(gdf), ["executor", CONFIGURATION])
    if not idf.empty and "group_id" in idf.columns:
        idf = idf.merge(
            gdf[["group_id", "series_key"]].drop_duplicates(),
            on="group_id",
            how="left",
        )

    present_exps = [e for e in exps if e in gdf["exp_id"].unique()]
    series_keys, series_colors, reference_key = _series(gdf, executors)

    print(f"  Experiments : {present_exps}")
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

    # Every multiple on the figure is taken against the runs that did not
    # compile, the baseline's own included. Matched by configuration instead,
    # both baseline bars are 1 by construction and the factor is the one thing
    # the reference cannot show.
    mi = MetricInput(
        groups=gdf,
        individual=idf,
        executors=executors,
        reference=gdf[~gdf["compile"]],
        reference_key=reference_key,
    )
    keys = _key(gdf, executors)
    for suffix, title, exps_here in _facets(gdf, present_exps, spec, gpu_name):
        print(f"  {'Facet' if suffix else 'Whole'}       : {title or '—'} {exps_here}")
        run_metric_plots(
            mi,
            exps_here,
            series_keys,
            series_colors,
            out_dir,
            gpu_name=gpu_name,
            keys=keys,
            suffix=suffix,
        )


def _facets(
    gdf: pd.DataFrame, experiments: list[str], spec: Spec, gpu_name: str | None
) -> list[tuple[str, str | None, list[str]]]:
    """How many figures a metric takes, and which experiments go in each.

    One, until the bars stop leaving room for their own numbers. With both
    compile configurations in the panel a group is eight bars wide, and eleven
    experiments of those over 5.8 in is an eighth of an inch per bar — the
    labels come off, and a bar chart whose values are only on the axis is a
    worse table. Four experiments per figure is what fits, wrapped two to a
    row.

    Which axis it cuts along is a separate question, and the answer differs by
    what the comparison is for. ``"size"`` puts the three size classes in three
    figures and leaves the scheduled runs to a comparison of their own, which
    is how the tables are grouped. ``"type"`` cuts by workload instead and so
    holds every experiment: the mechanisms the chapter explains are properties
    of the workload — an ensemble shares one DataLoader across its jobs, a
    cross-validation cannot because each fold has its own partition, and a
    sweep fragments the buckets because the batch size is one of the axes
    swept. Cutting E01–E11 in half by number would fit just as well and mean
    nothing.
    """
    from fugue.figs.i18n import pt

    whole: list[tuple[str, str | None, list[str]]] = [("", None, experiments)]
    if spec.facet == "size":
        labels = _size_labels(gdf, gpu_name)
        sizes = _exp_size_map()
        out: list[tuple[str, str | None, list[str]]] = []
        for size in SIZE_ORDER:
            here = [e for e in experiments if sizes.get(e) == size]
            if here:
                out.append((f"_{size}", labels.get(size, size), here))
        return out or whole
    if spec.facet == "type":
        out = []
        for mode in workload_slugs():
            here = [e for e in experiments_for_modes(gdf, (mode,)) if e in experiments]
            if here:
                out.append((f"_{mode}", pt(f"workload_{mode}", default=mode), here))
        return out or whole
    return whole


def _one_scheduler(gdf: pd.DataFrame) -> pd.DataFrame:
    """Ray as one series, on the scheduler that ran each experiment fastest.

    Chosen on the runs that did not compile and kept for both, so that the two
    bars of a pair differ in the factor and in nothing else. Four schedulers
    times two configurations is fourteen entries in a key that has to fit above
    a 3.3 in figure; the merged table still reports every one of them.
    """
    return _best_scheduler(gdf, chosen_from=gdf[~gdf["compile"]])


def _draw_scatters(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    *,
    compile_: bool,
    out_dir: Path,
    spec: Spec,
    executors: list[str],
    exps: list[str],
) -> None:
    """The two scatters, which keep a directory per configuration.

    Faceted by size class only where the campaign has the experiments to fill
    the panels. HPO has four across three classes, so faceting it leaves a
    panel holding one point, and "the best and the worst of this panel" is then
    one run named twice.
    """
    gdf, idf = slice_by_compile(groups, individual, exps, compile_)
    gdf = gdf[gdf["executor"].isin(executors)]
    if not idf.empty:
        idf = idf[idf["executor"].isin(executors)]
    if gdf.empty:
        print("  No data — skipping.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    run_scatter_plots(
        gdf,
        idf,
        [e for e in exps if e in gdf["exp_id"].unique()],
        executors,
        out_dir,
        gpu_name=extract_gpu_name(gdf),
        # The scatters only know how to cut by size class, and whether the
        # utilisation one does is the comparison's own call: see
        # ``Spec.scatter_facet``. The energy/VRAM one keeps following the bars,
        # because it is read as one cloud and panels would break it.
        facet=spec.scatters_by_size(),
        facet_energy=spec.facet == "size",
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

    # The bar figures: one panel per metric, both configurations inside it.
    print("=" * 60)
    print(f"  [{spec.slug}/metrics] {spec.slug}")
    _draw_metrics(
        filtered,
        individual,
        spec=spec,
        out_dir=ctx.out_dir / spec.slug,
        executors=executors,
        exps=exps,
        no_summary=ctx.no_summary,
    )
    print()

    # The scatters: both of their axes are already spent on metrics, so the
    # factor has nowhere to go but a directory of its own.
    for compile_ in compile_slices(filtered):
        label = "compile" if compile_ else "nocompile"
        print("=" * 60)
        print(f"  [{spec.slug}/{label}] {spec.slug}_{label}")
        _draw_scatters(
            filtered,
            individual,
            compile_=compile_,
            out_dir=ctx.out_dir / f"{spec.slug}_{label}",
            spec=spec,
            executors=executors,
            exps=exps,
        )
        print()

    print("=" * 60)
    print(f"  [{spec.slug}/tables] table_{spec.slug} (nocompile + compile)")
    spec.table(ctx.out_dir, filtered, individual, executors)
    print()


# ── The two that ship ────────────────────────────────────────────────────────


def parallel_for_table(executors: list[str]) -> list[tuple[str, str]]:
    """The base table's parallel rows, restricted to *executors*, labelled.

    Through :func:`~fugue.figs.gen_tables._base_parallel` and never through
    ``BASE_PARALLEL``: the constant holds the registry's English labels, fixed
    when the module was imported and therefore before ``set_lang`` ran. Reading
    it here is what put "Unified Model" back into a table that the other entry
    point had already translated — the same bug, found twice, on the two paths
    that build this list.
    """
    return [(k, n) for k, n in _base_parallel() if k in executors]


def _table_base(
    out_dir: Path, groups: pd.DataFrame, individual: pd.DataFrame, executors: list[str]
) -> None:
    agg = load_base(groups, individual)
    parallel = parallel_for_table(executors)
    if not parallel or agg.empty:
        print("  No base data for table — skipping.")
        return
    reg = load_registry()
    gpu_name = extract_gpu_name(groups)
    # One table per workload type. Eleven experiments of eight rows each is a
    # table that runs onto a second page and is cramped on both, and the axis
    # to cut it along is the one the chapter already groups on.
    types = [
        w
        for w in workload_slugs()
        if any(reg.get(e, {}).get("type") == w for e in agg["exp_id"].unique())
    ]
    for w in types:
        emit_table(
            out_dir,
            f"table_base_{w}",
            gen_base_merged_tex(
                agg, reg, parallel=parallel, gpu_name=gpu_name, workload=w
            ),
            gen_base_merged_tex(
                agg,
                reg,
                parallel=parallel,
                out_format="pdf",
                gpu_name=gpu_name,
                workload=w,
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
        gen_hpo_merged_tex(agg, reg, hpo_series=series, gpu_name=gpu_name),
        gen_hpo_merged_tex(
            agg, reg, hpo_series=series, out_format="pdf", gpu_name=gpu_name
        ),
    )


BASE = Spec(
    slug="base",
    modes=unscheduled_modes(),
    one_scheduler=False,
    facet="size",
    table=_table_base,
    empty_note="No ensemble/CV/multi-model runs in the results — skipping.",
)

HPO = Spec(
    slug="hpo",
    modes=scheduled_modes(),
    one_scheduler=True,
    facet=None,
    table=_table_hpo,
    empty_note="No HPO runs in the results — skipping.",
)


def _table_summary(
    out_dir: Path, groups: pd.DataFrame, individual: pd.DataFrame, executors: list[str]
) -> None:
    """The aggregate table of each dimension, over every run.

    This comparison is the one that holds all fifteen experiments, so it is
    where an aggregate over all of them belongs. The merged tables stay
    grouped by size class and keep their own comparisons: there the grouping
    costs nothing and matches how the closing guidance is written.
    """
    from fugue.figs import summaries

    gdf = groups[groups["executor"].isin(executors)]
    if gdf.empty:
        print("  No data for the summary tables — skipping.")
        return
    summaries.generate(out_dir, gdf, individual)


WORKLOAD = Spec(
    slug="workload",
    modes=tuple(workload_slugs()),
    # Every facet draws the same three series. Ray schedules only in the sweep
    # facet, and left uncollapsed it would carry four series there and one
    # everywhere else — the same strategy drawn two ways inside one comparison.
    one_scheduler=True,
    facet="type",
    table=_table_summary,
    empty_note="No runs in the results — skipping.",
    # Bars by workload type, scatters by size class. The utilisation scatter is
    # read for whether occupancy buys time, and the answer turns on the size
    # class — in the small models there is headroom to spare and in the large
    # ones the process-based strategies pile up against saturation. Drawn whole
    # the cloud cannot say which point is which, and the text had to send the
    # reader to a table to find out.
    scatter_facet=True,
)


def generate_base(ctx: Context) -> None:
    generate(ctx, BASE)


def generate_hpo(ctx: Context) -> None:
    generate(ctx, HPO)


def generate_workload(ctx: Context) -> None:
    generate(ctx, WORKLOAD)


def _rows_for(groups: pd.DataFrame, modes: tuple[str, ...]) -> pd.Series:
    return groups["exp_id"].isin(experiments_for_modes(groups, modes))


def rows_base(groups: pd.DataFrame) -> pd.Series:
    return _rows_for(groups, unscheduled_modes())


def rows_hpo(groups: pd.DataFrame) -> pd.Series:
    return _rows_for(groups, scheduled_modes())


def rows_workload(groups: pd.DataFrame) -> pd.Series:
    return _rows_for(groups, tuple(workload_slugs()))
