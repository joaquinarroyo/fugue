"""Aggregate tables: one number per strategy, over every run.

Two tables the chapter needed and did not have generated.

``table_summary_<metric>`` answers "which strategy, in general" for one
dimension: the aggregate over the fifteen experiments and the same aggregate
opened by workload type. It exists because the prose was carrying eighteen
numbers in a sentence, and because the aggregate it quoted lived in no table
and no figure — a reader who wanted to check it had nowhere to look.

``table_integral`` is the synthesis: every dimension at once, one row per
strategy. It was written by hand in the document, which is how it came to
carry speedups from a convention the tables had already stopped using.

A ratio is summarised by the geometric mean, because halving and doubling have
to cancel; an absolute quantity by the median, which is what the integral
table already used and what an asymmetric distribution asks for.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fugue.core.executors import baseline_slug
from fugue.core.workloads import workload_slugs
from fugue.figs.gen_tables import (
    TYPE_NAMES,
    _make_standalone,
    emit_table,
    get_k,
    load_registry,
)
from fugue.figs.i18n import tt


def geomean(v: pd.Series) -> float:
    v = pd.Series(v).replace([np.inf, -np.inf], np.nan).dropna()
    v = v[v > 0]
    return float(np.exp(np.log(v).mean())) if len(v) else float("nan")


def median(v: pd.Series) -> float:
    v = pd.Series(v).replace([np.inf, -np.inf], np.nan).dropna()
    return float(v.median()) if len(v) else float("nan")


@dataclass(frozen=True)
class Metric:
    """One dimension of the summary: where it comes from and how it reduces."""

    slug: str
    #: Column of the per-cell frame :func:`cells` builds.
    column: str
    #: True when the number is a ratio against the baseline, and therefore
    #: reduces with the geometric mean and reads "lower is better" inverted.
    ratio: bool
    #: True when a smaller number is the better one, False when a larger one
    #: is, and None when neither: a dimension that does not rank strategies
    #: has no winner to highlight, and highlighting one anyway contradicts the
    #: legend right under it.
    lower_is_better: bool | None

    def reduce(self, v: pd.Series) -> float:
        return geomean(v) if self.ratio else median(v)


METRICS: tuple[Metric, ...] = (
    Metric("speedup", "r_time", ratio=True, lower_is_better=False),
    Metric("energy", "r_energy", ratio=True, lower_is_better=True),
    Metric("vram", "r_vram", ratio=True, lower_is_better=True),
    Metric("util", "gpu_util_mean", ratio=False, lower_is_better=None),
)


def _series_column(df: pd.DataFrame) -> pd.Series:
    """``executor`` on its own, or ``executor:scheduler`` where there is one.

    Built rather than assumed: ``np.where`` evaluates both of its branches, so
    reaching for a ``scheduler`` column that a results file may not have breaks
    on the frame that does not have it rather than on the one that does.
    """
    ex = df["executor"].astype(str)
    if "scheduler" not in df.columns:
        return ex
    sched = df["scheduler"]
    return ex.where(sched.isna(), ex + ":" + sched.astype(str))


def cells(groups: pd.DataFrame, individual: pd.DataFrame) -> pd.DataFrame:
    """One row per (experiment, series, compile), with every metric on it.

    *series* is the executor, except that an executor which schedules trials
    contributes one row per scheduler: the integral table reports Ray twice and
    the summary collapses it, so the split has to survive this far.

    The three ratios divide by the sequential run that did not compile, which
    is the denominator the tables and the bar figures use. The baseline's own
    VRAM and utilisation are not recorded per group ---it runs one job at a
    time and they are sampled per job--- so they come from the per-job frame.
    """
    base_slug = baseline_slug()
    g = groups.copy()
    g["series"] = _series_column(g)
    per = (
        g.groupby(["exp_id", "executor", "series", "compile"])
        .agg(
            T_group=("T_group", "mean"),
            energy_group=("energy_group", "mean"),
            vram_peak_mb=("vram_peak_mb", "mean"),
            gpu_util_mean=("gpu_util_mean", "mean"),
        )
        .reset_index()
    )

    seq = per[(per.executor == base_slug) & (~per.compile.astype(bool))]
    seq = seq.set_index("exp_id")
    ind = individual[
        (individual.executor == base_slug) & (~individual.compile.astype(bool))
    ]
    seq_vram = ind.groupby("exp_id")["vram_peak_mb"].max()
    seq_util = ind.groupby("exp_id")["gpu_util_mean"].mean()

    per["r_time"] = per.exp_id.map(seq["T_group"]) / per["T_group"]
    per["r_energy"] = per["energy_group"] / per.exp_id.map(seq["energy_group"])
    per["r_vram"] = per["vram_peak_mb"] / per.exp_id.map(seq_vram)
    # The baseline's own utilisation is a per-job reading; every other series
    # has a group-level one, and mixing them in one column is only sound
    # because the baseline never has two jobs resident.
    is_base = per.executor == base_slug
    per.loc[is_base, "gpu_util_mean"] = per.loc[is_base, "exp_id"].map(seq_util)

    # Δ accuracy in points, against the same experiment's sequential run. Only
    # the classification experiments have one: a regression job reports R², and
    # averaging the two would be averaging different quantities.
    if "final_val_acc" in individual.columns:
        # The per-job frame records no scheduler — it is a property of the run,
        # not of the job — so it comes back over ``group_id``. Without it every
        # Ray row would share one number, and telling FIFO apart from a
        # scheduler that prunes is the entire point of the two Ray rows.
        ind_acc = individual
        if "scheduler" not in ind_acc.columns and "group_id" in ind_acc.columns:
            ind_acc = ind_acc.merge(
                g[["group_id", "scheduler"]].drop_duplicates()
                if "scheduler" in g.columns
                else g[["group_id"]].drop_duplicates(),
                on="group_id",
                how="left",
            )
        acc = (
            ind_acc.assign(series=_series_column(ind_acc))
            .groupby(["exp_id", "series", "compile"])["final_val_acc"]
            .mean()
            .reset_index()
        )
        seq_acc = acc[
            (acc.series == base_slug) & (~acc.compile.astype(bool))
        ].set_index("exp_id")["final_val_acc"]
        acc["d_acc"] = 100.0 * (acc.final_val_acc - acc.exp_id.map(seq_acc))
        per = per.merge(
            acc[["exp_id", "series", "compile", "d_acc"]],
            on=["exp_id", "series", "compile"],
            how="left",
        )

    reg = load_registry()
    per["workload"] = per.exp_id.map(lambda e: reg.get(e, {}).get("type", ""))
    return per


def _one_scheduler(per: pd.DataFrame) -> pd.DataFrame:
    """Each executor down to one series: its fastest scheduler per experiment.

    Chosen on the runs that did not compile and kept for both, which is the
    rule the bar figures use and the one §5.2 states once.
    """
    nc = per[~per.compile.astype(bool)]
    best = nc.sort_values("T_group").drop_duplicates(["exp_id", "executor"])[
        ["exp_id", "executor", "series"]
    ]
    keep = set(map(tuple, best.values))
    return per[per.apply(lambda r: (r.exp_id, r.executor, r.series) in keep, axis=1)]


def _fmt(value: float, metric: Metric, best: bool = False) -> str:
    """One cell, highlighted when it wins its column.

    The same green the merged tables use for the fastest cell of an experiment,
    rather than bold on its own: the document has one way of saying "this is
    the one", and a reader who learnt it on the first table should not have to
    learn a second.
    """
    if np.isnan(value):
        return "---"
    text = f"{value:.2f}" if metric.ratio else f"{value:.1f}"
    if not best:
        return text
    return rf"\cellcolor{{best}}\textbf{{{text}}}"


def gen_summary_tex(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    metric: Metric,
    *,
    out_format: str = "tex",
) -> str:
    """One dimension aggregated: over everything, and by workload type.

    Ray appears twice, the way it does in the integral table, and for the same
    reason: ``_one_scheduler`` picks the fastest scheduler *by time* and the
    row then reports energy, memory or utilisation, so the criterion that
    selects the row is not the quantity the row shows. Collapsing to that one
    series also hides that the pick is a max over four noisy estimates —
    upward-biased by construction, and in most cells not distinguishable from
    the runner-up. Under FIFO the row is comparable at equal work; under the
    fastest scheduler it is the one a user would actually run.
    """
    per = cells(groups, individual)
    per = per[per.executor != baseline_slug()]
    types = [w for w in workload_slugs() if w in set(per.workload)]
    rows = [r for r in _INTEGRAL_ROWS if not _integral_series(per, r).empty]

    # The abbreviations the merged tables use in their Tipo column, not the
    # facet titles: "Búsqueda de hiperparámetros" as a column head is a table
    # nobody can set on a page.
    heads = [tt("col_all")] + [TYPE_NAMES.get(w, w) for w in types]
    body = [
        r"\begingroup",
        r"\small",
        r"\renewcommand{\arraystretch}{1.2}",
        # The table fills the 16 cm measure. The slack goes to the first column
        # -- a tabularx X -- and not to \extracolsep{\fill}: elastic filler
        # carries no colour, so \cellcolor on the winners came out sliced into
        # strips with white gaps between them.
        r"\setlength{\tabcolsep}{14pt}",
        r"\begin{adjustbox}{center}",
        r"\begin{tabularx}{\linewidth}{@{} >{\raggedright\arraybackslash}X c "
        + "r" * (1 + len(types))
        + r" @{}}",
        r"\toprule",
        " & ".join(
            [rf"\textbf{{{tt('col_executor')}}}", rf"\textbf{{{tt('col_compile')}}}"]
            + [rf"\textbf{{{h}}}" for h in heads]
        )
        + r" \\",
        r"\midrule",
    ]

    def value(row: str, compiled: bool, workload: str | None) -> float:
        sub = _integral_series(per, row)
        sub = sub[sub.compile.astype(bool) == compiled]
        if workload:
            sub = sub[sub.workload == workload]
        return metric.reduce(sub[metric.column])

    grid = {
        (ex, c, w): value(ex, c, w)
        for ex in rows
        for c in (False, True)
        for w in [None, *types]
    }
    # The best of each column over every row, not within a compile block: the
    # factor is a row here, the way it is a row in the merged tables and a
    # shade in the figures, so the column is one comparison and has one winner.
    winner: dict[str | None, tuple[str, bool]] = {}
    for w in [None, *types] if metric.lower_is_better is not None else []:
        vals = {
            (ex, c): grid[(ex, c, w)]
            for ex in rows
            for c in (False, True)
            if not np.isnan(grid[(ex, c, w)])
        }
        if vals:
            pick = min if metric.lower_is_better else max
            winner[w] = pick(vals, key=lambda k: vals[k])

    for ex in rows:
        for c in (False, True):
            name = tt(f"integral_row_{ex.replace(':', '_')}")
            label = rf"\multirow{{2}}{{*}}{{{name}}}" if not c else ""
            mark = tt("compile_yes_mark") if c else tt("compile_no_mark")
            row = [label, mark] + [
                _fmt(grid[(ex, c, w)], metric, best=winner.get(w) == (ex, c))
                for w in [None, *types]
            ]
            body.append(" & ".join(row) + r" \\")

    body += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{adjustbox}",
        r"",
        r"\vspace{6pt}",
        # The two Ray rows need saying here, not only in the integral table:
        # a reader who meets this table first would otherwise take the faster
        # row for "Ray" and never learn it bought its speed by doing less.
        r"\noindent{\scriptsize"
        "\n"
        + tt(f"legend_summary_{metric.slug}")
        + r"\quad "
        + tt("legend_ray_rows")
        + "\n}",
        r"\endgroup",
    ]
    fragment = "\n".join(body)
    if out_format == "tex":
        return fragment
    return _make_standalone(
        fragment,
        tt(f"caption_summary_{metric.slug}"),
        f"tab:summary_{metric.slug}",
        "220mm",
        "90mm",
    )


#: Rows of the integral table, in reading order. Ray appears twice on purpose:
#: under FIFO it is the only row comparable at equal work, and under its
#: fastest scheduler it is the one a user would actually run. Collapsing them
#: would hide that the second number buys its speed by doing less.
_INTEGRAL_ROWS = ("mp", "ray:fifo", "ray:best", "unified_model")

#: The scheduler an executor runs when nobody asks for one, named here rather
#: than imported because reading it must not drag torch into the figures. It is
#: the default of ``RayExecutor`` and the value ``fugue run`` falls back to.
_DEFAULT_SCHEDULER = "fifo"

#: Columns of the integral table: the metric and how it reduces. Utilisation
#: carries no range, because a spread over fifteen experiments of a quantity
#: that does not order the strategies is noise dressed as data.
_INTEGRAL_COLS = (
    ("r_time", True, True),
    ("r_energy", True, True),
    ("r_vram", True, True),
    ("gpu_util_mean", False, False),
    ("d_acc", False, True),
)


def _integral_series(per: pd.DataFrame, row: str) -> pd.DataFrame:
    """The rows of the frame that one integral row summarises.

    A workload that does not sweep configurations never instantiates a trial
    scheduler, so its rows carry none and ``series`` is the bare executor. Those
    runs still went in submission order, which is what FIFO names, and matching
    ``series`` literally left them out: the FIFO row summarised the four
    hyperparameter searches while every other row summarised all fifteen
    experiments, and the two were printed side by side as if they were
    comparable. The median it reported was 1.32 where the fifteen give 1.42.
    """
    if row == "ray:best":
        ray = per[per.executor == "ray"]
        return _one_scheduler(ray) if not ray.empty else ray
    if ":" in row:
        executor, scheduler = row.split(":", 1)
        wanted = [row, executor] if scheduler == _DEFAULT_SCHEDULER else [row]
        return per[per.series.isin(wanted)]
    return per[per.executor == row]


def gen_integral_tex(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    *,
    out_format: str = "tex",
) -> str:
    """Every dimension at once, one row per strategy: median and range.

    The median and not the geometric mean, because the Modelo Unificado's
    distribution is strongly asymmetric — its speedup runs from 0.70 to 5.78 —
    and a mean summarises that worse than the middle of it does.
    """
    per = cells(groups, individual)
    per = per[per.executor != baseline_slug()]

    def cell(
        sub: pd.DataFrame,
        col: str,
        ratio: bool,
        with_range: bool,
        bold: bool = False,
    ) -> str:
        v = pd.Series(sub[col]).replace([np.inf, -np.inf], np.nan).dropna()
        if v.empty:
            return "---"
        fmt = (lambda x: f"{x:.2f}") if ratio else (lambda x: f"{x:.1f}")
        mid = fmt(float(v.median()))
        if bold:
            mid = r"\cellcolor{best}" + rf"\textbf{{{mid}}}"
        if not with_range:
            return mid
        return rf"{mid} \rg{{{fmt(float(v.min()))}}}{{{fmt(float(v.max()))}}}"

    body = [
        r"\begingroup",
        r"\small",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{adjustbox}{center}",
        r"\begin{tabularx}{\linewidth}{@{} >{\raggedright\arraybackslash}X c r r r r r @{}}",
        r"\toprule",
        " & ".join(
            rf"\textbf{{{h}}}"
            for h in (
                tt("col_executor"),
                tt("col_compile"),
                "Spd",
                tt("col_integral_energy"),
                "VRAM",
                "$U$",
                r"$\Delta$acc",
            )
        )
        + r" \\",
        r"& & \small(rel.) & \small(rel.) & \small(rel.) & \small(\%) & \small(pp) \\",
        r"\midrule",
    ]

    # One block per strategy, two rows inside it, instead of one block per
    # compile configuration with every strategy repeated. The factor modifies
    # the row above it, which is how the merged tables carry it, and it puts
    # the two numbers a reader compares next to each other rather than half a
    # table apart.
    subs: dict[tuple[str, bool], pd.DataFrame] = {}
    for row in _INTEGRAL_ROWS:
        for compiled in (False, True):
            sub = _integral_series(per, row)
            sub = sub[sub.compile.astype(bool) == compiled]
            if not sub.empty:
                subs[(row, compiled)] = sub

    # The best of each column over the whole column, both configurations
    # included: the factor is a row here, so the column is one comparison.
    best_of: dict[str, tuple[str, bool]] = {}
    for col, _ratio, _rng in _INTEGRAL_COLS[:3]:
        vals = {k: median(v[col]) for k, v in subs.items()}
        vals = {k: v for k, v in vals.items() if not np.isnan(v)}
        if vals:
            pick = max if col == "r_time" else min
            best_of[col] = pick(vals, key=lambda k: vals[k])

    for row in _INTEGRAL_ROWS:
        for compiled in (False, True):
            sub = subs.get((row, compiled))
            if sub is None:
                continue
            name = tt(f"integral_row_{row.replace(':', '_')}")
            label = rf"\multirow{{2}}{{*}}{{{name}}}" if not compiled else ""
            mark = tt("compile_yes_mark") if compiled else tt("compile_no_mark")
            cells_out = [
                cell(sub, col, ratio, rng, bold=best_of.get(col) == (row, compiled))
                for col, ratio, rng in _INTEGRAL_COLS
            ]
            body.append(" & ".join([label, mark, *cells_out]) + r" \\")
        body.append(r"\addlinespace[2pt]")

    body += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{adjustbox}",
        r"",
        r"\vspace{6pt}",
        r"\noindent{\scriptsize" "\n" + tt("legend_integral") + "\n}",
        r"\endgroup",
    ]
    fragment = "\n".join(body)
    if out_format == "tex":
        return fragment
    return _make_standalone(
        fragment, tt("caption_integral"), "tab:integral", "240mm", "120mm"
    )


def generate(out_dir: Path, groups: pd.DataFrame, individual: pd.DataFrame) -> None:
    """Write one summary table per dimension, used or not.

    All four are emitted because which of them the document quotes is the
    document's business, and a dimension whose table is missing is one nobody
    can check.
    """
    for metric in METRICS:
        emit_table(
            out_dir,
            f"table_summary_{metric.slug}",
            gen_summary_tex(groups, individual, metric),
            gen_summary_tex(groups, individual, metric, out_format="pdf"),
        )
    pruning = gen_pruning_cost_tex(groups, individual)
    if pruning:
        emit_table(
            out_dir,
            "table_pruning_cost",
            pruning,
            gen_pruning_cost_tex(groups, individual, out_format="pdf"),
        )
    emit_table(
        out_dir,
        "table_integral",
        gen_integral_tex(groups, individual),
        gen_integral_tex(groups, individual, out_format="pdf"),
    )


#: The scheduler every other one is measured against: it trains every trial to
#: the end, so it is the only row whose accuracy is an absolute the others can
#: be a delta from.
_PRUNING_REFERENCE = "fifo"

#: Column heads for the schedulers, short enough for a numeric column.
_SCHEDULER_HEADS = {
    "fifo": "FIFO",
    "asha": "ASHA",
    "hyperband": "HyperBand",
    "median": "Median",
}


def gen_pruning_cost_tex(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    *,
    out_format: str = "tex",
) -> str:
    """What pruning costs in quality, compared inside Ray.

    The comparison the invariance section cannot make: it requires equal work,
    and a scheduler that prunes did less of it on purpose. Held inside one
    executor, everything else is fixed and the difference is the pruning.

    The metric is the best configuration found, which is the result somebody
    running a search cares about — not the mean over the trials, which a
    scheduler improves by abandoning the bad ones.
    """
    per = cells(groups, individual)
    ray = per[(per.executor == "ray") & (~per.compile.astype(bool))].copy()
    if ray.empty or "d_acc" not in ray.columns:
        return ""
    ray["scheduler"] = ray.series.str.split(":").str[-1]

    # Absolute accuracy, not the delta against seq that `cells` carries: this
    # table is read inside Ray and its reference is FIFO.
    acc = (
        individual.merge(
            groups[["group_id", "scheduler"]].drop_duplicates(),
            on="group_id",
            how="left",
            suffixes=("", "_g"),
        )
        if "scheduler" not in individual.columns
        else individual
    )
    acc = acc[(acc.executor == "ray") & (~acc.compile.astype(bool))]
    # The best of each run, averaged over runs — not the best over all runs
    # pooled. A search reports the configuration it found, and repeating the
    # search three times gives three answers whose mean is the expected one;
    # the pooled maximum reports the luckiest of the three.
    per_run = acc.groupby(["exp_id", "scheduler", "group_id"])["final_val_acc"].max()
    best = per_run.groupby(level=["exp_id", "scheduler"]).mean() * 100.0

    exps = sorted({e for e, _s in best.index})
    scheds = [_PRUNING_REFERENCE] + sorted(
        {s for _e, s in best.index} - {_PRUNING_REFERENCE}
    )
    reg = load_registry()

    body = [
        r"\begingroup",
        r"\small",
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\tabcolsep}{20pt}",
        r"\begin{adjustbox}{center}",
        r"\begin{tabularx}{\linewidth}{@{} >{\raggedright\arraybackslash}X "
        + "r" * len(scheds)
        + r" @{}}",
        r"\toprule",
        " & ".join(
            [rf"\textbf{{{tt('col_exp')}}}"]
            + [rf"\textbf{{{_SCHEDULER_HEADS.get(s, s.upper())}}}" for s in scheds]
        )
        + r" \\",
        r"\midrule",
    ]
    for e in exps:
        k = get_k(reg.get(e, {}))
        row = [rf"{e} ($K={k}$)"]
        ref = best.get((e, _PRUNING_REFERENCE), float("nan"))
        for s in scheds:
            v = best.get((e, s), float("nan"))
            if np.isnan(v):
                row.append("---")
            elif s == _PRUNING_REFERENCE:
                row.append(f"{v:.1f}")
            else:
                d = v - ref
                row.append(f"${d:+.1f}$" if not np.isnan(d) else "---")
        body.append(" & ".join(row) + r" \\")

    body += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{adjustbox}",
        r"",
        r"\vspace{6pt}",
        r"\noindent{\scriptsize" "\n" + tt("legend_pruning") + "\n}",
        r"\endgroup",
    ]
    fragment = "\n".join(body)
    if out_format == "tex":
        return fragment
    return _make_standalone(
        fragment, tt("caption_pruning"), "tab:pruning-cost", "200mm", "70mm"
    )
