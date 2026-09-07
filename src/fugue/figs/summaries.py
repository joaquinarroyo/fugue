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
    load_registry,
)
from fugue.figs.i18n import tt
from fugue.figs.plotter import EXECUTOR_LABELS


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
    #: True when a smaller number is the better one.
    lower_is_better: bool

    def reduce(self, v: pd.Series) -> float:
        return geomean(v) if self.ratio else median(v)


METRICS: tuple[Metric, ...] = (
    Metric("speedup", "r_time", ratio=True, lower_is_better=False),
    Metric("energy", "r_energy", ratio=True, lower_is_better=True),
    Metric("vram", "r_vram", ratio=True, lower_is_better=True),
    Metric("util", "gpu_util_mean", ratio=False, lower_is_better=False),
)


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
    g["series"] = np.where(
        g.get("scheduler").notna() if "scheduler" in g else False,
        g["executor"].astype(str) + ":" + g.get("scheduler").astype(str),
        g["executor"].astype(str),
    )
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
    if np.isnan(value):
        return "---"
    text = f"{value:.2f}" if metric.ratio else f"{value:.1f}"
    return rf"\textbf{{{text}}}" if best else text


def gen_summary_tex(
    groups: pd.DataFrame,
    individual: pd.DataFrame,
    metric: Metric,
    *,
    out_format: str = "tex",
) -> str:
    """One dimension aggregated: over everything, and by workload type."""
    per = _one_scheduler(cells(groups, individual))
    per = per[per.executor != baseline_slug()]
    types = [w for w in workload_slugs() if w in set(per.workload)]
    execs = [e for e in per.executor.unique()]

    ncols = 1 + 2 * (1 + len(types))
    # The abbreviations the merged tables use in their Tipo column, not the
    # facet titles: eight columns of "Búsqueda de hiperparámetros" is a table
    # nobody can set on a page.
    heads = [tt("col_all")] + [TYPE_NAMES.get(w, w) for w in types]
    body = [
        r"\begingroup",
        r"\small",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{} l " + "r" * (2 * (1 + len(types))) + r" @{}}",
        r"\toprule",
        "& "
        + rf"\multicolumn{{{1 + len(types)}}}{{c}}{{\textbf{{{tt('header_no_compile')}}}}}"
        + " & "
        + rf"\multicolumn{{{1 + len(types)}}}{{c}}{{\textbf{{{tt('header_with_compile')}}}}}"
        + r" \\",
        rf"\cmidrule(lr){{2-{1 + len(types) + 1}}}"
        rf"\cmidrule(lr){{{len(types) + 3}-{ncols}}}",
        rf"\textbf{{{tt('col_executor')}}} & "
        + " & ".join(rf"\textbf{{{h}}}" for h in heads * 2)
        + r" \\",
        r"\midrule",
    ]

    def value(ex: str, compiled: bool, workload: str | None) -> float:
        sub = per[(per.executor == ex) & (per.compile.astype(bool) == compiled)]
        if workload:
            sub = sub[sub.workload == workload]
        return metric.reduce(sub[metric.column])

    grid = {
        (ex, c, w): value(ex, c, w)
        for ex in execs
        for c in (False, True)
        for w in [None, *types]
    }
    winner = {}
    for c in (False, True):
        for w in [None, *types]:
            vals = {e: grid[(e, c, w)] for e in execs if not np.isnan(grid[(e, c, w)])}
            if vals:
                pick = min if metric.lower_is_better else max
                winner[(c, w)] = pick(vals, key=lambda e: vals[e])

    for ex in execs:
        row = [EXECUTOR_LABELS.get(ex, ex)]
        for c in (False, True):
            for w in [None, *types]:
                row.append(
                    _fmt(grid[(ex, c, w)], metric, best=winner.get((c, w)) == ex)
                )
        body.append(" & ".join(row) + r" \\")

    body += [
        r"\bottomrule",
        r"\end{tabular}",
        r"",
        r"\vspace{6pt}",
        r"\noindent{\scriptsize" "\n" + tt(f"legend_summary_{metric.slug}") + "\n}",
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
