"""Quality-invariance plots: do the strategies degrade what the models learn?

The claim the thesis needs is not "the accuracies are similar" but something
stronger and checkable: **the gap between strategies is smaller than the gap
the sequential baseline shows against itself** across repeated runs. So every
panel plots the difference against sequential and draws the baseline's own
run-to-run spread as a band. A point inside the band is indistinguishable from
noise.

Three deliberate choices, all of which have to travel with the figure or the
numbers cannot be read:

* **Best trial for HPO, mean for ensemble and CV.** In HPO the answer is the
  best configuration found, not the average over configurations -- averaging
  would reward a search that never explores. In ensembles and CV every member
  is part of the answer, so the mean is what matters.
* **Ray under FIFO in HPO.** Ray runs four schedulers there, but only FIFO
  trains every trial to the end, which is what the other three executors do.
  Comparing against a pruning scheduler would be comparing different amounts
  of work. What pruning costs and buys belongs with the HPO timing results.
* **Regression reported, not plotted.** In E05 and E06 the training is bit-for-bit
  deterministic: sequential, MPS and Ray return the identical R² to ten decimal
  places, and the unified model sits +0.08 pp away because vmap reorders the reductions.
  Drawn, that is a row of invisible bars; the numbers are printed to stdout and
  belong in a sentence.

Outputs in out_dir/, one pair per torch.compile setting -- the numerics differ
between them, so the invariance has to be shown for each rather than assumed to
carry. The pairs share y limits, because the document stacks them:

  quality_accuracy.png          -- Δ accuracy vs. sequential, over the
                                   baseline's band, uncompiled
  quality_loss.png              -- the same for loss, as a relative change.
                                   Loss is more sensitive than accuracy -- it
                                   marks 7 cells against 5 -- because it moves
                                   without a prediction having to cross to the
                                   other side.
  quality_accuracy_compile.png  -- the accuracy panel on the compiled cut
  quality_loss_compile.png      -- the loss panel on the compiled cut

Called by ``fugue plots``; not a command of its own:
    fugue plots --comparison quality
"""

from __future__ import annotations

from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import pandas as pd

from fugue.core.executors import baseline_slug, parallel_slugs, pruning_schedulers
from fugue.figs.gen_tables import load_registry
from fugue.figs.i18n import pt
from fugue.figs.plotter import (
    EXECUTOR_COLORS,
    EXECUTOR_LABELS,
    FIG_HEIGHT_IN,
    FIG_WIDTH_IN,
    _save,
    filter_by_gpu,
    keep_fullest_features,
    keys_above,
    style_axes,
)


def regression_experiments(reg: dict | None = None) -> set[str]:
    """Experiments whose 'accuracy' is an R², not a hit rate.

    Read off each definition's ``task`` instead of a literal pair of ids: which
    experiments regress is a property of what they train, and the two lists
    diverge the moment somebody adds one.
    """
    registry = reg if reg is not None else load_registry()
    return {
        exp_id
        for exp_id, cfg in registry.items()
        if cfg.get("task") == "regression"
        or (
            cfg.get("models")
            and all(e.get("task") == "regression" for e in cfg["models"])
        )
    }


COMPARED = tuple(parallel_slugs())
# Half-width of the baseline band, in standard deviations. Two, not one:
# under normal noise a ±1σ band leaves about a third of the points outside by
# construction, so a mark for "outside the band" would carry no information --
# with ±1σ this figure starred 9 of 39 bars, fewer than chance alone predicts.
# At ±2σ the expected rate drops to ~5%. With n=3 the deviation itself is a
# crude estimate, so the band is indicative and not a formal test; the text
# says so.
BAND_SIGMAS = 2.0


def _csv_metrics(
    individual: pd.DataFrame, group_id: str
) -> tuple[list[float], list[float]]:
    """Per-job validation accuracy and loss of one group, from master_individual.

    These used to be read by globbing each run's ``metrics.json``. That tree no
    longer exists: every metric is a column now, which is what stops a deleted
    results directory from taking the accuracies with it.
    """
    if individual.empty or "final_val_acc" not in individual.columns:
        return [], []
    rows = individual[individual["group_id"] == group_id]
    accs = rows["final_val_acc"].dropna().astype(float).tolist()
    losses = (
        rows["final_val_loss"].dropna().astype(float).tolist()
        if "final_val_loss" in rows.columns
        else []
    )
    return accs, losses


def collect(
    groups: pd.DataFrame,
    individual: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per (experiment, executor, run) with the run's quality score.

    HPO keeps the best trial; everything else averages its jobs. See module
    docstring for why.
    """
    individual = pd.DataFrame() if individual is None else individual
    rows = []
    for r in groups.itertuples():
        accs, losses = _csv_metrics(individual, r.group_id)
        if not accs:
            continue
        pick = max if r.mode == "hpo" else mean
        rows.append(
            {
                "exp_id": r.exp_id,
                "executor": r.executor,
                "mode": r.mode,
                "acc": pick(accs),
                # The loss of the best trial is not the best loss, so it is
                # taken from the same aggregation to stay consistent.
                "loss": min(losses)
                if r.mode == "hpo" and losses
                else (mean(losses) if losses else float("nan")),
            }
        )
    return pd.DataFrame(rows)


def deltas(df: pd.DataFrame, column: str, relative: bool) -> pd.DataFrame:
    """One row per (experiment, executor) with every run's Δ against sequential.

    Keeps the individual runs, not just their mean: the baseline's own three
    points are what make the claim legible without asking the reader to trust
    an abstract band. ``vals`` holds one Δ per repetition -- per run, not per
    job, because in HPO the jobs differ enormously by design (that is the
    sweep) and their spread would say nothing about degradation.
    """
    out = []
    for exp_id, sub in df.groupby("exp_id"):
        seq = sub[sub.executor == baseline_slug()][column].tolist()
        if len(seq) < 2:
            continue
        base = mean(seq)
        for ex in (baseline_slug(), *COMPARED):
            vals = sub[sub.executor == ex][column].tolist()
            if not vals:
                continue
            deltas_pp = [
                (100 * (v - base) / abs(base) if relative else 100 * (v - base))
                for v in vals
            ]
            out.append({"exp_id": exp_id, "executor": ex, "vals": deltas_pp})
    return pd.DataFrame(out)


def _draw(ax: plt.Axes, table: pd.DataFrame) -> None:
    """One bar per executor over the baseline's own run-to-run band.

    Bars rather than one dot per repetition: with nine experiments and four
    executors the dot version drew 108 marks and stopped being readable. The
    spread it showed is already summarised by the band, which is what the
    reader has to compare against anyway.
    """
    exps = sorted(table.exp_id.unique())
    x = list(range(len(exps)))
    by = {(r.exp_id, r.executor): r.vals for r in table.itertuples()}

    band = [BAND_SIGMAS * stdev(by[(e, baseline_slug())]) for e in exps]

    def _detectable(e: str, ex: str, delta: float) -> bool:
        """Whether one bar leaves the noise, tested against the right spread.

        The shaded band is the baseline's own scatter, which is what a reader
        needs to judge magnitude. The *test* needs something else: a difference
        of two means has the variance of both, so the threshold is
        ``2·sqrt(sb² + sx²)`` and not ``2·sb``. Using the baseline alone made
        the criterion too tight and starred cells that a proper interval
        covers -- in the compiled branch, half of them.

        A baseline that returns the same number on all three runs makes
        ``sb = 0``. That is not a band of width zero to be compared against, it
        is an estimate the three runs cannot produce: with no scatter to
        measure, nothing is distinguishable from it. Those cells go unstarred
        rather than starring on any deviation at all, which is what a zero
        threshold did -- one of them for 0.08 points.
        """
        sb = stdev(by[(e, baseline_slug())])
        sx = stdev(by[(e, ex)]) if (e, ex) in by and len(by[(e, ex)]) > 1 else 0.0
        pooled = (sb**2 + sx**2) ** 0.5
        return pooled > 0 and abs(delta) > BAND_SIGMAS * pooled

    # Pad both ends by half a step: with ``step="mid"`` the first and last
    # steps start *at* their point, so without this the leftmost and rightmost
    # experiments end up with the band covering only half their slot.
    # A whole slot past each end, not half: with `step="mid"` the last value
    # only reaches the midpoint, so half a slot left the band short of the
    # frame on the right while the left one filled it.
    xs = [x[0] - 1.0, *x, x[-1] + 1.0]
    bs = [band[0], *band, band[-1]]
    ax.fill_between(
        xs,
        bs,
        [-b for b in bs],
        step="mid",
        color="0.85",
        zorder=0,
        label=pt("quality_band").format(sigmas=f"{BAND_SIGMAS:.0f}"),
    )
    ax.axhline(0, color="0.4", lw=1, zorder=1)

    width = 0.26
    for i, ex in enumerate(COMPARED):
        vals = [mean(by[(e, ex)]) if (e, ex) in by else float("nan") for e in exps]
        pos = [xi + (i - 1) * width for xi in x]
        ax.bar(
            pos,
            vals,
            width=width,
            label=EXECUTOR_LABELS.get(ex, ex),
            color=EXECUTOR_COLORS.get(ex),
            zorder=2,
        )
        # Star whatever leaves the band: those are the only differences the
        # data can tell apart from noise, so they are the only ones the text
        # has to account for.
        for xi, v, e in zip(pos, vals, exps):
            if pd.notna(v) and _detectable(e, ex, v):
                ax.annotate(
                    "*",
                    (xi, v),
                    textcoords="offset points",
                    xytext=(0, 3 if v >= 0 else -11),
                    ha="center",
                    fontsize=13,
                    zorder=3,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(exps)
    ax.set_xlim(-0.6, len(exps) - 0.4)
    ax.grid(axis="y", alpha=0.3, zorder=0)


def _span(tables: list[pd.DataFrame]) -> tuple[float, float] | None:
    """Y limits wide enough for every table, or None if there is nothing to draw.

    The compiled and uncompiled cuts are drawn as two figures the document
    stacks, so they are sized on the union of their points: read one above the
    other on separate scales, a taller bar in the lower panel would look like a
    larger deviation when it is a smaller one.
    """
    vals = [
        v
        for t in tables
        if not t.empty and "vals" in t.columns
        for row in t["vals"]
        for v in row
    ]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    pad = 0.12 * (hi - lo) if hi > lo else 1.0
    return lo - pad, hi + pad


def _figure(
    table: pd.DataFrame,
    ylabel: str,
    out_dir: Path,
    fname: str,
    ylim: tuple[float, float] | None = None,
) -> None:
    """Single panel: classification only.

    The regression pair (E05, E06) is left out on purpose. Its baseline repeats
    bit for bit --- deviation of exactly zero across the three passes --- and
    the strategies land within 0.1 pp, so the panel was a row of invisible
    marks. That is better stated in one sentence of the text than drawn.
    """
    if table.empty or "exp_id" not in table.columns:
        # Nothing to compare against the baseline: results with no sequential
        # runs, or none that recorded accuracy. Saying so beats an
        # AttributeError from an empty frame, which is what this did on the
        # first results set that was not this project's campaign.
        print(f"  [quality] no comparable runs for {fname} — skipping.")
        return
    fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN), layout="constrained")
    _draw(ax, table)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(pt("quality_xlabel"))
    style_axes(ax, grid="y")
    keys_above(ax, ax.get_legend_handles_labels()[0])
    _save(fig, out_dir, fname)


def generate(
    groups_raw: pd.DataFrame,
    out_dir: Path,
    gpu_filter: str | None,
    individual_raw: pd.DataFrame | None = None,
) -> None:
    print(f"\n{'=' * 60}")
    print(f"  [quality] invariancia de accuracy y loss ({gpu_filter})")
    df, _ = keep_fullest_features(filter_by_gpu(groups_raw, gpu_filter))
    # A pruning scheduler stops trials early, so its run did less work than
    # the executors it would be compared against. It trades accuracy for time
    # on purpose; that belongs with the HPO timing results, not in a figure
    # asking whether concurrency degrades what is learnt. Which schedulers
    # prune is the executor's own declaration, not "ray" and "fifo" spelled
    # out here.
    df = df[~df["scheduler"].isin(pruning_schedulers())]

    regression = regression_experiments()
    out_dir.mkdir(parents=True, exist_ok=True)

    # torch.compile changes the numerics -- CUDA Graph capture, and in the
    # unified model the ambient streams are dropped -- so the conclusion does
    # not carry from one cut to the other on its own. Both are drawn, one cut
    # per figure, and the reader is told which is which. Compile is not folded
    # into the panel as a series the way the timing figures do it: that would
    # be six bars per experiment over thirteen experiments, and this panel
    # already stopped being readable at 108 marks.
    cuts = [
        (False, ""),
        (True, "_compile"),
    ]
    tables: dict[tuple[bool, str], pd.DataFrame] = {}
    for compiled, _suffix in cuts:
        sub = df[df["compile"] == compiled]
        scores = collect(sub, individual_raw)
        clf = scores[~scores.exp_id.isin(regression)]
        tables[(compiled, "acc")] = deltas(clf, "acc", relative=False)
        tables[(compiled, "loss")] = deltas(clf, "loss", relative=True)

        if not compiled:
            # Reported in the text rather than plotted: with a bit-reproducible
            # baseline these are a row of invisible marks.
            reg = deltas(scores[scores.exp_id.isin(regression)], "acc", relative=False)
            for r in reg.itertuples():
                print(
                    f"    [regression] {r.exp_id} {r.executor:10s} "
                    f"Δ R² = {mean(r.vals):+.3f} pp"
                )

    # The smallest difference this design could have caught, per cell. The
    # chapter concludes that concurrency does not degrade quality, and that
    # conclusion is only as strong as what three runs can resolve: without
    # this number, "no difference detected" and "no difference" read alike.
    for compiled, _ in cuts:
        mdes = []
        for e in sorted(tables[(compiled, "acc")].exp_id.unique()):
            sub = tables[(compiled, "acc")]
            by_e = {r.executor: r.vals for r in sub[sub.exp_id == e].itertuples()}
            sb = stdev(by_e[baseline_slug()]) if baseline_slug() in by_e else 0.0
            for ex in COMPARED:
                if ex in by_e and len(by_e[ex]) > 1:
                    mdes.append(BAND_SIGMAS * (sb**2 + stdev(by_e[ex]) ** 2) ** 0.5)
        if mdes:
            mdes.sort()
            print(
                f"    [mde] compile={compiled}: mínima diferencia detectable "
                f"mediana {mdes[len(mdes) // 2]:.2f} pp, "
                f"rango [{mdes[0]:.2f}, {mdes[-1]:.2f}] "
                f"({len(mdes)} celdas)"
            )

    for metric, ylabel_key, stem in (
        ("acc", "quality_acc_ylabel", "quality_accuracy"),
        ("loss", "quality_loss_ylabel", "quality_loss"),
    ):
        span = _span([tables[(c, metric)] for c, _ in cuts])
        for compiled, suffix in cuts:
            _figure(
                tables[(compiled, metric)],
                pt(ylabel_key),
                out_dir,
                f"{stem}{suffix}.png",
                ylim=span,
            )


def generate_comparison(ctx) -> None:
    """Entry point for the comparison registry."""
    generate(
        ctx.groups,
        ctx.out_dir,
        ctx.gpu_filter,
        individual_raw=ctx.individual,
    )
