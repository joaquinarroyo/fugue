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

Outputs in out_dir/:
  quality_accuracy.png  -- Δ accuracy vs. sequential, over the baseline's band
  quality_loss.png      -- the same for loss, as a relative change. Loss is
                           more sensitive than accuracy -- it marks 7 cells
                           against 5 -- because it moves without a prediction
                           having to cross to the other side.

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
        for xi, v, b in zip(pos, vals, band):
            if pd.notna(v) and b > 0 and abs(v) > b:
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


def _figure(
    table: pd.DataFrame,
    ylabel: str,
    out_dir: Path,
    fname: str,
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
    # torch.compile changes the numerics slightly; keeping one setting makes
    # the comparison about the strategy and nothing else.
    df = df[df["compile"] == False]  # noqa: E712
    # A pruning scheduler stops trials early, so its run did less work than
    # the executors it would be compared against. It trades accuracy for time
    # on purpose; that belongs with the HPO timing results, not in a figure
    # asking whether concurrency degrades what is learnt. Which schedulers
    # prune is the executor's own declaration, not "ray" and "fifo" spelled
    # out here.
    df = df[~df["scheduler"].isin(pruning_schedulers())]
    scores = collect(df, individual_raw)

    regression = regression_experiments()
    clf = scores[~scores.exp_id.isin(regression)]

    # Reported in the text rather than plotted: with a bit-reproducible
    # baseline these are a row of invisible marks.
    reg = deltas(scores[scores.exp_id.isin(regression)], "acc", relative=False)
    for r in reg.itertuples():
        print(
            f"    [regression] {r.exp_id} {r.executor:10s} "
            f"Δ R² = {mean(r.vals):+.3f} pp"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _figure(
        deltas(clf, "acc", relative=False),
        pt("quality_acc_ylabel"),
        out_dir,
        "quality_accuracy.png",
    )
    _figure(
        deltas(clf, "loss", relative=True),
        pt("quality_loss_ylabel"),
        out_dir,
        "quality_loss.png",
    )


def generate_comparison(ctx) -> None:
    """Entry point for the comparison registry."""
    generate(
        ctx.groups,
        ctx.out_dir,
        ctx.gpu_filter,
        individual_raw=ctx.individual,
    )
