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
  places, and UnifiedNN sits +0.08 pp away because vmap reorders the reductions.
  Drawn, that is a row of invisible bars; the numbers are printed to stdout and
  belong in a sentence.

Outputs in out_dir/:
  quality_accuracy.png  -- Δ accuracy vs. secuencial, con la banda del baseline
  quality_loss.png      -- lo mismo para la pérdida, en cambio relativo. La
                           pérdida es más sensible que la accuracy --marca 7
                           celdas contra 5-- porque no necesita que una
                           predicción cambie de lado para moverse.

Standalone usage:
    python -m figs.gen_quality
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import pandas as pd

from figs.i18n import set_lang
from figs.plotter import (
    EXECUTOR_COLORS,
    EXECUTOR_LABELS,
    _save,
    filter_by_gpu,
    load_data,
    resolve_gpu_filter,
)
from helpers import paths

RUNS = paths.runs_dir()
# Regression workloads: 'accuracy' is R² there, not a hit rate.
REGRESSION_EXPS = ("E05", "E06")
COMPARED = ("mp", "ray", "unifiednn")
# Half-width of the baseline band, in standard deviations. Two, not one:
# under normal noise a ±1σ band leaves about a third of the points outside by
# construction, so a mark for "outside the band" would carry no information --
# with ±1σ this figure starred 9 of 39 bars, fewer than chance alone predicts.
# At ±2σ the expected rate drops to ~5%. With n=3 the deviation itself is a
# crude estimate, so the band is indicative and not a formal test; the text
# says so.
BAND_SIGMAS = 2.0


def _job_metrics(
    exp_id: str, timestamp: str, runs_dir: Path
) -> tuple[list[float], list[float]]:
    """Per-job validation accuracy and loss of one group run, from the JSON tree."""
    accs: list[float] = []
    losses: list[float] = []
    for path in sorted((runs_dir / exp_id / timestamp).glob("*/metrics.json")):
        with open(path) as fh:
            m = json.load(fh)
        acc, loss = m.get("final_val_acc"), m.get("final_val_loss")
        if acc is not None:
            accs.append(float(acc))
        if loss is not None:
            losses.append(float(loss))
    return accs, losses


def _csv_metrics(
    individual: pd.DataFrame, group_id: str
) -> tuple[list[float], list[float]]:
    """Per-job validation accuracy and loss of one group, from master_individual.

    Preferred over the JSON tree: the CSV survives the per-run directories.
    Recovering this project's accuracies from dangling git blobs after a VM was
    deleted is the reason the columns exist at all, so reading them here is
    what makes that migration worth its cost.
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
    runs_dir: Path | None = None,
) -> pd.DataFrame:
    """One row per (experiment, executor, run) with the run's quality score.

    HPO keeps the best trial; everything else averages its jobs. See module
    docstring for why.
    """
    individual = pd.DataFrame() if individual is None else individual
    runs_dir = RUNS if runs_dir is None else runs_dir
    rows = []
    for r in groups.itertuples():
        accs, losses = _csv_metrics(individual, r.group_id)
        if not accs:
            accs, losses = _job_metrics(r.exp_id, str(r.timestamp), runs_dir)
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
        seq = sub[sub.executor == "seq"][column].tolist()
        if len(seq) < 2:
            continue
        base = mean(seq)
        for ex in ("seq", *COMPARED):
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

    band = [BAND_SIGMAS * stdev(by[(e, "seq")]) for e in exps]
    # Pad both ends by half a step: with ``step="mid"`` the first and last
    # steps start *at* their point, so without this the leftmost and rightmost
    # experiments end up with the band covering only half their slot.
    xs = [x[0] - 0.5, *x, x[-1] + 0.5]
    bs = [band[0], *band, band[-1]]
    ax.fill_between(
        xs,
        bs,
        [-b for b in bs],
        step="mid",
        color="0.85",
        zorder=0,
        label=f"±{BAND_SIGMAS:.0f} sd del Baseline",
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
    title: str,
    out_dir: Path,
    fname: str,
) -> None:
    """Single panel: classification only.

    The regression pair (E05, E06) is left out on purpose. Its baseline repeats
    bit for bit --- deviation of exactly zero across the three passes --- and
    the strategies land within 0.1 pp, so the panel was a row of invisible
    marks. That is better stated in one sentence of the text than drawn.
    """
    n = len(table.exp_id.unique())
    fig, ax = plt.subplots(figsize=(max(8, n * 0.9), 4.4))
    _draw(ax, table)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Experimento")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title)
    _save(fig, out_dir, fname, tight_rect=(0, 0.06, 1, 1))


def generate(
    groups_raw: pd.DataFrame,
    out_dir: Path,
    gpu_filter: str | None,
    individual_raw: pd.DataFrame | None = None,
    runs_dir: Path | None = None,
) -> None:
    print(f"\n{'=' * 60}")
    print(f"  [quality] invariancia de accuracy y loss ({gpu_filter})")
    df = filter_by_gpu(groups_raw, gpu_filter)
    # torch.compile changes the numerics slightly; keeping one setting makes
    # the comparison about the strategy and nothing else.
    df = df[df["compile"] == False]  # noqa: E712
    # In HPO, Ray runs under four schedulers. Only FIFO trains every trial to
    # the end, which is what the other three executors do, so it is the entry
    # that makes this an equal-work comparison. The pruning schedulers trade
    # accuracy for time on purpose; that belongs with the HPO timing results,
    # not in a figure asking whether concurrency degrades what is learnt.
    df = df[(df.executor != "ray") | df.scheduler.isna() | (df.scheduler == "fifo")]
    scores = collect(df, individual_raw, runs_dir)

    clf = scores[~scores.exp_id.isin(REGRESSION_EXPS)]

    # Reported in the text rather than plotted: with a bit-reproducible
    # baseline these are a row of invisible marks.
    reg = deltas(scores[scores.exp_id.isin(REGRESSION_EXPS)], "acc", relative=False)
    for r in reg.itertuples():
        print(
            f"    [regresión] {r.exp_id} {r.executor:10s} Δ R² = {mean(r.vals):+.3f} pp"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _figure(
        deltas(clf, "acc", relative=False),
        "Δ accuracy vs. Baseline (pp)",
        "Invariancia de la calidad frente a la ejecución secuencial",
        out_dir,
        "quality_accuracy.png",
    )
    _figure(
        deltas(clf, "loss", relative=True),
        "Δ pérdida vs. Baseline (%)",
        "Invariancia de la pérdida de validación (cambio relativo)",
        out_dir,
        "quality_loss.png",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--gpu",
        default="auto",
        help="GPU filter: 'auto', '' for none, or an exact gpu_name.",
    )
    ap.add_argument("--lang", default="es", choices=["es", "en"])
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--runs-dir",
        default=str(paths.runs_dir()),
        help="Directory with the master CSVs and per-run artifacts.",
    )
    args = ap.parse_args()
    set_lang(args.lang)

    # load_data, not a bare read_csv: it resolves gpu_name from the CSV column
    # and backfills the rest from group_summary.json, which a raw read misses.
    runs_dir = Path(args.runs_dir)
    groups, individual = load_data(runs_dir)
    out = (
        Path(args.out)
        if args.out
        else Path("figs") / pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    generate(
        groups,
        out,
        resolve_gpu_filter(groups, args.gpu, label="quality"),
        individual_raw=individual,
        runs_dir=runs_dir,
    )
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
