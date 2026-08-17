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
* **Regression apart.** E05 and E06 predict a continuous target and their
  "accuracy" is R². Mixing them into a panel labelled accuracy would be wrong,
  so they get their own figure.
* **Loss in relative terms.** Absolute loss ranges from ~0.3 (E05) to ~2.5
  (E03, 100 classes); a shared axis in absolute units would show nothing.

Outputs in out_dir/:
  quality_accuracy.png  -- Δ accuracy (clasificación) y Δ R² (regresión)

  quality_loss.png      -- Δ relativo de la pérdida, ambos regímenes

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
from figs.plotter import EXECUTOR_COLORS, EXECUTOR_LABELS, _save, filter_by_gpu

RUNS = Path("runs")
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


def _job_metrics(exp_id: str, timestamp: str) -> tuple[list[float], list[float]]:
    """Per-job validation accuracy and loss of one group run."""
    accs: list[float] = []
    losses: list[float] = []
    for path in sorted((RUNS / exp_id / timestamp).glob("*/metrics.json")):
        with open(path) as fh:
            m = json.load(fh)
        acc, loss = m.get("final_val_acc"), m.get("final_val_loss")
        if acc is not None:
            accs.append(float(acc))
        if loss is not None:
            losses.append(float(loss))
    return accs, losses


def collect(groups: pd.DataFrame) -> pd.DataFrame:
    """One row per (experiment, executor, run) with the run's quality score.

    HPO keeps the best trial; everything else averages its jobs. See module
    docstring for why.
    """
    rows = []
    for r in groups.itertuples():
        accs, losses = _job_metrics(r.exp_id, str(r.timestamp))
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
    """Δ of each executor against sequential, plus sequential's own spread."""
    out = []
    for exp_id, sub in df.groupby("exp_id"):
        seq = sub[sub.executor == "seq"][column].tolist()
        if len(seq) < 2:
            continue
        base, spread = mean(seq), BAND_SIGMAS * stdev(seq)
        row: dict[str, float | str] = {"exp_id": exp_id}
        # The band is the baseline's own run-to-run variation, in the same
        # units as the deltas -- that is what makes "inside the band" mean
        # "indistinguishable from noise".
        row["band"] = 100 * spread / abs(base) if relative else 100 * spread
        for ex in COMPARED:
            vals = sub[sub.executor == ex][column].tolist()
            if not vals:
                continue
            d = mean(vals) - base
            row[ex] = 100 * d / abs(base) if relative else 100 * d
        out.append(row)
    return pd.DataFrame(out).set_index("exp_id").sort_index()


def _draw(ax: plt.Axes, table: pd.DataFrame, subtitle: str) -> None:
    """Bars per executor over the baseline's own run-to-run band."""
    exps = list(table.index)
    x = list(range(len(exps)))

    # The band is drawn per experiment rather than as one width, because the
    # baseline is far steadier in some than in others: 0.0 pp in the regression
    # pair against 3.3 pp in E13.
    band = table["band"].tolist()
    ax.fill_between(
        x,
        band,
        [-b for b in band],
        step="mid",
        color="0.85",
        zorder=0,
        label="±2 sd del Baseline",
    )
    ax.axhline(0, color="0.4", lw=1, zorder=1)

    width = 0.26
    for i, ex in enumerate(COMPARED):
        if ex not in table.columns:
            continue
        vals = table[ex].tolist()
        pos = [xi + (i - 1) * width for xi in x]
        ax.bar(
            pos,
            vals,
            width=width,
            label=EXECUTOR_LABELS.get(ex, ex),
            color=EXECUTOR_COLORS.get(ex),
            zorder=2,
        )
        # Star whatever leaves the baseline's own band: those are the only
        # differences the data can tell apart from noise, so they are the only
        # ones worth arguing about in the text.
        #
        # A zero-width band means the baseline repeated bit for bit, which
        # happens in the regression pair. The criterion degenerates there --
        # every non-zero difference "leaves" a band of width zero -- so those
        # go unmarked rather than starring a gap of eight hundredths of a point
        # next to one of three points.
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
    ax.set_title(subtitle, fontsize=10)
    ax.grid(axis="y", alpha=0.3, zorder=0)


def _figure(
    clf: pd.DataFrame,
    reg: pd.DataFrame,
    ylabel: str,
    title: str,
    out_dir: Path,
    fname: str,
) -> None:
    """Classification and regression side by side, sharing the y axis.

    Sharing the axis is the point of putting them together: on its own scale a
    regression panel would blow up differences of eight hundredths of a point
    into full-height bars. Against the classification scale they read as what
    they are -- flat.
    """
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(max(8, len(clf) * 0.85) + 2, 4.4),
        sharey=True,
        gridspec_kw={"width_ratios": [len(clf), max(len(reg), 1)]},
    )
    _draw(ax1, clf, "Clasificación")
    _draw(ax2, reg, "Regresión (R²)")
    ax1.set_ylabel(ylabel)
    for ax in (ax1, ax2):
        ax.set_xlabel("Experimento")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title)
    # El asterisco de las barras que se salen de la banda se explica en el
    # \caption del documento, no acá: la figura no debe traer texto quemado.
    _save(fig, out_dir, fname, tight_rect=(0, 0.06, 1, 1))


def generate(groups_raw: pd.DataFrame, out_dir: Path, gpu_filter: str | None) -> None:
    print(f"\n{'=' * 60}")
    print(f"  [quality] invariancia de accuracy y loss ({gpu_filter})")
    df = filter_by_gpu(groups_raw, gpu_filter)
    # torch.compile changes the numerics slightly; keeping one setting makes
    # the comparison about the strategy and nothing else.
    df = df[df["compile"] == False]  # noqa: E712
    scores = collect(df)

    clf = scores[~scores.exp_id.isin(REGRESSION_EXPS)]
    reg = scores[scores.exp_id.isin(REGRESSION_EXPS)]

    out_dir.mkdir(parents=True, exist_ok=True)
    _figure(
        deltas(clf, "acc", relative=False),
        deltas(reg, "acc", relative=False),
        "Δ accuracy / R² vs. Baseline (pp)",
        "Invariancia de la calidad: mejor trial en HPO, media en ensamble y CV",
        out_dir,
        "quality_accuracy.png",
    )
    _figure(
        deltas(clf, "loss", relative=True),
        deltas(reg, "loss", relative=True),
        "Δ pérdida vs. Baseline (%)",
        "Invariancia de la pérdida de validación (cambio relativo)",
        out_dir,
        "quality_loss.png",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", default="Tesla T4")
    ap.add_argument("--lang", default="es", choices=["es", "en"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    set_lang(args.lang)

    groups = pd.read_csv(RUNS / "master_groups.csv")
    out = (
        Path(args.out)
        if args.out
        else Path("figs") / pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    )
    generate(groups, out, args.gpu)
    print(f"Done -> {out}")


if __name__ == "__main__":
    main()
