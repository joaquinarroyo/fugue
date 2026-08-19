"""
Orchestrator: runs base, HPO, and ablation generators in one pass.

Usage:
    python -m figs.gen_all_plots
    python -m figs.gen_all_plots --comparison base hpo quality
    python -m figs.gen_all_plots --comparison ablation --ablation-gpu "Tesla L4"
    python -m figs.gen_all_plots --base-gpu "Tesla T4" --ablation-gpu "Tesla L4"
    python -m figs.gen_all_plots --lang en --no-summary
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import figs.gen_ablation as gen_ablation
import figs.gen_base as gen_base
import figs.gen_hpo as gen_hpo
import figs.gen_quality as gen_quality
from figs.i18n import set_lang
from figs.plotter import load_data, resolve_gpu_filter
from helpers import paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--comparison",
        nargs="+",
        default=["all"],
        metavar="GROUP",
        help="base, hpo, ablation, quality, all (default: all)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(paths.figs_dir()),
        help="Where the timestamped render directory is created.",
    )
    parser.add_argument(
        "--runs-dir",
        default=str(paths.runs_dir()),
        help="Directory with master CSVs (default: runs).",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip printing the summary table.",
    )
    parser.add_argument(
        "--lang",
        choices=["es", "en"],
        default="es",
        help="Output language: es (default) or en.",
    )
    # Per-group GPU filters. 'auto' picks the GPU most of that comparison's
    # rows ran on — comparing wall-clock across cards is meaningless, but which
    # card a study used belongs to the data, not to this script.
    # Pass --base-gpu "" / --ablation-gpu "" to disable filtering entirely.
    parser.add_argument(
        "--base-gpu",
        default="auto",
        metavar="GPU_NAME",
        help="GPU filter for base comparisons ('auto', '' for none, or a name).",
    )
    parser.add_argument(
        "--hpo-gpu",
        default="auto",
        metavar="GPU_NAME",
        help="GPU filter for HPO comparisons ('auto', '' for none, or a name).",
    )
    parser.add_argument(
        "--ablation-gpu",
        default="auto",
        metavar="GPU_NAME",
        help="GPU filter for ablation comparisons ('auto', '' for none, or a name).",
    )
    # Per-group executor filters
    parser.add_argument(
        "--base-executors",
        nargs="+",
        default=None,
        metavar="EXECUTOR",
        help="Executors for base comparisons.",
    )
    parser.add_argument(
        "--hpo-executors",
        nargs="+",
        default=None,
        metavar="EXECUTOR",
        help="Executors for HPO comparisons.",
    )
    parser.add_argument(
        "--ablation-executors",
        nargs="+",
        default=None,
        metavar="EXECUTOR",
        help="Executors for ablation (unused, kept for CLI uniformity).",
    )
    args = parser.parse_args()
    set_lang(args.lang)

    # Empty string disables the per-group GPU filter.
    if args.base_gpu == "":
        args.base_gpu = None
    if args.hpo_gpu == "":
        args.hpo_gpu = None
    if args.ablation_gpu == "":
        args.ablation_gpu = None

    # Expand comparison group aliases
    requested: set[str] = set()
    for c in args.comparison:
        if c == "all":
            requested.update({"base", "hpo", "ablation", "quality"})
        else:
            requested.add(c)

    runs_dir = Path(args.runs_dir)
    print("Loading data ...")
    groups_raw, individual_raw = load_data(runs_dir)

    # Resolve "auto" against the rows each comparison actually draws from, so
    # the choice reflects where that study ran instead of a hardcoded card.
    if "unn_features" in groups_raw.columns:
        has_unn = groups_raw["unn_features"].notna() & (
            groups_raw["unn_features"].astype(str).str.strip() != ""
        )
    else:
        # Predates the column (or a trimmed schema): no ablation rows to find,
        # and base/hpo must still resolve rather than dying on a KeyError here.
        has_unn = pd.Series(False, index=groups_raw.index)
    args.base_gpu = resolve_gpu_filter(
        groups_raw,
        args.base_gpu,
        groups_raw["exp_id"].isin(gen_base.BASE_EXPS),
        label="base",
    )
    args.hpo_gpu = resolve_gpu_filter(
        groups_raw,
        args.hpo_gpu,
        groups_raw["exp_id"].isin(gen_hpo.HPO_EXPS),
        label="hpo",
    )
    args.ablation_gpu = resolve_gpu_filter(
        groups_raw,
        args.ablation_gpu,
        groups_raw["exp_id"].isin(gen_ablation.ABLATION_EXPS) & has_unn,
        label="ablation",
    )

    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_dir = Path(args.out_dir) / timestamp
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output -> {root_dir}\n")

    if "base" in requested:
        gen_base.generate(
            groups_raw,
            individual_raw,
            root_dir,
            gpu_filter=args.base_gpu,
            executors=args.base_executors,
            no_summary=args.no_summary,
        )

    if "hpo" in requested:
        gen_hpo.generate(
            groups_raw,
            individual_raw,
            root_dir,
            gpu_filter=args.hpo_gpu,
            executors=args.hpo_executors,
            no_summary=args.no_summary,
        )

    if "quality" in requested:
        gen_quality.generate(
            groups_raw,
            root_dir,
            gpu_filter=args.base_gpu,
            individual_raw=individual_raw,
        )

    if "ablation" in requested:
        gen_ablation.generate(
            groups_raw,
            individual_raw,
            root_dir,
            gpu_filter=args.ablation_gpu,
        )

    print(f"Done -> {root_dir}")


if __name__ == "__main__":
    main()
