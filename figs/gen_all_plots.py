"""
Orchestrator: renders every figure and table from the master CSVs in one pass.

By default it draws what the results contain: one comparison for the non-HPO
workloads and one for HPO, over whatever experiments are actually there. The
two studies specific to this thesis — the unified-model extension ablation and
the accuracy-parity check — are opt-in, because they answer questions only this
project asked.

Usage:
    fugue plots
    fugue plots --comparison base
    fugue plots --experiments E01 E02 E03
    fugue plots --comparison ablation --ablation-gpu "NVIDIA L4"
    fugue plots --lang en --no-summary
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

import figs.gen_ablation as gen_ablation
import figs.gen_base as gen_base
import figs.gen_hpo as gen_hpo
import figs.gen_quality as gen_quality
from figs.i18n import set_lang
from figs.plotter import (
    BASE_MODES,
    HPO_MODES,
    experiments_for_modes,
    load_data,
    resolve_gpu_filter,
)
from helpers import paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--comparison",
        nargs="+",
        default=["all"],
        metavar="GROUP",
        help=(
            "base, hpo, ablation, quality, all. 'all' means base + hpo; "
            "ablation and quality are project-specific and must be named"
        ),
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        metavar="EXP_ID",
        help="Restrict every comparison to these experiments (default: whatever the results contain).",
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
    args = parser.parse_args(argv)
    set_lang(args.lang)

    # Empty string disables the per-group GPU filter.
    if args.base_gpu == "":
        args.base_gpu = None
    if args.hpo_gpu == "":
        args.hpo_gpu = None
    if args.ablation_gpu == "":
        args.ablation_gpu = None

    # Expand comparison group aliases. "all" is the generic pair; ablation and
    # quality are this project's own studies and only run when asked for by
    # name, so a fresh set of results does not sprout figures about extensions
    # nobody ran.
    requested: set[str] = set()
    for c in args.comparison:
        if c == "all":
            requested.update({"base", "hpo"})
        else:
            requested.add(c)

    runs_dir = Path(args.runs_dir)
    print("Loading data ...")
    groups_raw, individual_raw = load_data(runs_dir)

    # Which experiments each comparison covers comes from the results, not from
    # a list in the source: an id that nobody ran draws nothing, and one this
    # repo never heard of still shows up.
    base_exps = args.experiments or experiments_for_modes(groups_raw, BASE_MODES)
    hpo_exps = args.experiments or experiments_for_modes(groups_raw, HPO_MODES)
    ablation_exps = args.experiments or gen_ablation.ablation_experiments(groups_raw)

    # Resolve "auto" against the rows each comparison actually draws from, so
    # the choice reflects where that study ran instead of a hardcoded card.
    args.base_gpu = resolve_gpu_filter(
        groups_raw,
        args.base_gpu,
        groups_raw["exp_id"].isin(base_exps),
        label="base",
    )
    args.hpo_gpu = resolve_gpu_filter(
        groups_raw,
        args.hpo_gpu,
        groups_raw["exp_id"].isin(hpo_exps),
        label="hpo",
    )
    # The ablation mask has to be the ablation *rows*, not every row of those
    # experiments: they also ran under seq/mp/ray on another card, and counting
    # those picks the wrong GPU and then filters the whole study away.
    if "unn_features" in groups_raw.columns:
        has_unn = groups_raw["unn_features"].notna() & (
            groups_raw["unn_features"].astype(str).str.strip() != ""
        )
    else:
        has_unn = pd.Series(False, index=groups_raw.index)
    args.ablation_gpu = resolve_gpu_filter(
        groups_raw,
        args.ablation_gpu,
        groups_raw["exp_id"].isin(ablation_exps) & has_unn,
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
            experiments=base_exps,
        )

    if "hpo" in requested:
        gen_hpo.generate(
            groups_raw,
            individual_raw,
            root_dir,
            gpu_filter=args.hpo_gpu,
            executors=args.hpo_executors,
            no_summary=args.no_summary,
            experiments=hpo_exps,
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
            experiments=ablation_exps or None,
        )

    for name in ("ablation", "quality"):
        if name not in requested:
            print(f"  [{name}] not requested — `fugue plots --comparison {name}`")

    print(f"Done -> {root_dir}")
