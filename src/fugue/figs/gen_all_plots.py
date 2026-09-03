"""
Orchestrator: renders every figure and table from the master CSVs in one pass.

By default it draws what the results contain — the comparisons registered with
``default=True``, over whatever experiments are actually there. A study answers
a question about one particular thing and is opt-in, so a fresh set of results
does not sprout figures about something nobody ran.

What can be drawn comes from :mod:`figs.comparisons`, including the per-
comparison ``--<slug>-gpu`` and ``--<slug>-executors`` flags. This used to be
an if-chain over four names, each with a call signature of its own and a flag
written out by hand — and the ablation's row filter lived here, which meant the
generic entry point knew what a ``features`` signature was.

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

from fugue.figs.comparisons import Context, comparison_slugs, comparisons, default_slugs
from fugue.figs.i18n import set_lang
from fugue.figs.plotter import load_data, resolve_gpu_filter
from fugue.figs.sizes import set_campaign
from fugue.helpers import paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    slugs = comparison_slugs()
    defaults = default_slugs()
    parser.add_argument(
        "--comparison",
        nargs="+",
        default=["all"],
        choices=[*slugs, "all"],
        metavar="NAME",
        help=(
            f"{', '.join(slugs)}, all. 'all' means {' + '.join(defaults)}; "
            f"the rest are opt-in and must be named"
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

    # One pair of flags per registered comparison. 'auto' picks the GPU most of
    # that comparison's own rows ran on — comparing wall-clock across cards is
    # meaningless, but which card a study used belongs to the data rather than
    # to this script. Pass --<slug>-gpu "" to disable filtering entirely.
    for spec in comparisons():
        group = parser.add_argument_group(f"{spec.slug}: {spec.help}")
        group.add_argument(
            f"--{spec.slug}-gpu",
            default="auto",
            metavar="GPU_NAME",
            help=f"GPU filter for {spec.slug} ('auto', '' for none, or a name).",
        )
        if spec.selectable_executors:
            group.add_argument(
                f"--{spec.slug}-executors",
                nargs="+",
                default=None,
                metavar="EXECUTOR",
                help=f"Executors to draw in {spec.slug}.",
            )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    set_lang(args.lang)

    requested: list[str] = []
    for name in args.comparison:
        for slug in default_slugs() if name == "all" else [name]:
            if slug not in requested:
                requested.append(slug)

    print("Loading data ...")
    groups_raw, individual_raw = load_data(Path(args.runs_dir))
    # The size classes are read off these results, not off the default runs
    # directory: with --runs-dir they would otherwise describe another
    # campaign than the one being drawn.
    set_campaign(groups_raw)

    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    root_dir = Path(args.out_dir) / timestamp
    root_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output -> {root_dir}\n")

    for spec in comparisons():
        if spec.slug not in requested:
            print(
                f"  [{spec.slug}] not requested — `fugue plots --comparison {spec.slug}`"
            )
            continue
        gpu = getattr(args, f"{spec.slug}_gpu")
        spec.generate(
            Context(
                groups=groups_raw,
                individual=individual_raw,
                out_dir=root_dir,
                gpu_filter=resolve_gpu_filter(
                    groups_raw,
                    gpu or None,
                    spec.rows(groups_raw),
                    label=spec.slug,
                ),
                executors=getattr(args, f"{spec.slug}_executors", None),
                experiments=args.experiments,
                no_summary=args.no_summary,
            )
        )

    print(f"Done -> {root_dir}")


if __name__ == "__main__":
    main()
