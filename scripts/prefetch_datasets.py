"""Prefetch all datasets used by E01-E16 to avoid lazy downloads during benchmarks.

Run once after cloning the repo on a fresh machine (e.g. a new GCP VM):

    python -m scripts.prefetch_datasets

Datasets are written to ``./data/`` and reused via the project's standard
``Registries.get_dataset()`` cache.  Total disk footprint ≈ 350 MB; download
time on a typical connection ≈ 1-2 minutes.

The script intentionally only loads the small datasets that E01-E16 actually
use (mnist, cifar10, cifar100, cal_housing).  Flowers102 is registered but
not referenced by the current experiment set; pass --all to include it.
"""

from __future__ import annotations

import argparse
import time

from helpers.registries import Registries


DATASETS_E01_E16 = ["mnist", "cifar10", "cifar100", "cal_housing"]
DATASETS_OPTIONAL = ["flowers102"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include optional datasets (flowers102).",
    )
    parser.add_argument("--root", default="./data", help="Datasets root dir.")
    args = parser.parse_args()

    targets = DATASETS_E01_E16 + (DATASETS_OPTIONAL if args.all else [])

    print(f"Prefetching {len(targets)} datasets to {args.root}/")
    print("-" * 60)
    for name in targets:
        t0 = time.time()
        print(f"  {name:<15} ", end="", flush=True)
        train, test, n_classes, in_shape = Registries.get_dataset(name, root=args.root)
        elapsed = time.time() - t0
        train_n = len(train) if hasattr(train, "__len__") else "?"
        test_n = len(test) if hasattr(test, "__len__") else "?"
        print(
            f"OK  train={train_n} test={test_n} classes={n_classes} "
            f"in_shape={in_shape}  ({elapsed:.1f}s)"
        )

    print("-" * 60)
    print(f"All datasets ready under {args.root}/")


if __name__ == "__main__":
    main()
