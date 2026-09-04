"""Fetch the datasets the experiments use, so no download lands inside a run.

Typical use on a fresh VM:

    fugue prefetch                 # every dataset the experiments name
    fugue prefetch --exp E01:E15   # only what those need

Datasets go to ``./data/`` and are reused through ``Registries.get_dataset()``.

CIFAR and the Toronto mirror
----------------------------
``cs.toronto.edu`` serves the CIFAR tarballs at ~110 kB/s **per connection**,
and drops transfers halfway through (seen: stalled at 108 of 170 MB). With 8
parallel connections the same server manages ~430 kB/s, nearly 4x. So both
tarballs are fetched here with ``aria2c`` before torchvision asks for them:
finding them on disk with the right MD5, it takes them as good and does not
re-download. Without ``aria2c`` this falls back to ``curl`` with retries, which
is slow but works.

Every other source is fast and needs no special treatment: imagenette comes
from S3 (fast.ai), and wikitext/sst2 from HuggingFace's CDN.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from fugue.helpers import paths

# `Registries` is imported where it is used, not here: it pulls torch, and the
# only thing `fugue prefetch --help` has to do is print a page of flags. The
# download itself imports it, by which point the process is going to build
# datasets anyway.

#: Registered datasets no experiment mentions. Nothing needs them; they are
#: here so `--all` can warm a machine completely.
DATASETS_UNUSED = ["flowers102"]


def datasets_for(selection: list[str] | None = None) -> list[str]:
    """Every dataset the experiments name, in catalogue order.

    Read off the experiments rather than written out here. Two literal lists
    used to say it — one of them named after a pair of experiment ids — so a
    dataset of your own was never prefetched, and somebody who does not use
    CIFAR downloaded 340 MB of it anyway.
    """
    from fugue.core.workloads import workload_class
    from fugue.helpers.registries import Registries

    chosen = None
    if selection:
        from fugue.core.campaign import parse_selection

        # The same selector syntax as `fugue run`: ids, ranges, lists, all.
        chosen = set(parse_selection(list(selection), list(Registries.RUNS)))

    wanted: list[str] = []
    for exp_id, cfg in Registries.RUNS.items():
        if chosen is not None and exp_id not in chosen:
            continue
        try:
            pairs = workload_class(cfg.get("type")).model_dataset_pairs(cfg)
        except (ValueError, NotImplementedError):
            continue
        for _, dataset in pairs:
            if dataset and dataset not in wanted:
                wanted.append(dataset)
    return wanted


# Tarballs served by cs.toronto.edu, with the official MD5 — the same one
# torchvision checks.
CIFAR_TARBALLS = {
    "cifar-10-python.tar.gz": (
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "c58f30108f718f92721af3b95e74349a",
    ),
    "cifar-100-python.tar.gz": (
        "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
        "eb9058c3a382ffc7106e4002c42a8d85",
    ),
}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_cifar_tarballs(root: Path) -> None:
    """Fetch the CIFAR tarballs in parallel and verify their MD5."""
    root.mkdir(parents=True, exist_ok=True)
    has_aria = shutil.which("aria2c") is not None
    if not has_aria:
        print("  (aria2c is not installed: falling back to curl, much slower)")

    for name, (url, md5_ok) in CIFAR_TARBALLS.items():
        target = root / name
        if target.exists() and _md5(target) == md5_ok:
            print(f"  {name:<28} already present and verified")
            continue

        print(f"  {name:<28} downloading... ", end="", flush=True)
        t0 = time.time()
        if has_aria:
            cmd = [
                "aria2c",
                "-x8",
                "-s8",
                "-q",
                "--allow-overwrite=true",
                "-d",
                str(root),
                "-o",
                name,
                url,
            ]
        else:
            cmd = ["curl", "-sSL", "--retry", "5", "-o", str(target), url]
        subprocess.run(cmd, check=True)

        dt = time.time() - t0
        got = _md5(target)
        size_mb = target.stat().st_size / 1e6
        if got != md5_ok:
            raise RuntimeError(f"wrong MD5 for {name}: expected {md5_ok}, got {got}")
        print(f"OK {size_mb:.0f} MB in {dt:.0f}s ({size_mb * 1e3 / dt:.0f} kB/s)")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exp",
        nargs="+",
        default=None,
        metavar="EXP_ID",
        help="Only the datasets these experiments use (default: all of them).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help=f"Also fetch registered datasets no experiment uses "
        f"({', '.join(DATASETS_UNUSED)}).",
    )
    # Has to match what the loaders resolve: with a CWD-relative './data'
    # here and $FUGUE_DATA_DIR there, prefetch downloads to a place nobody
    # looks in afterwards.
    parser.add_argument(
        "--root",
        default=str(paths.data_dir()),
        help="Dataset directory (default: $FUGUE_DATA_DIR, else <repo>/data).",
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    targets = datasets_for(args.exp)
    if args.all:
        targets += [d for d in DATASETS_UNUSED if d not in targets]
    if not targets:
        raise SystemExit(
            "fugue prefetch: no experiment names a dataset to fetch."
            + (f" Selected: {' '.join(args.exp)}" if args.exp else "")
        )

    if any(t.startswith("cifar") for t in targets):
        print("CIFAR tarballs (slow mirror, fetched in parallel)")
        print("-" * 60)
        _fetch_cifar_tarballs(root)

    from fugue.helpers.registries import Registries

    print()
    print(f"Prefetching {len(targets)} datasets into {root}/")
    print("-" * 60)
    for name in targets:
        t0 = time.time()
        print(f"  {name:<15} ", end="", flush=True)
        train, test, n_classes, in_shape = Registries.get_dataset(name, root=str(root))
        elapsed = time.time() - t0
        train_n = len(train) if hasattr(train, "__len__") else "?"
        test_n = len(test) if hasattr(test, "__len__") else "?"
        print(
            f"OK  train={train_n} test={test_n} classes={n_classes} "
            f"in_shape={in_shape}  ({elapsed:.1f}s)"
        )

    print("-" * 60)
    print(f"Done. Datasets under {root}/")
