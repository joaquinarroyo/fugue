"""Fetch the datasets the experiments use, so no download lands inside a run.

Typical use, before the first run on a machine:

    fugue prefetch                        # every dataset the experiments name
    fugue prefetch --exp demo-ensemble    # only what those need
    fugue prefetch --all                  # every registered dataset

Datasets go to the data directory and are reused through
``Registries.get_dataset()``.

Two steps per dataset. First the files it declares (``register_dataset(...,
downloads=...)``, see :class:`helpers.registries.Download`): mirrors tried in
order, each file kept only if its MD5 is the declared one. That is for a source
the loader's own library fetches slowly or unreliably — the CIFAR tarballs
from Toronto, for one. ``aria2c`` (8 connections) is used when installed,
otherwise ``curl`` with retries. Then the loader runs once, with downloads on,
and fetches whatever else it needs the way it always does.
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

# `Registries` is imported where it is used, not here: it pulls torch through
# the loaders, and the only thing `fugue prefetch --help` has to do is print a
# page of flags.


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


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_cmd(url: str, target: Path, has_aria: bool) -> list[str]:
    if has_aria:
        return [
            "aria2c",
            "-x8",
            "-s8",
            "-q",
            "--allow-overwrite=true",
            "-d",
            str(target.parent),
            "-o",
            target.name,
            url,
        ]
    return ["curl", "-fsSL", "--retry", "5", "-o", str(target), url]


def fetch_downloads(dataset: str, root: Path) -> None:
    """Fetch the files ``dataset`` declares, trying each mirror in order.

    A mirror that fails or hands back a file with the wrong MD5 is skipped and
    the next one tried; only when every mirror fails does this raise.
    """
    from fugue.helpers.registries import DATASETS, DOWNLOADS

    files = DOWNLOADS.get(DATASETS.key(dataset), ())
    if not files:
        return
    root.mkdir(parents=True, exist_ok=True)
    has_aria = shutil.which("aria2c") is not None

    for file in files:
        target = root / file.filename
        if target.exists() and _md5(target) == file.md5:
            print(f"  {file.filename:<28} already present and verified")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)

        errors: list[str] = []
        for url in file.urls:
            host = url.split("/")[2]
            print(f"  {file.filename:<28} from {host}... ", end="", flush=True)
            t0 = time.time()
            try:
                subprocess.run(_download_cmd(url, target, has_aria), check=True)
            except subprocess.CalledProcessError as exc:
                print(f"failed (exit {exc.returncode})")
                errors.append(f"{host}: exit {exc.returncode}")
                continue

            dt = max(time.time() - t0, 1e-3)
            got = _md5(target)
            if got != file.md5:
                print(f"wrong MD5 ({got})")
                errors.append(f"{host}: wrong MD5 {got}")
                target.unlink(missing_ok=True)
                continue
            size_mb = target.stat().st_size / 1e6
            print(f"OK {size_mb:.0f} MB in {dt:.0f}s ({size_mb * 1e3 / dt:.0f} kB/s)")
            break
        else:
            raise RuntimeError(
                f"could not fetch {file.filename} (expected MD5 {file.md5}): "
                + "; ".join(errors)
            )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="fugue prefetch",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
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
        help="Every registered dataset, whether an experiment uses it or not.",
    )
    # Has to match what the loaders resolve: with a CWD-relative './data'
    # here and $FUGUE_DATA_DIR there, prefetch downloads to a place nobody
    # looks in afterwards.
    parser.add_argument(
        "--root",
        default=str(paths.data_dir()),
        help=(
            "Dataset directory (default: $FUGUE_DATA_DIR, else <repo>/data in "
            "a clone, ~/.cache/fugue/data installed)."
        ),
    )
    args = parser.parse_args(argv)

    root = Path(args.root)
    targets = datasets_for(args.exp)
    if args.all:
        from fugue.helpers.registries import DATASETS

        targets += [d for d in DATASETS.names() if d not in targets]
    if not targets:
        raise SystemExit(
            "fugue prefetch: no experiment names a dataset to fetch."
            + (f" Selected: {' '.join(args.exp)}" if args.exp else "")
        )

    from fugue.helpers.registries import DATASETS, DOWNLOADS, Registries

    declared = [t for t in targets if DOWNLOADS.get(DATASETS.key(t))]
    if declared:
        print("Declared files (mirrors in order, MD5-checked)")
        print("-" * 60)
        for name in declared:
            fetch_downloads(name, root)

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
