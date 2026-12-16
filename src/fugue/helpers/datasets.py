"""Dataset loaders and their registrations.

Every loader takes ``(root, download)`` and returns a
:class:`~helpers.registries.DatasetBundle`, and is named by import path in
:data:`helpers.registries.DATASETS`.

WHY ``download`` IS A PARAMETER.  Loaders used to hardcode ``download=True``,
so pointing the framework at a machine that already had the data still meant a
round trip to verify (and, on an air-gapped or rate-limited host, a hard
failure with an unhelpful message).  Passing ``download=False`` — which is what
``$FUGUE_OFFLINE`` does — makes every loader use only what is on disk and
fail naming the path it expected.

The storage root comes from ``$FUGUE_DATA_DIR`` (see :mod:`helpers.paths`), so
an existing dataset collection can be reused as-is.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import torchvision
import torchvision.transforms as T

from fugue.helpers.paths import DATA_DIR_ENV, OFFLINE_ENV
from fugue.helpers.registries import DatasetBundle

# Suppress NumPy 2.4 deprecation warning triggered by older torchvision CIFAR pickle loader.
# The loader calls `dtype(align=0)` instead of `align=False`, raising a VisibleDeprecationWarning.
# Registered here rather than before the imports: the warning fires when CIFAR
# data is unpickled, long after import time, so a filter set anywhere in this
# module still precedes it — and this way the file needs no E402 exemption.
warnings.filterwarnings("ignore", message=r".*dtype\(\):\s*align should be passed.*")

# ── Offline support ──────────────────────────────────────────────────────────


def dataset_missing(name: str, root: Path, detail: str = "") -> FileNotFoundError:
    """The error every loader raises when data is absent and downloads are off."""
    return FileNotFoundError(
        f"Dataset {name!r} is not available under {root} and downloads are "
        f"disabled (${OFFLINE_ENV}). Point ${DATA_DIR_ENV} at a directory that "
        f"already contains it, or re-enable downloads. {detail}".rstrip()
    )


def torchvision_split(factory: Any, name: str, root: Path, download: bool, **kwargs):
    """Build one torchvision split, re-raising absence as a clearer error.

    torchvision's own message ("You can use download=True to download it")
    points at an argument the caller cannot reach from the CLI; this names the
    environment variables that actually control it.

    Only rewritten when downloads are off. With them on, a RuntimeError means a
    checksum mismatch or a network failure, and telling the user to "re-enable
    downloads" would be wrong in every clause.
    """
    try:
        return factory(str(root), download=download, **kwargs)
    except RuntimeError as exc:
        if download:
            raise
        raise dataset_missing(name, root) from exc


# ── Built-in dataset registrations ───────────────────────────────────────────


def load_mnist(root: Path, download: bool) -> DatasetBundle:
    tfm = T.Compose([T.ToTensor()])
    train = torchvision_split(
        torchvision.datasets.MNIST, "mnist", root, download, train=True, transform=tfm
    )
    test = torchvision_split(
        torchvision.datasets.MNIST, "mnist", root, download, train=False, transform=tfm
    )
    return DatasetBundle(train, test, 10, (1, 28, 28))


def load_cifar10(root: Path, download: bool) -> DatasetBundle:
    tfm_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    tfm_test = T.Compose([T.ToTensor()])
    train = torchvision_split(
        torchvision.datasets.CIFAR10,
        "cifar10",
        root,
        download,
        train=True,
        transform=tfm_train,
    )
    test = torchvision_split(
        torchvision.datasets.CIFAR10,
        "cifar10",
        root,
        download,
        train=False,
        transform=tfm_test,
    )
    return DatasetBundle(train, test, 10, (3, 32, 32))


def load_cifar100(root: Path, download: bool) -> DatasetBundle:
    tfm_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    tfm_test = T.Compose([T.ToTensor()])
    train = torchvision_split(
        torchvision.datasets.CIFAR100,
        "cifar100",
        root,
        download,
        train=True,
        transform=tfm_train,
    )
    test = torchvision_split(
        torchvision.datasets.CIFAR100,
        "cifar100",
        root,
        download,
        train=False,
        transform=tfm_test,
    )
    return DatasetBundle(train, test, 100, (3, 32, 32))
