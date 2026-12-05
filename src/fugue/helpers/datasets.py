"""Dataset loaders and their registrations.

Every loader takes ``(root, download)`` and returns a
:class:`~helpers.extensions.DatasetBundle`.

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

import os
import tarfile
import urllib.request
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset

from fugue.helpers.extensions import DatasetBundle, register_dataset
from fugue.helpers.paths import DATA_DIR_ENV, OFFLINE_ENV

# Suppress NumPy 2.4 deprecation warning triggered by older torchvision CIFAR pickle loader.
# The loader calls `dtype(align=0)` instead of `align=False`, raising a VisibleDeprecationWarning.
# Registered here rather than before the imports: the warning fires when CIFAR
# data is unpickled, long after import time, so a filter set anywhere in this
# module still precedes it — and this way the file needs no E402 exemption.
warnings.filterwarnings("ignore", message=r".*dtype\(\):\s*align should be passed.*")

# ── NLP dataset helpers ──────────────────────────────────────────────────────


class _WordTokenizer:
    """Minimal word-level tokenizer with a fixed-size vocabulary.

    Self-contained (no HF Hub download): build vocabulary from the WikiText
    train split, cap to ``vocab_size`` most-frequent tokens, reserve ``<pad>``
    and ``<unk>``.  Designed so the Transformer LM hits ~12M parameters with a
    moderate vocabulary (e.g. 6500), matching the paper's reported size.
    """

    PAD = 0
    UNK = 1

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.itos: list[str] = ["<pad>", "<unk>"]
        self.stoi: dict[str, int] = {"<pad>": 0, "<unk>": 1}

    def fit(self, lines: list[str]) -> None:
        from collections import Counter

        counter: Counter = Counter()
        for line in lines:
            counter.update(line.split())
        most_common = counter.most_common(self.vocab_size - len(self.itos))
        for tok, _ in most_common:
            self.stoi[tok] = len(self.itos)
            self.itos.append(tok)

    def encode(self, line: str) -> list[int]:
        return [self.stoi.get(t, self.UNK) for t in line.split()]


class WikiTextLM(Dataset):
    """Sliding-window next-token-prediction dataset over WikiText-2.

    Each item is a pair ``(x, y)`` with ``x = ids[i:i+seq_len]`` and
    ``y = ids[i+1:i+seq_len+1]`` (both shape ``(seq_len,)``, dtype int64).
    The full corpus is concatenated and split into non-overlapping windows
    so one epoch covers the corpus exactly once.
    """

    def __init__(self, ids: torch.Tensor, seq_len: int):
        # Trim to a multiple of seq_len + 1 so every window is complete
        n_windows = (len(ids) - 1) // seq_len
        self.seq_len = seq_len
        self.n_windows = n_windows
        self.ids = ids[: n_windows * seq_len + 1]

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        x = self.ids[start : start + self.seq_len].long()
        y = self.ids[start + 1 : start + 1 + self.seq_len].long()
        return x, y


class SST2Dataset(Dataset):
    """SST-2 wrapped as ``((input_ids, attention_mask) stacked, label)`` items.

    Tokenization is done eagerly at construction time using the XLM-RoBERTa
    tokenizer (``xlm-roberta-base``).  Each sample is stored as a stacked
    tensor of shape ``(2, max_length)`` so the standard ``(x, y)`` collate
    path keeps working — ``XLMRobertaWrapper`` knows how to split the stack
    back into ids/mask.
    """

    def __init__(self, examples, max_length: int = 128):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        # ``examples`` is a HF datasets.Dataset; convert to lists eagerly so
        # DataLoader workers don't each re-tokenize from scratch.
        sentences = [ex["sentence"] for ex in examples]
        labels = [int(ex["label"]) for ex in examples]
        enc = tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        # Stack ids + mask along a new dim so DataLoader collate works as usual.
        self.x = torch.stack([enc["input_ids"], enc["attention_mask"]], dim=1)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


# ── Offline support ──────────────────────────────────────────────────────────


def _missing(name: str, root: Path, detail: str = "") -> FileNotFoundError:
    """The error every loader raises when data is absent and downloads are off."""
    return FileNotFoundError(
        f"Dataset {name!r} is not available under {root} and downloads are "
        f"disabled (${OFFLINE_ENV}). Point ${DATA_DIR_ENV} at a directory that "
        f"already contains it, or re-enable downloads. {detail}".rstrip()
    )


@contextmanager
def _hf_offline(enabled: bool) -> Iterator[None]:
    """Force HuggingFace libraries to read only their local cache.

    ``datasets`` and ``transformers`` have no per-call ``download`` flag; they
    read these environment variables instead, so offline mode is applied by
    setting them for the duration of the load and restoring them after.
    """
    if not enabled:
        yield
        return
    keys = ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE")
    previous = {k: os.environ.get(k) for k in keys}
    os.environ.update(dict.fromkeys(keys, "1"))
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _torchvision_split(factory: Any, name: str, root: Path, download: bool, **kwargs):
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
        raise _missing(name, root) from exc


# ── Built-in dataset registrations ───────────────────────────────────────────


@register_dataset("mnist")
def _load_mnist(root: Path, download: bool) -> DatasetBundle:
    tfm = T.Compose([T.ToTensor()])
    train = _torchvision_split(
        torchvision.datasets.MNIST, "mnist", root, download, train=True, transform=tfm
    )
    test = _torchvision_split(
        torchvision.datasets.MNIST, "mnist", root, download, train=False, transform=tfm
    )
    return DatasetBundle(train, test, 10, (1, 28, 28))


@register_dataset("cifar10")
def _load_cifar10(root: Path, download: bool) -> DatasetBundle:
    tfm_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    tfm_test = T.Compose([T.ToTensor()])
    train = _torchvision_split(
        torchvision.datasets.CIFAR10,
        "cifar10",
        root,
        download,
        train=True,
        transform=tfm_train,
    )
    test = _torchvision_split(
        torchvision.datasets.CIFAR10,
        "cifar10",
        root,
        download,
        train=False,
        transform=tfm_test,
    )
    return DatasetBundle(train, test, 10, (3, 32, 32))


@register_dataset("cifar100")
def _load_cifar100(root: Path, download: bool) -> DatasetBundle:
    tfm_train = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    tfm_test = T.Compose([T.ToTensor()])
    train = _torchvision_split(
        torchvision.datasets.CIFAR100,
        "cifar100",
        root,
        download,
        train=True,
        transform=tfm_train,
    )
    test = _torchvision_split(
        torchvision.datasets.CIFAR100,
        "cifar100",
        root,
        download,
        train=False,
        transform=tfm_test,
    )
    return DatasetBundle(train, test, 100, (3, 32, 32))


@register_dataset("flowers102")
def _load_flowers102(root: Path, download: bool) -> DatasetBundle:
    tfm_train = T.Compose(
        [
            T.Resize(256),
            T.RandomResizedCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
        ]
    )
    tfm_test = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
        ]
    )
    train = _torchvision_split(
        torchvision.datasets.Flowers102,
        "flowers102",
        root,
        download,
        split="train",
        transform=tfm_train,
    )
    test = _torchvision_split(
        torchvision.datasets.Flowers102,
        "flowers102",
        root,
        download,
        split="val",
        transform=tfm_test,
    )
    return DatasetBundle(train, test, 102, (3, 224, 224))


#: Share of California Housing held out for evaluation: the usual 80/20 split.
_CAL_HOUSING_TEST_FRACTION = 0.2


@register_dataset("cal_housing")
def _load_cal_housing(root: Path, download: bool) -> DatasetBundle:
    from sklearn.datasets import fetch_california_housing

    # Cache under the framework's data root rather than scikit-learn's global
    # home, so $FUGUE_DATA_DIR governs this dataset like every other one.
    try:
        data = fetch_california_housing(
            data_home=str(root / "sklearn"), download_if_missing=download
        )
    except OSError as exc:
        raise _missing("cal_housing", root) from exc
    X = torch.tensor(data.data, dtype=torch.float32)
    y = torch.tensor(data.target, dtype=torch.float32)
    # The dataset ships without a test split. Hold one out, fixed by its own
    # seed rather than the job's, so every executor and every repetition
    # trains and evaluates on the same rows; evaluating on the training rows
    # would say nothing about generalisation.
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
    n_test = int(round(_CAL_HOUSING_TEST_FRACTION * len(X)))
    test_idx, train_idx = order[:n_test], order[n_test:]
    # Standardized with the training rows' statistics only, so nothing about
    # the held-out rows leaks into the inputs the model trains on.
    mean, std = X[train_idx].mean(dim=0), X[train_idx].std(dim=0) + 1e-7
    X = (X - mean) / std
    train = torch.utils.data.TensorDataset(X[train_idx], y[train_idx])
    test = torch.utils.data.TensorDataset(X[test_idx], y[test_idx])
    return DatasetBundle(train, test, 1, (8,))


@register_dataset("wikitext")
def _load_wikitext(root: Path, download: bool) -> DatasetBundle:
    # WikiText-2 raw via HF datasets, word-level tokenizer to keep
    # vocabulary small (~6.5k after capping by frequency) so the
    # 6-layer/512-dim Transformer lands near the 12M-param target.
    seq_len = 128
    vocab_size = 6500
    cache_root = os.path.join(root, "hf_cache")
    # Checked before importing ``datasets`` so an offline run with no cache
    # reports the missing data rather than a missing optional dependency.
    if download:
        os.makedirs(cache_root, exist_ok=True)
    elif not os.path.isdir(cache_root):
        raise _missing("wikitext", root, f"Expected an HF cache at {cache_root}.")

    from datasets import load_dataset

    with _hf_offline(not download):
        ds_train = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split="train",
            cache_dir=cache_root,
        )
        ds_test = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split="test",
            cache_dir=cache_root,
        )
    tok = _WordTokenizer(vocab_size)
    tok.fit([ex["text"] for ex in ds_train if ex["text"].strip()])

    def _to_ids(split) -> torch.Tensor:
        out: list[int] = []
        for ex in split:
            line = ex["text"]
            if not line.strip():
                continue
            out.extend(tok.encode(line))
        return torch.tensor(out, dtype=torch.long)

    train = WikiTextLM(_to_ids(ds_train), seq_len)
    test = WikiTextLM(_to_ids(ds_test), seq_len)
    # Returned ``n_classes`` is repurposed as vocab size for LM.
    return DatasetBundle(train, test, vocab_size, (seq_len,))


@register_dataset("sst2")
def _load_sst2(root: Path, download: bool) -> DatasetBundle:
    cache_root = os.path.join(root, "hf_cache")
    # Checked before importing ``datasets`` — see the note in the wikitext loader.
    if download:
        os.makedirs(cache_root, exist_ok=True)
    elif not os.path.isdir(cache_root):
        raise _missing("sst2", root, f"Expected an HF cache at {cache_root}.")

    from datasets import load_dataset

    with _hf_offline(not download):
        raw = load_dataset("nyu-mll/glue", "sst2", cache_dir=cache_root)
        # GLUE SST-2's "test" split is unlabeled (label=-1); use the
        # validation split for evaluation as is standard practice.
        train = SST2Dataset(raw["train"])
        test = SST2Dataset(raw["validation"])
    # in_shape carries the tokenized layout: (2 channels = ids+mask, seq_len)
    return DatasetBundle(train, test, 2, (2, 128))


@register_dataset("imagenette")
def _load_imagenette(root: Path, download: bool) -> DatasetBundle:
    # Imagenette: 10-class subset of ImageNet from fastai.
    # HF Hub `frgfm/imagenette` dataset uses Python loading scripts
    # that recent versions of `datasets` rejected as deprecated;
    # we download the fastai tarball directly and use torchvision's
    # ImageFolder, which is the native layout of the extracted data.
    URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
    target_dir = os.path.join(root, "imagenette2-320")
    tar_path = os.path.join(root, "imagenette2-320.tgz")

    if not os.path.isdir(target_dir):
        if not download:
            raise _missing("imagenette", root, f"Expected {target_dir}.")
        os.makedirs(root, exist_ok=True)
        if not os.path.isfile(tar_path):
            urllib.request.urlretrieve(URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=root)

    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)
    tfm_train = T.Compose(
        [
            T.Resize(256),
            T.RandomResizedCrop(224),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(imagenet_mean, imagenet_std),
        ]
    )
    tfm_test = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(imagenet_mean, imagenet_std),
        ]
    )

    train = torchvision.datasets.ImageFolder(
        os.path.join(target_dir, "train"), transform=tfm_train
    )
    test = torchvision.datasets.ImageFolder(
        os.path.join(target_dir, "val"), transform=tfm_test
    )
    return DatasetBundle(train, test, 10, (3, 224, 224))
