"""K-fold members scored in one pass give what each would score on its own sides."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec, Splitter
from fugue.helpers.training import TrainingManager
from fugue.strategies.unified_model import MultiModel, _evaluate_partitions

CPU = torch.device("cpu")


class _Images(Dataset):
    """A dataset with a ``transform``, read the way torchvision's are."""

    def __init__(self, n: int, transform) -> None:
        g = torch.Generator().manual_seed(0)
        self.data = torch.randn(n, 3, 32, 32, generator=g)
        self.targets = torch.randint(0, 10, (n,), generator=g)
        self.transform = transform
        # torchvision's combined pair, which eval_view rebuilds per copy.
        self.target_transform = None
        self.transforms = (transform, None)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int):
        return self.transform(self.data[i]), int(self.targets[i])


def _augment(x):  # the training transform: a flip
    return torch.flip(x, dims=[-1])


def _plain(x):  # the test transform
    return x


@pytest.mark.parametrize("name", ["simplecnn", "resnet18"])
def test_one_pass_matches_each_member_alone(name: str) -> None:
    """With a training and a test transform, as the real datasets have, and a
    fold count that does not divide the samples."""
    torch.manual_seed(0)
    data, test = _Images(31, _augment), _Images(4, _plain)
    k = 3
    models = [Registries.build_module(name, 10, (3, 32, 32)) for _ in range(k)]
    for m in models:
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                assert mod.running_mean is not None and mod.running_var is not None
                mod.running_mean.uniform_(-0.5, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
    multi = MultiModel(models, task="classification")
    assert multi._use_vmap
    folds = [
        Splitter.resolve(data, test, SplitSpec(kind="kfold", split_id=i, seed=0, k=k))
        for i in range(k)
    ]
    jobs = [SimpleNamespace(task="classification", batch_size=8, amp=False)] * k
    s = SimpleNamespace(
        multi=multi,
        jobs=jobs,
        train_evals=[f.train_eval for f in folds],
        val_loaders=[DataLoader(f.val, batch_size=8) for f in folds],
        eval_workers=0,
        seeds=[0] * k,
    )

    result = _evaluate_partitions(s, CPU)  # type: ignore[arg-type]
    assert result is not None
    train_metrics, val_metrics = result

    for i, fold in enumerate(folds):
        alone = Registries.build_module(name, 10, (3, 32, 32))
        alone.load_state_dict(multi.get_sub_model_state(i))
        for side, got in (
            (fold.train_eval, train_metrics[i]),
            (fold.val, val_metrics[i]),
        ):
            expected = TrainingManager._evaluate(
                alone, DataLoader(side, batch_size=8), CPU
            )
            assert got["acc"] == pytest.approx(expected["acc"])
            assert got["loss"] == pytest.approx(expected["loss"], rel=1e-4)


def test_a_subsampled_side_keeps_the_per_member_path() -> None:
    data, test = _Images(12, _augment), _Images(4, _plain)
    spec = SplitSpec(kind="kfold", split_id=0, seed=0, k=2, train_frac=0.5)
    fold = Splitter.resolve(data, test, spec)
    models = [Registries.build_module("simplecnn", 10, (3, 32, 32)) for _ in range(2)]
    s = SimpleNamespace(
        multi=MultiModel(models, task="classification"),
        jobs=[SimpleNamespace(task="classification", batch_size=4, amp=False)] * 2,
        train_evals=[fold.train_eval] * 2,
        val_loaders=[DataLoader(fold.val)] * 2,
        eval_workers=0,
        seeds=[0, 0],
    )
    assert _evaluate_partitions(s, CPU) is None  # type: ignore[arg-type]


def test_sides_that_are_not_subsets_keep_the_per_member_path() -> None:
    models = [Registries.build_module("simplecnn", 10, (3, 32, 32)) for _ in range(2)]
    multi = MultiModel(models, task="classification")
    data = TensorDataset(torch.randn(8, 3, 32, 32), torch.randint(0, 10, (8,)))
    s = SimpleNamespace(
        multi=multi,
        jobs=[SimpleNamespace(task="classification", batch_size=4, amp=False)] * 2,
        train_evals=[data, data],
        val_loaders=[DataLoader(data), DataLoader(data)],
        eval_workers=0,
        seeds=[0, 0],
    )
    assert _evaluate_partitions(s, CPU) is None  # type: ignore[arg-type]


def test_a_split_that_repeats_samples_keeps_the_per_member_path() -> None:
    from torch.utils.data import Subset

    data = _Images(8, _plain)
    models = [Registries.build_module("simplecnn", 10, (3, 32, 32)) for _ in range(2)]
    side = Subset(data, [0, 0, 1, 2])
    s = SimpleNamespace(
        multi=MultiModel(models, task="classification"),
        jobs=[SimpleNamespace(task="classification", batch_size=4, amp=False)] * 2,
        train_evals=[side, side],
        val_loaders=[DataLoader(Subset(data, [3, 4]))] * 2,
        eval_workers=0,
        seeds=[0, 0],
    )
    assert _evaluate_partitions(s, CPU) is None  # type: ignore[arg-type]
