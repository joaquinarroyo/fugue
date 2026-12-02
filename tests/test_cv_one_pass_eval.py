"""K-fold members scored in one pass give what each would score on its own sides."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fugue.core.executors.unified import MultiModel, _evaluate_partitions
from fugue.helpers.registries import Registries
from fugue.helpers.splitting import SplitSpec, Splitter
from fugue.helpers.training import TrainingManager

CPU = torch.device("cpu")


@pytest.mark.parametrize("name", ["simplecnn", "resnet18"])
def test_one_pass_matches_each_member_alone(name: str) -> None:
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(30, 3, 32, 32), torch.randint(0, 10, (30,)))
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
        Splitter.resolve(data, None, SplitSpec(kind="kfold", split_id=i, seed=0, k=k))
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


def test_anything_but_flat_partitions_keeps_the_per_member_path() -> None:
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
