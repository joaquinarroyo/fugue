"""A tiny synthetic model and two datasets, for smoke-testing every executor.

No download, no extra dependency, a couple of seconds per run: the point is to
drive the whole pipeline — workload expansion, executor, loss, metric, results
row — not to learn anything. Registering it through ``$FUGUE_PLUGINS`` also
exercises the plugin path itself.

On a GPU host, one command covers the four executors:

    FUGUE_PLUGINS=tests/smoke_plugin.py fugue run \\
        --model smoke_net --dataset smoke_clf --k 4 --epochs 1 \\
        --exec seq mp ray unified_model --no-save-results

``--no-save-results`` keeps the master CSVs clean: a smoke run is not a
measurement and has no business in the results file.

The regression dataset is there because the loss, the metric and the batched
kernels all take a different path for it:

    FUGUE_PLUGINS=tests/smoke_plugin.py fugue run \\
        --model smoke_net --dataset smoke_reg --task regression \\
        --type cv --k 3 --epochs 1 --exec unified_model --no-save-results
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from fugue.helpers.extensions import DatasetBundle, register_dataset, register_model


@register_model("smoke_net")
def build_smoke_net(n_classes: int, in_shape: tuple[int, ...]) -> nn.Module:
    n_in = 1
    for dim in in_shape:
        n_in *= dim
    return nn.Sequential(
        nn.Flatten(), nn.Linear(n_in, 16), nn.ReLU(), nn.Linear(16, n_classes)
    )


@register_dataset("smoke_clf")
def load_smoke_clf(root, download) -> DatasetBundle:
    """Two linearly separable blobs: learnable in one epoch, so a run that
    reports nonsense accuracy is telling you something."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(512, 8, generator=g)
    y = (x[:, 0] + x[:, 1] > 0).long()
    return DatasetBundle(
        train=TensorDataset(x[:384], y[:384]),
        test=TensorDataset(x[384:], y[384:]),
        n_classes=2,
        in_shape=(8,),
    )


@register_dataset("smoke_reg")
def load_smoke_reg(root, download) -> DatasetBundle:
    """An exactly linear target: R² should come out at essentially 1.0."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(512, 8, generator=g)
    y = 2.0 * x[:, 0] - x[:, 1]
    return DatasetBundle(
        train=TensorDataset(x[:384], y[:384]),
        test=TensorDataset(x[384:], y[384:]),
        n_classes=1,
        in_shape=(8,),
    )
