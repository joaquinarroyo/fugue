"""The rewrites a vmap bucket applies to its template change the kernel, not the result.

Training through them is checked on the real step, in ``test_unified_training.py``.
This is the one case that step does not reach on a CPU: channels_last inputs, which a
bucket only sees when it is compiled.
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from fugue.strategies.unified_model import MultiModel


def _pointwise_net() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 16, 1, stride=2, bias=False),
        nn.Conv2d(16, 8, 1),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
    )


@pytest.mark.parametrize("channels_last", [False, True])
def test_pointwise_convs_as_matmul_compute_the_same(channels_last: bool) -> None:
    """_pointwise_convs_as_matmul changes the kernel, not the result."""
    from fugue.strategies.unified_model import (
        _pointwise_convs_as_matmul,
        _PointwiseConv2d,
    )

    torch.manual_seed(0)
    nets = [_pointwise_net(), _pointwise_net()]
    a = MultiModel([copy.deepcopy(n) for n in nets], task="classification")
    b = MultiModel([copy.deepcopy(n) for n in nets], task="classification")
    _pointwise_convs_as_matmul(b._base)
    swapped = [m for m in b._base.modules() if isinstance(m, _PointwiseConv2d)]
    assert len(swapped) == 2  # the two 1x1 convs; the 3x3 stays a conv
    a.train()
    b.train()
    x = torch.randn(4, 3, 8, 8)
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    ya, yb = a(x), b(x)
    assert torch.allclose(ya, yb, atol=1e-5)
    ya.square().sum().backward()
    yb.square().sum().backward()
    for (ka, pa), (kb, pb) in zip(a._vparams.items(), b._vparams.items()):
        assert ka == kb
        assert pa.grad is not None and pb.grad is not None
        assert torch.allclose(pa.grad, pb.grad, rtol=1e-4, atol=1e-5), ka
