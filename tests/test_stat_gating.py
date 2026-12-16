"""The unified model's BatchNorm gate.

The gate only matters when a sub-model can stop before the rest of its bucket;
when none can, the bucket switches it off and BatchNorm must make the same
update as with the gate open, up to the order of float operations.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from fugue.strategies.unified_model import MultiModel, _check_gating


def _mlp_bn() -> nn.Module:
    return nn.Sequential(
        nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 4)
    )


def test_gate_off_updates_statistics_as_an_open_gate() -> None:
    torch.manual_seed(0)
    nets = [_mlp_bn(), _mlp_bn()]
    on = MultiModel([copy.deepcopy(n) for n in nets], task="classification")
    off = MultiModel([copy.deepcopy(n) for n in nets], task="classification")
    assert on._use_vmap and off._use_vmap
    off.set_stat_gating(False)
    on.train()
    off.train()
    for _ in range(4):
        batch = torch.randn(16, 8)
        assert torch.allclose(on(batch), off(batch))
    for i in range(2):
        a, b = on.get_sub_model_state(i), off.get_sub_model_state(i)
        # Same update, written in fewer ops with the gate off: equal up to
        # the order of the float operations.
        assert torch.allclose(a["1.running_mean"], b["1.running_mean"], atol=1e-7)
        assert torch.allclose(a["1.running_var"], b["1.running_var"], atol=1e-6)


def test_gate_off_drops_the_gate_buffers_from_vmap() -> None:
    multi = MultiModel([_mlp_bn(), _mlp_bn()], task="classification")
    _, with_gate = multi._vmap_params_buffers()
    multi.set_stat_gating(False)
    _, without = multi._vmap_params_buffers()
    assert any(k.endswith("stat_gate") for k in with_gate)
    assert not any(k.endswith("stat_gate") for k in without)


def _bucket(gating: bool, active: int, k: int = 3) -> Any:
    return cast(
        Any,
        SimpleNamespace(
            multi=SimpleNamespace(_stat_gating=gating),
            active_count=active,
            jobs=[None] * k,
        ),
    )


def test_a_member_finishing_early_with_the_gate_off_is_refused() -> None:
    with pytest.raises(RuntimeError):
        _check_gating(_bucket(gating=False, active=2))


@pytest.mark.parametrize("gating, active", [(True, 2), (False, 3), (False, 0)])
def test_the_check_lets_everything_else_through(gating: bool, active: int) -> None:
    _check_gating(_bucket(gating=gating, active=active))


def test_a_batchnorm_without_statistics_evaluates_with_the_batch() -> None:
    """As nn.BatchNorm does. Asked for eval without statistics, the kernel
    crashes the process."""
    torch.manual_seed(0)
    nets: list[nn.Module] = [
        nn.Sequential(nn.Linear(8, 4), nn.BatchNorm1d(4, track_running_stats=False))
        for _ in range(2)
    ]
    alone = copy.deepcopy(nets[0]).eval()
    multi = MultiModel(nets, task="classification").eval()
    assert multi._use_vmap
    x = torch.randn(16, 8)
    assert torch.allclose(multi(x)[0], alone(x), atol=1e-5)
