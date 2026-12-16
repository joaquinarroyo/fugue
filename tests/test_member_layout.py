"""What the unified model asks before compiling a vmap bucket, and how it scores one.

vmap turns every convolution into a grouped one, and Inductor refuses
channels_last for grouped convolutions in training. The bucket asks Inductor's
own heuristic about a single dense member instead -- the member as the unified
model really holds it, vmap-safe norms included. On a T4 that answer was right
for every model the campaign compiles (ResNet-18/50 and MobileNetV3 faster with
channels_last, SimpleCNN slower).

A bucket whose members share their data also scores them in one pass, vmap or
not; the numbers must be the ones each member gets evaluated alone.
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from fugue.helpers.registries import Registries
from fugue.helpers.training import TrainingManager
from fugue.strategies import unified_model as unified
from fugue.strategies.unified_model import (
    MultiModel,
    _evaluate_per_model,
    _member_wants_channels_last,
)


def _member(name: str, classes: int) -> torch.nn.Module:
    """The template the unified model traces: its ``_base``, not a fresh build."""
    models = [Registries.build_module(name, classes, (3, 32, 32)) for _ in range(2)]
    multi = MultiModel(models, task="classification")
    assert multi._use_vmap
    return multi._base


@pytest.mark.parametrize(
    "name, classes, expected",
    [
        ("resnet18", 10, True),
        ("mobilenet_v3_small", 100, True),
        ("simplecnn", 10, False),
    ],
)
def test_the_member_heuristic_matches_what_was_measured(
    name: str, classes: int, expected: bool
) -> None:
    unified._LAYOUT_DECISIONS.clear()
    assert (
        _member_wants_channels_last(_member(name, classes), (3, 32, 32), 8) is expected
    )


def test_the_probe_leaves_the_member_as_it_found_it() -> None:
    unified._LAYOUT_DECISIONS.clear()
    member = _member("resnet18", 10)
    member.eval()
    before = {k: v.clone() for k, v in member.state_dict().items()}
    _member_wants_channels_last(member, (3, 32, 32), 8)
    assert not member.training
    after = member.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_the_answer_is_traced_once_per_architecture(monkeypatch) -> None:
    unified._LAYOUT_DECISIONS.clear()
    calls: list[tuple] = []

    def traced(*args) -> bool:
        calls.append(args)
        return True

    monkeypatch.setattr(unified, "_trace_layout_decision", traced)
    member = _member("simplecnn", 10)
    assert _member_wants_channels_last(member, (3, 32, 32), 8)
    assert _member_wants_channels_last(member, (3, 32, 32), 8)
    assert len(calls) == 1
    _member_wants_channels_last(member, (3, 32, 32), 16)  # another batch size
    assert len(calls) == 2


def test_a_model_without_convolutions_is_not_traced(monkeypatch) -> None:
    unified._LAYOUT_DECISIONS.clear()
    monkeypatch.setattr(
        unified, "_trace_layout_decision", lambda *a: pytest.fail("traced")
    )
    mlp = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 2))
    assert _member_wants_channels_last(mlp, (3, 2, 2), 4) is False


def test_a_model_that_cannot_be_traced_keeps_the_default() -> None:
    class Untraceable(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 3, 1)

        def forward(self, x):
            if x.sum() > 0:  # data-dependent control flow: make_fx refuses it
                return self.conv(x)
            return -x

    unified._LAYOUT_DECISIONS.clear()
    assert _member_wants_channels_last(Untraceable(), (3, 4, 4), 2) is False


@pytest.mark.parametrize("name", ["simplecnn", "resnet18"])
def test_one_pass_over_a_vmap_bucket_scores_each_member_as_alone(name: str) -> None:
    torch.manual_seed(0)
    models = [Registries.build_module(name, 10, (3, 32, 32)) for _ in range(3)]
    for m in models:  # trained-looking running stats, distinct per member
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                assert mod.running_mean is not None and mod.running_var is not None
                mod.running_mean.uniform_(-0.5, 0.5)
                mod.running_var.uniform_(0.5, 2.0)
    multi = MultiModel(models, task="classification")
    assert multi._use_vmap
    data = TensorDataset(torch.randn(20, 3, 32, 32), torch.randint(0, 10, (20,)))
    loader = DataLoader(data, batch_size=8)
    cpu = torch.device("cpu")

    together = _evaluate_per_model(multi, loader, cpu, "classification")

    for i, scored in enumerate(together):
        alone = Registries.build_module(name, 10, (3, 32, 32))
        alone.load_state_dict(multi.get_sub_model_state(i))
        expected = TrainingManager._evaluate(alone, loader, cpu)
        assert scored["acc"] == pytest.approx(expected["acc"])
        assert scored["loss"] == pytest.approx(expected["loss"], rel=1e-5)


def test_the_template_holds_no_memory_and_the_forward_still_runs() -> None:
    """functional_call swaps in the stacked tensors, so the template can live on
    meta: same outputs, no storage."""
    torch.manual_seed(0)
    models = [Registries.build_module("simplecnn", 10, (3, 32, 32)) for _ in range(2)]
    multi = MultiModel(models, task="classification")
    x = torch.randn(4, 3, 32, 32)
    multi.eval()
    before = multi(x)
    multi._base.to("meta")
    after = multi(x)
    assert all(p.is_meta for p in multi._base.parameters())
    assert torch.allclose(before, after)
