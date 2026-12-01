"""A compiled vmap bucket gets the layout decision one member gets alone.

vmap turns every convolution into a grouped one, and Inductor refuses
channels_last for grouped convolutions in training. The bucket asks Inductor's
own heuristic about a single dense member instead; on a T4 that choice was
right for every model the campaign compiles (ResNet-18/50 and MobileNetV3
faster with channels_last, SimpleCNN slower).
"""

from __future__ import annotations

import pytest
import torch

from fugue.core.executors.unified import _member_wants_channels_last
from fugue.helpers.registries import Registries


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
    model = Registries.build_module(name, classes, (3, 32, 32))
    assert (
        _member_wants_channels_last(model, (3, 32, 32), 8, torch.device("cpu"))
        is expected
    )


def test_a_model_that_cannot_be_traced_keeps_the_default() -> None:
    class Untraceable(torch.nn.Module):
        def forward(self, x):
            if x.sum() > 0:  # data-dependent control flow: make_fx refuses it
                return x
            return -x

    assert (
        _member_wants_channels_last(Untraceable(), (3, 4, 4), 2, torch.device("cpu"))
        is False
    )
