"""Tests for the task and optimizer registries.

Both replaced a ``match`` that existed twice — once for the per-job executors,
once for the unified model — and the halves could drift apart without failing.
These tests pin the formulas that moved (a wrong loss is a wrong measurement,
not a crash) and the two ways the old code failed quietly: an unknown optimizer
that only one path rejected, and an unknown task scored as classification.
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from fugue.helpers.optimizers import OPTIMIZERS, build_optimizer, get_optimizer
from fugue.helpers.tasks import TaskSpec, get_task, register_task, task_slugs

CPU = torch.device("cpu")


# ── Optimizers ───────────────────────────────────────────────────────────────


def test_the_registered_optimizers_build_what_they_say() -> None:
    params = nn.Linear(2, 2).parameters
    assert isinstance(build_optimizer("sgd", params(), lr=0.1), torch.optim.SGD)
    assert isinstance(build_optimizer("adam", params(), lr=0.1), torch.optim.Adam)
    assert isinstance(build_optimizer("adamw", params(), lr=0.1), torch.optim.AdamW)


def test_optimizer_names_are_case_insensitive() -> None:
    opt = build_optimizer("AdamW", nn.Linear(2, 2).parameters(), lr=0.1)
    assert isinstance(opt, torch.optim.AdamW)


def test_an_unknown_optimizer_names_the_ones_that_exist() -> None:
    with pytest.raises(ValueError, match="unknown optimizer 'lion'"):
        build_optimizer("lion", nn.Linear(2, 2).parameters(), lr=0.1)


def test_every_built_in_has_a_stacked_form() -> None:
    """An optimizer that seq/MPS/Ray accept and the unified model rejects makes
    the two halves of a comparison different experiments."""
    from fugue.strategies.stacked_optim import stacked_builder

    for slug in OPTIMIZERS.names():
        assert callable(stacked_builder(slug)), slug


def test_an_optimizer_without_a_stacked_form_says_so(monkeypatch) -> None:
    from fugue.helpers.optimizers import OptimizerSpec
    from fugue.strategies.stacked_optim import stacked_builder

    spec = OptimizerSpec(slug="toy", build=cast(Any, lambda params, lr, **kw: None))
    monkeypatch.setitem(OPTIMIZERS._entries, "toy", spec)
    with pytest.raises(
        ValueError, match="unknown stacked optimizer 'toy'.*cannot train K sub-models"
    ):
        stacked_builder("toy")


# ── Tasks ────────────────────────────────────────────────────────────────────


def test_prepare_reshapes_what_each_loss_expects() -> None:
    out, y = torch.randn(4, 3), torch.randint(0, 3, (4,))
    assert tuple(get_task("classification").prepare(out, y)[0].shape) == (4, 3)

    reg_out, reg_y = torch.randn(4, 1), torch.randn(4)
    prepared, target = get_task("regression").prepare(reg_out, reg_y)
    assert tuple(prepared.shape) == (4,) and tuple(target.shape) == (4,)

    lm_out, lm_y = torch.randn(2, 5, 7), torch.randint(0, 7, (2, 5))
    flat_out, flat_y = get_task("language_modeling").prepare(lm_out, lm_y)
    assert tuple(flat_out.shape) == (10, 7) and tuple(flat_y.shape) == (10,)


def test_criterion_and_prepare_agree_on_the_loss() -> None:
    """The loss a task computes is the measurement; a reshape that does not
    match its criterion changes the number without raising."""
    out, y = torch.randn(4, 1), torch.randn(4)
    spec = get_task("regression")
    loss = spec.criterion()(*spec.prepare(out, y))
    assert loss.item() == pytest.approx(
        torch.nn.functional.mse_loss(out.squeeze(-1), y).item()
    )


def test_regression_scores_an_r2_not_a_hit_rate() -> None:
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y = torch.tensor([2.0, 4.0, 6.0, 8.0])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    perfect = nn.Linear(1, 1)
    with torch.no_grad():
        perfect.weight.fill_(2.0)
        perfect.bias.zero_()
    metrics = get_task("regression").evaluate(perfect, loader, CPU)
    assert metrics["acc"] == pytest.approx(1.0)
    assert metrics["loss"] == pytest.approx(0.0, abs=1e-9)


def test_classification_scores_the_hit_rate() -> None:
    x = torch.eye(4)
    y = torch.arange(4)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    identity = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        identity.weight.copy_(torch.eye(4) * 10)
    metrics = get_task("classification").evaluate(identity, loader, CPU)
    assert metrics["acc"] == pytest.approx(1.0)
    assert not math.isnan(metrics["loss"])


def test_language_modeling_scores_per_token() -> None:
    class Echo(nn.Module):
        def forward(self, x):  # (B, S) -> (B, S, V) one-hot-ish logits
            return torch.nn.functional.one_hot(x, num_classes=5).float() * 10

    x = torch.randint(0, 5, (3, 4))
    loader = DataLoader(TensorDataset(x, x), batch_size=3)
    metrics = get_task("language_modeling").evaluate(Echo(), loader, CPU)
    assert metrics["acc"] == pytest.approx(1.0)


def test_an_unknown_task_is_refused_not_treated_as_classification() -> None:
    with pytest.raises(ValueError, match="unknown task 'segmentation'"):
        get_task("segmentation")


def test_a_task_without_a_vectorised_kernel_is_flagged() -> None:
    """The unified model checks this flag before batching K sub-models; the
    branchy kernels used to fall through to the classification formula."""
    import fugue.helpers.tasks as tasks

    saved = dict(tasks.TASKS._entries)
    try:
        register_task(
            TaskSpec(
                slug="toy",
                criterion=nn.MSELoss,
                prepare=lambda out, y: (out, y),
                evaluate=lambda m, loader, device: {"loss": 0.0, "acc": 0.0},
            )
        )
        assert "toy" in task_slugs()
        assert get_task("toy").vectorised is False
    finally:
        tasks.TASKS._entries = saved


def test_an_optimizer_is_reachable_under_the_case_it_registered_with() -> None:
    """Lookup lowercases what it is asked for, so storing the slug verbatim
    made a capitalised name unreachable under every spelling, its own
    included — while the error still listed it as registered."""
    from fugue.helpers.optimizers import (
        OPTIMIZERS,
        OptimizerSpec,
        register_optimizer,
    )

    spec = register_optimizer(
        OptimizerSpec(
            slug="TestCasedOpt", build=cast(Any, lambda params, lr, **kw: None)
        )
    )
    try:
        assert get_optimizer("TestCasedOpt") is spec
        assert get_optimizer("testcasedopt") is spec
    finally:
        OPTIMIZERS.unregister("testcasedopt")
