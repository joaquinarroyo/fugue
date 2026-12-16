"""The unified model's batched kernels, pinned against literal references.

These four kernels are the measurement itself: the loss the K sub-models train
on and the numbers they are scored with. A refactor that changes one of them
does not crash — it reports different results, and nothing in the suite would
notice.

So every case here recomputes the expected value the long way, from the formula
the kernel is supposed to implement (a Python loop over the K sub-models),
rather than comparing against a stored constant that would drift with it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import cast

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from fugue.helpers.tasks import get_task
from fugue.strategies.unified_model import (
    MultiModel,
    _evaluate_per_model,
)


def _ops(task: str):
    """The task's K-sub-model kernels (what the unified model's steps call)."""
    return get_task(task).stacked_ops()


CPU = torch.device("cpu")
K, B, C, S, V = 3, 4, 5, 6, 7


@pytest.fixture(autouse=True)
def _seeded():
    torch.manual_seed(0)


# ── Unfused loss: K independent calls, summed ────────────────────────────────


def _sum(terms: Iterable[torch.Tensor]) -> torch.Tensor:
    """``sum`` over tensors, typed.

    The builtin is ``Tensor | Literal[0]`` because an empty iterable returns
    the int ``0``. That cannot happen here — every call sums over ``range(K)``
    with K a module constant — so the int branch is noise that would otherwise
    need silencing at eight call sites.
    """
    return cast(torch.Tensor, sum(terms))


def test_unfused_classification_shared_target() -> None:
    yp, y = torch.randn(K, B, C), torch.randint(0, C, (B,))
    expected = _sum(F.cross_entropy(yp[i], y) for i in range(K))
    assert _ops("classification").unfused_loss(yp, y, None).item() == pytest.approx(
        expected.item(), rel=1e-6
    )


def test_unfused_classification_per_sub_target_with_mask() -> None:
    yp, y = torch.randn(K, B, C), torch.randint(0, C, (K, B))
    mask = torch.tensor([1.0, 0.0, 1.0])
    expected = _sum(F.cross_entropy(yp[i], y[i]) * mask[i] for i in range(K))
    assert _ops("classification").unfused_loss(yp, y, mask).item() == pytest.approx(
        expected.item(), rel=1e-6
    )


def test_unfused_regression_shared_and_per_sub() -> None:
    yp, y = torch.randn(K, B), torch.randn(B)
    shared = _sum(F.mse_loss(yp[i], y) for i in range(K))
    assert _ops("regression").unfused_loss(yp, y, None).item() == pytest.approx(
        shared.item(), rel=1e-6
    )

    y_per = torch.randn(K, B)
    per = _sum(F.mse_loss(yp[i], y_per[i]) for i in range(K))
    assert _ops("regression").unfused_loss(yp, y_per, None).item() == pytest.approx(
        per.item(), rel=1e-6
    )


def test_unfused_language_modeling_flattens_tokens() -> None:
    yp, y = torch.randn(K, B, S, V), torch.randint(0, V, (B, S))
    expected = _sum(
        F.cross_entropy(yp[i].reshape(B * S, V), y.reshape(B * S)) for i in range(K)
    )
    assert _ops("language_modeling").unfused_loss(yp, y, None).item() == pytest.approx(
        expected.item(), rel=1e-6
    )


# ── Fused loss: one kernel call, same number ─────────────────────────────────


def test_fused_matches_unfused_for_every_task() -> None:
    """The fused kernel exists to be faster, not different: whatever it saves is
    only a saving if the number is the one the unfused path would produce."""
    cases = [
        ("classification", torch.randn(K, B, C), torch.randint(0, C, (B,))),
        ("classification", torch.randn(K, B, C), torch.randint(0, C, (K, B))),
        ("regression", torch.randn(K, B), torch.randn(B)),
        ("regression", torch.randn(K, B), torch.randn(K, B)),
        ("language_modeling", torch.randn(K, B, S, V), torch.randint(0, V, (B, S))),
    ]
    for task, yp, y in cases:
        fused = _ops(task).fused_loss(yp, y, None)
        unfused = _ops(task).unfused_loss(yp, y, None)
        assert fused.item() == pytest.approx(unfused.item(), rel=1e-5), task


def test_fused_mask_zeroes_finished_sub_models() -> None:
    yp, y = torch.randn(K, B, C), torch.randint(0, C, (K, B))
    mask = torch.tensor([1.0, 0.0, 1.0])
    expected = _sum(F.cross_entropy(yp[i], y[i]) * mask[i] for i in range(K))
    assert _ops("classification").fused_loss(yp, y, mask).item() == pytest.approx(
        expected.item(), rel=1e-5
    )


# ── Lockstep loss (shared target, ensemble fast path) ────────────────────────


def test_lockstep_loss_matches_the_per_sub_model_mean() -> None:
    yp, y = torch.randn(K, B, C), torch.randint(0, C, (B,))
    expected = _sum(F.cross_entropy(yp[i], y) for i in range(K))
    assert _ops("classification").lockstep_loss(yp, y).item() == pytest.approx(
        expected.item(), rel=1e-5
    )

    ypr, yr = torch.randn(K, B), torch.randn(B)
    expected_r = _sum(((ypr[i] - yr) ** 2).mean() for i in range(K))
    assert _ops("regression").lockstep_loss(ypr, yr).item() == pytest.approx(
        expected_r.item(), rel=1e-5
    )


# ── One-pass evaluation of K sub-models ──────────────────────────────────────


def _multi_of(models: list[nn.Module], task: str) -> MultiModel:
    return MultiModel(models, task, use_vmap=False)


def test_evaluate_per_model_scores_each_sub_model_separately() -> None:
    """One pass over the loader, K sets of numbers — and they have to be the
    same ones a per-model evaluation would give."""
    x = torch.eye(4)
    y = torch.arange(4)
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    perfect = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        perfect.weight.copy_(torch.eye(4) * 10)
    constant = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        constant.weight.zero_()

    metrics = _evaluate_per_model(
        _multi_of([perfect, constant], "classification"), loader, CPU, "classification"
    )
    assert metrics[0]["acc"] == pytest.approx(1.0)
    assert metrics[1]["acc"] == pytest.approx(0.25)  # all-equal logits: argmax 0


def test_evaluate_per_model_reports_r2_for_regression() -> None:
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y = torch.tensor([2.0, 4.0, 6.0, 8.0])
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    exact = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        exact.weight.fill_(2.0)
    half = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        half.weight.fill_(1.0)

    metrics = _evaluate_per_model(
        _multi_of([exact, half], "regression"), loader, CPU, "regression"
    )
    assert metrics[0]["acc"] == pytest.approx(1.0, abs=1e-6)
    assert metrics[0]["loss"] == pytest.approx(0.0, abs=1e-9)
    assert metrics[1]["acc"] < 1.0
