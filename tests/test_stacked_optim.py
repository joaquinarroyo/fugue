"""Tests for helpers.stacked_optim — per-sub-model hyperparameters over stacked params.

The contract is exactness: training K stacked sub-models with their own
learning rates must land on the same weights as training K separate models with
K separate ``torch.optim`` instances. If it does not, an HPO sweep over lr
silently stops sweeping — every trial trains at the same rate and their
accuracies collapse together, which looks like a modelling result rather than a
bug.

CPU only; no GPU needed.
"""

from __future__ import annotations

import pytest
import torch

from fugue.helpers.stacked_optim import (
    StackedAdam,
    StackedSGD,
    per_submodel_tensor,
)

K = 3
N_FEATURES = 4
STEPS = 5


def _reference_and_stacked(
    lrs: list[float],
    make_stacked,
    make_reference,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Train K separate models and one stacked model on identical data.

    Returns (reference weights per sub-model, stacked weight tensor).
    """
    torch.manual_seed(0)
    init = torch.randn(K, N_FEATURES)
    data = [torch.randn(STEPS, N_FEATURES) for _ in range(K)]
    targets = [torch.randn(STEPS) for _ in range(K)]

    # Reference: one plain parameter + one torch.optim per sub-model.
    ref_params = [init[i].clone().requires_grad_(True) for i in range(K)]
    ref_opts = [make_reference(ref_params[i], lrs[i]) for i in range(K)]
    for step in range(STEPS):
        for i in range(K):
            ref_opts[i].zero_grad()
            loss = ((ref_params[i] @ data[i][step]) - targets[i][step]) ** 2
            loss.backward()
            ref_opts[i].step()

    # Stacked: one (K, N) parameter driven by the stacked optimizer.
    stacked = init.clone().requires_grad_(True)
    opt = make_stacked([stacked], lrs)
    for step in range(STEPS):
        opt.zero_grad()
        total = torch.zeros(())
        for i in range(K):
            total = total + ((stacked[i] @ data[i][step]) - targets[i][step]) ** 2
        total.backward()
        opt.step()

    return ref_params, stacked


def test_sgd_matches_per_model_optimizers_with_distinct_lrs() -> None:
    lrs = [0.01, 0.05, 0.1]

    def make_stacked(params, lr_list):
        return StackedSGD(
            params,
            lr=torch.tensor(lr_list),
            momentum=torch.zeros(K),
            weight_decay=torch.zeros(K),
        )

    ref, stacked = _reference_and_stacked(
        lrs, make_stacked, lambda p, lr: torch.optim.SGD([p], lr=lr)
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-5, atol=1e-6)


def test_sgd_with_momentum_matches() -> None:
    lrs = [0.01, 0.02, 0.03]
    momenta = [0.9, 0.5, 0.0]

    def make_stacked(params, lr_list):
        return StackedSGD(
            params,
            lr=torch.tensor(lr_list),
            momentum=torch.tensor(momenta),
            weight_decay=torch.zeros(K),
        )

    ref, stacked = _reference_and_stacked(
        lrs,
        make_stacked,
        lambda p, lr: torch.optim.SGD(
            [p], lr=lr, momentum=momenta[[0.01, 0.02, 0.03].index(lr)]
        ),
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-5, atol=1e-6)


def test_sgd_with_coupled_weight_decay_matches() -> None:
    """Coupled decay is the case where summing the losses has to be exact.

    SGD folds it into the gradient (``g <- g + lambda*p``), so it rides on the
    same scaling the fused loss changes. Summing the K losses keeps each
    member's gradient at the value it would have had alone, and the decay term
    with it; averaging them would not, which is why the fused loss sums.
    """
    lrs = [0.01, 0.05, 0.1]
    decay = 0.05

    def make_stacked(params, lr_list):
        return StackedSGD(
            params,
            lr=torch.tensor(lr_list),
            momentum=torch.zeros(K),
            weight_decay=torch.full((K,), decay),
        )

    ref, stacked = _reference_and_stacked(
        lrs,
        make_stacked,
        lambda p, lr: torch.optim.SGD([p], lr=lr, weight_decay=decay),
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-5, atol=1e-6)


def test_adam_with_coupled_weight_decay_matches() -> None:
    """The adaptive counterpart: with ``decoupled=False`` the decay goes
    through the moment estimates, so the equivalence has to survive the
    normalisation as well."""
    lrs = [1e-3, 5e-3, 1e-2]
    decay = 0.05

    def make_stacked(params, lr_list):
        return StackedAdam(
            params,
            lr=torch.tensor(lr_list),
            beta1=torch.full((K,), 0.9),
            beta2=torch.full((K,), 0.999),
            eps=torch.full((K,), 1e-8),
            weight_decay=torch.full((K,), decay),
            decoupled=False,
        )

    ref, stacked = _reference_and_stacked(
        lrs,
        make_stacked,
        lambda p, lr: torch.optim.Adam([p], lr=lr, weight_decay=decay),
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-5, atol=1e-6)


def test_adam_matches_per_model_optimizers_with_distinct_lrs() -> None:
    lrs = [1e-3, 5e-3, 1e-2]

    def make_stacked(params, lr_list):
        return StackedAdam(
            params,
            lr=torch.tensor(lr_list),
            beta1=torch.full((K,), 0.9),
            beta2=torch.full((K,), 0.999),
            eps=torch.full((K,), 1e-8),
            weight_decay=torch.zeros(K),
            decoupled=False,
        )

    ref, stacked = _reference_and_stacked(
        lrs, make_stacked, lambda p, lr: torch.optim.Adam([p], lr=lr)
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-5, atol=1e-6)


def test_adamw_decoupled_matches() -> None:
    lrs = [1e-3, 5e-3, 1e-2]

    def make_stacked(params, lr_list):
        return StackedAdam(
            params,
            lr=torch.tensor(lr_list),
            beta1=torch.full((K,), 0.9),
            beta2=torch.full((K,), 0.999),
            eps=torch.full((K,), 1e-8),
            weight_decay=torch.full((K,), 0.01),
            decoupled=True,
        )

    ref, stacked = _reference_and_stacked(
        lrs,
        make_stacked,
        lambda p, lr: torch.optim.AdamW([p], lr=lr, weight_decay=0.01),
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-5, atol=1e-6)


def test_identical_hyperparameters_are_a_no_op_versus_the_plain_path() -> None:
    """The degenerate case must not perturb anything: with all lrs equal the
    stacked optimizer has to behave exactly like the stock one."""
    lrs = [0.05, 0.05, 0.05]

    def make_stacked(params, lr_list):
        return StackedSGD(
            params,
            lr=torch.tensor(lr_list),
            momentum=torch.zeros(K),
            weight_decay=torch.zeros(K),
        )

    ref, stacked = _reference_and_stacked(
        lrs, make_stacked, lambda p, lr: torch.optim.SGD([p], lr=lr)
    )
    for i in range(K):
        torch.testing.assert_close(stacked[i], ref[i], rtol=1e-6, atol=1e-7)


def test_distinct_lrs_actually_diverge() -> None:
    """Guards against a stacked optimizer that silently applies one lr to all K.

    That was a real failure mode: every HPO trial trained at the first job's
    learning rate, so the sweep produced near-identical accuracies.
    """
    torch.manual_seed(0)
    stacked = torch.zeros(K, N_FEATURES, requires_grad=True)
    opt = StackedSGD(
        [stacked],
        lr=torch.tensor([0.0, 0.1, 1.0]),
        momentum=torch.zeros(K),
        weight_decay=torch.zeros(K),
    )
    opt.zero_grad()
    stacked.sum().backward()  # identical gradient of 1 for every entry
    opt.step()

    assert torch.allclose(stacked[0], torch.zeros(N_FEATURES))  # lr=0 → unchanged
    torch.testing.assert_close(stacked[1], torch.full((N_FEATURES,), -0.1))
    torch.testing.assert_close(stacked[2], torch.full((N_FEATURES,), -1.0))


def test_zero_grad_set_to_none_releases_gradients() -> None:
    stacked = torch.zeros(K, N_FEATURES, requires_grad=True)
    opt = StackedSGD(
        [stacked],
        lr=torch.full((K,), 0.1),
        momentum=torch.zeros(K),
        weight_decay=torch.zeros(K),
    )
    stacked.sum().backward()
    assert stacked.grad is not None
    opt.zero_grad(set_to_none=True)
    assert stacked.grad is None


def test_per_submodel_tensor_builds_a_length_k_vector() -> None:
    out = per_submodel_tensor(
        [0.1, 0.2, 0.3], device=torch.device("cpu"), dtype=torch.float32
    )
    assert out.shape == (3,)
    assert out.dtype is torch.float32
    assert out.tolist() == pytest.approx([0.1, 0.2, 0.3])
