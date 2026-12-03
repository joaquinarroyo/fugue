"""Smoke tests for MultiModel vectorised forward via torch.vmap.

All tests run on CPU (no GPU required) with tiny MLP models.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from fugue.core.executors.unified import MultiModel

# ---------------------------------------------------------------------------
# Tiny MLP fixture
# ---------------------------------------------------------------------------


def _mlp(in_dim: int = 8, out_dim: int = 4, hidden: int = 16) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


def _clone_models(template: nn.Module, K: int) -> list[nn.Module]:
    """Return K deep-copies of ``template`` sharing the same initial weights."""
    import copy

    return [copy.deepcopy(template) for _ in range(K)]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_vmap_forward_matches_sequential_K3() -> None:
    """K=3 identical MLPs: vmap forward must match K sequential calls."""
    torch.manual_seed(0)
    template = _mlp()
    models = _clone_models(template, 3)

    x = torch.randn(5, 8)  # batch=5

    # Reference: stack K sequential forward passes.
    ref = torch.stack([m(x) for m in models], dim=0)  # (3, 5, 4)

    multi = MultiModel(models, task="classification")
    assert multi._use_vmap, "K=3 must use vmap path"

    out = multi(x)
    assert out.shape == (3, 5, 4)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=0.0)


def test_vmap_forward_per_sub_K3() -> None:
    """K=3 with distinct input per sub-model: vmap forward_per_sub matches sequential."""
    torch.manual_seed(1)
    template = _mlp()
    models = _clone_models(template, 3)

    # Different input for each sub-model.
    xs = torch.randn(3, 5, 8)  # (K, B, in_dim)

    ref = torch.stack([m(xs[i]) for i, m in enumerate(models)], dim=0)

    multi = MultiModel(models, task="classification")
    out = multi.forward_per_sub(xs)
    assert out.shape == (3, 5, 4)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=0.0)


def test_vmap_backward_gradients_flow() -> None:
    """Gradients must flow to all stacked parameters after a backward pass."""
    torch.manual_seed(2)
    template = _mlp()
    models = _clone_models(template, 3)

    x = torch.randn(5, 8)
    y = torch.randint(0, 4, (3, 5))  # (K, B)

    multi = MultiModel(models, task="classification")
    multi.train()

    out = multi(x)  # (3, 5, 4)
    import torch.nn.functional as F

    loss = sum(F.cross_entropy(out[i], y[i]) for i in range(3))
    loss.backward()  # type: ignore[union-attr]

    for name, param in multi._vparams.items():
        assert param.grad is not None, f"_vparams[{name!r}] has no gradient"
        assert param.grad.abs().sum() > 0, f"_vparams[{name!r}] gradient is all zero"


def test_K1_path_unchanged() -> None:
    """K=1 must use the legacy eager path (no vmap) and match direct model output."""
    torch.manual_seed(3)
    m = _mlp()

    x = torch.randn(5, 8)
    ref = m(x).unsqueeze(0)  # (1, 5, 4)

    multi = MultiModel([m], task="classification")
    assert not multi._use_vmap, "K=1 must NOT use vmap path"
    assert hasattr(multi, "models"), "K=1 must keep nn.ModuleList"

    out = multi(x)
    assert out.shape == (1, 5, 4)
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=0.0)


def test_vmap_optimizer_step_changes_params() -> None:
    """An optimizer step over multi.parameters() must mutate the stacked params."""
    torch.manual_seed(4)
    template = _mlp()
    models = _clone_models(template, 3)

    x = torch.randn(5, 8)
    y = torch.randint(0, 4, (5,))

    multi = MultiModel(models, task="classification")
    multi.train()

    # Snapshot before step.
    before = {k: v.detach().clone() for k, v in multi._vparams.items()}

    opt = torch.optim.SGD(list(multi.parameters()), lr=0.1)
    opt.zero_grad()

    import torch.nn.functional as F

    out = multi(x)  # (3, 5, 4)
    # Simple scalar loss over all sub-models.
    loss = sum(F.cross_entropy(out[i], y) for i in range(3))
    loss.backward()  # type: ignore[union-attr]
    opt.step()

    for name, param in multi._vparams.items():
        assert not torch.equal(param.detach(), before[name]), (
            f"_vparams[{name!r}] did not change after optimizer step"
        )


def _mlp_bn(in_dim: int = 8, out_dim: int = 4, hidden: int = 16) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


@pytest.mark.parametrize("gating", [True, False])
def test_stacked_batchnorm_statistics_match_a_plain_one(gating: bool) -> None:
    """The vmap path updates the running statistics by hand instead of letting
    the kernel do it — that is the only place a per-sub-model gate can act.
    The hand-written update has to be PyTorch's own, not an approximation of
    it, so a stacked sub-model and the same net trained alone must agree."""
    import copy

    torch.manual_seed(0)
    net = _mlp_bn()
    alone = copy.deepcopy(net)
    multi = MultiModel([copy.deepcopy(net), _mlp_bn()], task="classification")
    assert multi._use_vmap
    # Both forms of the update: the gate as a tensor, and the shorter one
    # taken when the bucket switches the gate off.
    multi.set_stat_gating(gating)

    multi.train()
    alone.train()
    for _ in range(5):
        batch = torch.randn(16, 8)
        multi(batch)
        alone(batch)

    state = multi.get_sub_model_state(0)
    # Through the state_dict rather than the attribute: it is what the eval
    # pass loads, and it comes back typed as tensors.
    ref = alone.state_dict()
    assert torch.allclose(state["1.running_mean"], ref["1.running_mean"], atol=1e-6)
    assert torch.allclose(state["1.running_var"], ref["1.running_var"], atol=1e-5)
    # The gate is runtime state; it must not leak into a state_dict meant for
    # the plain nn.BatchNorm the eval pass loads it into.
    assert not any(k.endswith("stat_gate") for k in state)
    _mlp_bn().load_state_dict(state)


def test_a_finished_sub_model_stops_tracking_statistics() -> None:
    """A sub-model that exhausts its epoch budget keeps being dispatched — the
    batched shape has to stay constant — and freezing it means masking its
    loss and zeroing its lr. Neither reaches BatchNorm, whose buffers are
    written by the forward. Without the gate it goes on absorbing batches it
    is no longer training on. Its neighbours must be unaffected."""
    torch.manual_seed(0)
    multi = MultiModel([_mlp_bn() for _ in range(3)], task="classification")
    assert multi._use_vmap

    multi.train()
    for _ in range(3):
        multi(torch.randn(16, 8))
    before = [multi.get_sub_model_state(i)["1.running_mean"].clone() for i in range(3)]

    multi.close_stat_gates(1)
    # A validation pass in between must not reopen it.
    multi.eval()
    multi.train()
    for _ in range(5):
        multi(torch.randn(16, 8) * 3 + 5)

    drift = [
        (multi.get_sub_model_state(i)["1.running_mean"] - before[i]).abs().max()
        for i in range(3)
    ]
    assert drift[1] == 0.0
    assert drift[0] > 0.1 and drift[2] > 0.1


def _relu_net() -> nn.Module:
    return nn.Sequential(
        nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(inplace=True), nn.Linear(16, 4)
    )


def test_out_of_place_activations_give_the_same_gradients() -> None:
    """_drop_inplace changes how the backward is computed, not what it is."""
    import copy

    from fugue.core.executors.unified import _drop_inplace

    torch.manual_seed(0)
    nets = [_relu_net(), _relu_net()]
    a = MultiModel([copy.deepcopy(n) for n in nets], task="classification")
    b = MultiModel([copy.deepcopy(n) for n in nets], task="classification")
    _drop_inplace(b._base)
    assert not any(getattr(m, "inplace", False) for m in b._base.modules())
    a.train()
    b.train()
    x = torch.randn(16, 8)
    a(x).square().sum().backward()
    b(x).square().sum().backward()
    for (ka, pa), (kb, pb) in zip(a._vparams.items(), b._vparams.items()):
        assert ka == kb
        assert pa.grad is not None and pb.grad is not None
        assert torch.equal(pa.grad, pb.grad), ka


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
    import copy

    from fugue.core.executors.unified import (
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
