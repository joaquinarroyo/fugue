"""Smoke tests for MultiModel vectorised forward via torch.vmap.

All tests run on CPU (no GPU required) with tiny MLP models.
"""

from __future__ import annotations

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
