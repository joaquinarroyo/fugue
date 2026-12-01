"""zero_grad(set_to_none=True) releases every gradient the stacked optimizer holds."""

from __future__ import annotations

import torch

from fugue.helpers.stacked_optim import StackedSGD


def test_zero_grad_drops_the_views_gradients_too() -> None:
    p = torch.nn.Parameter(torch.randn(3, 4))
    k = torch.tensor([0.1, 0.2, 0.3])
    opt = StackedSGD([p], lr=k, momentum=torch.zeros(3), weight_decay=torch.zeros(3))
    p.grad = torch.ones_like(p)
    opt.step()
    old = p.grad
    opt.zero_grad(set_to_none=True)
    assert [q.grad for q in opt._stacked] == [None]
    assert all(v.grad is None for views in opt._views for v in views)
    assert not any(g is old for g in opt._bound)
