"""zero_grad(set_to_none=True) releases every gradient the stacked optimizer holds."""

from __future__ import annotations

from typing import Any

import torch

from fugue.strategies.stacked_optim import _SlicedStacked
from tests.unified_run import job, train_unified


def test_zero_grad_drops_the_views_gradients_too() -> None:
    """At every step of a real run, where a set of K gradients left alive would sit
    next to the new one through the forward and the backward."""
    released: list[int] = []

    def watch(bucket: Any) -> None:
        opt = bucket.opt_fused
        assert isinstance(opt, _SlicedStacked)
        zero_grad = opt.zero_grad

        def checked(set_to_none: bool = True) -> None:
            held: list[torch.Tensor | None] = [p.grad for p in opt._stacked]
            zero_grad(set_to_none=set_to_none)
            assert all(p.grad is None for p in opt._stacked)
            assert all(v.grad is None for views in opt._views for v in views)
            assert not opt._bound
            released.append(sum(g is not None for g in held))

        setattr(opt, "zero_grad", checked)  # noqa: B010 -- mypy refuses the plain form

    train_unified([job(i, lr=lr) for i, lr in enumerate((0.01, 0.02))], on_bucket=watch)
    assert len(released) > 2 and released[-1] > 0
