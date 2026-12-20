"""Tests for strategies.stacked_optim that are not about training.

That the stacked optimizers train each member as its own ``torch.optim`` would is
checked on the real step, in ``test_unified_training.py``.
"""

from __future__ import annotations

import pytest
import torch

from fugue.strategies.stacked_optim import per_submodel_tensor


def test_per_submodel_tensor_builds_a_length_k_vector() -> None:
    out = per_submodel_tensor(
        [0.1, 0.2, 0.3], device=torch.device("cpu"), dtype=torch.float32
    )
    assert out.shape == (3,)
    assert out.dtype is torch.float32
    assert out.tolist() == pytest.approx([0.1, 0.2, 0.3])
