"""Gradient clipping, which E17's transformer needs to train at SGD lr 5.0.

Without it the model diverged to NaN in every configuration, AMP's scaler then
skipped every step, and the weights froze: E17 timed a model that never learned.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast

import torch
import torch.nn as nn

from fugue.helpers.experiments import BUILTIN
from fugue.helpers.splitting import SplitSpec
from fugue.helpers.training import JobSpec, TrainingManager
from fugue.strategies.unified_model import _clip_grads


def _with_grads(scale: float) -> nn.Module:
    m = nn.Linear(4, 4)
    for p in m.parameters():
        p.grad = torch.full_like(p, scale)
    return m


def _norm(m: nn.Module) -> float:
    total = 0.0
    for p in m.parameters():
        assert p.grad is not None
        total += float(p.grad.pow(2).sum())
    return math.sqrt(total)


def _bucket(grad_clip: float | None, *models: nn.Module) -> Any:
    """Only what _clip_grads reads of a bucket."""
    return cast(
        Any,
        SimpleNamespace(
            grad_clip=grad_clip, multi=SimpleNamespace(models=list(models))
        ),
    )


def test_clipping_is_per_sub_model() -> None:
    """One member's huge gradient must not shrink another's."""
    big, small = _with_grads(100.0), _with_grads(0.01)
    small_before = _norm(small)
    _clip_grads(_bucket(0.5, big, small), None)
    assert _norm(big) <= 0.5 + 1e-6
    assert math.isclose(_norm(small), small_before, rel_tol=1e-6)


def test_no_clip_leaves_gradients_alone() -> None:
    m = _with_grads(100.0)
    before = _norm(m)
    _clip_grads(_bucket(None, m), None)
    assert _norm(m) == before


def test_only_e17s_transformer_clips() -> None:
    clips = {
        (exp, m.get("name")): m.get("grad_clip")
        for exp, cfg in BUILTIN.items()
        for m in cfg.get("models", [])
        if m.get("grad_clip") is not None
    }
    assert clips == {("E17", "transformer"): 0.5}
    assert not any(cfg.get("grad_clip") for cfg in BUILTIN.values())


def test_grad_clip_survives_the_trip_through_ray() -> None:
    job = JobSpec(
        job_id="j",
        exp_id="E17",
        dataset="wikitext",
        model="transformer",
        batch_size=10,
        epochs=1,
        lr=5.0,
        split=SplitSpec(kind="fixed"),
        grad_clip=0.5,
    )
    restored, _, _ = TrainingManager.ray_dict_to_job(
        TrainingManager.job_to_ray_dict(job, 0, 0)
    )
    assert restored.grad_clip == 0.5


def test_the_transformer_starts_near_a_uniform_guess() -> None:
    """Initial loss near ln(V), not the ~160 the N(0, 1) tied embedding gave."""
    from fugue.helpers.models import TransformerLM

    torch.manual_seed(0)
    m = TransformerLM(
        vocab_size=6500,
        seq_len=16,
        d_model=64,
        nhead=4,
        num_layers=1,
        dim_feedforward=128,
    )
    x = torch.randint(0, 6500, (2, 16))
    logits = m(x)
    loss = nn.functional.cross_entropy(logits.reshape(-1, 6500), x.reshape(-1))
    assert loss.item() < 2 * math.log(6500)
