"""The unified model's batched kernels, one set per task.

Training K sub-models in one process means every loss and every metric has a
second form: not "one model's output against one target" but "(K, B, …) against
(B,) or (K, B, …)". Those forms differ per task in shape, not just in formula —
which is why they are four functions per task here rather than one branchy
function per concern, as they used to be.

Each set is what a task must provide before the unified model will batch it.
A task that provides none is refused by name at ``execute``; until this module
existed the last branch of each chain read ``else:`` and treated it as
classification, so an unimplemented task was scored with argmax against a
cross-entropy loss and nobody heard about it.

The four:

``unfused_loss``   K independent loss calls, summed. The paper-equivalent path
                   (``UnifiedModelFeatures.fused_loss=False``).
``fused_loss``     the same number in one kernel call over the stacked batch.
``lockstep_loss``  the shared-target fast path used by the ensemble trainer.
``evaluate``       one loader pass scoring all K sub-models at once.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class StackedTaskOps:
    """The K-sub-model kernels for one task."""

    #: ``(yp, Y, epoch_mask) -> loss``, K independent calls summed.
    unfused_loss: Callable[..., torch.Tensor]
    #: ``(yp, Y, epoch_mask) -> loss``, one call over the stacked batch.
    fused_loss: Callable[..., torch.Tensor]
    #: ``(yp, y) -> loss`` with a target shared by every sub-model.
    lockstep_loss: Callable[..., torch.Tensor]
    #: ``(multi, loader, device) -> [{"loss", "acc"}, …]``, one entry per model.
    evaluate: Callable[..., list[dict[str, float]]]


# ── Classification ───────────────────────────────────────────────────────────


def _clf_unfused(yp, Y, epoch_mask):
    K = yp.shape[0]
    total = yp.new_zeros(())
    if Y.dim() == 1:  # ensemble path: one target for every sub-model
        for i in range(K):
            total = total + F.cross_entropy(yp[i], Y)
        return total
    for i in range(K):
        li = F.cross_entropy(yp[i], Y[i])
        if epoch_mask is not None:
            li = li * epoch_mask[i]
        total = total + li
    return total


def _clf_fused(yp, Y, epoch_mask):
    # yp (K, B, C); Y (B,) shared or (K, B) per-sub. The shared case repeats the
    # target instead of materialising a (K, B) copy — that copy was the gap
    # against the b0b222d baseline.
    shared = Y.dim() < yp.dim() - 1
    n, b, c = yp.shape
    y_flat = Y.repeat(n) if shared else Y.reshape(n * b)
    per_sample = F.cross_entropy(yp.reshape(n * b, c), y_flat, reduction="none")
    loss_per_sub = per_sample.reshape(n, b).mean(dim=-1)
    if epoch_mask is not None:
        loss_per_sub = loss_per_sub * epoch_mask
    return loss_per_sub.sum()


def _clf_lockstep(yp, y):
    n, b, c = yp.shape
    per_sample = F.cross_entropy(yp.reshape(n * b, c), y.repeat(n), reduction="none")
    return per_sample.reshape(n, b).mean(dim=-1).sum()


def _clf_evaluate(multi, loader, device) -> list[dict[str, float]]:
    n = multi._K
    loss_sum = torch.zeros(n, device=device)
    correct = torch.zeros(n, dtype=torch.long, device=device)
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yp = multi(x)
            n_, b, c = yp.shape
            loss_sum += (
                F.cross_entropy(yp.reshape(n_ * b, c), y.repeat(n_), reduction="none")
                .reshape(n_, b)
                .sum(dim=-1)
            )
            correct += (yp.argmax(dim=-1) == y.unsqueeze(0)).sum(dim=-1)
            total += b
    loss_cpu = loss_sum.cpu()
    correct_cpu = correct.cpu()
    return [
        {
            "loss": (loss_cpu[i].item() / total) if total > 0 else 0.0,
            "acc": (correct_cpu[i].item() / total) if total > 0 else 0.0,
        }
        for i in range(n)
    ]


# ── Regression ───────────────────────────────────────────────────────────────


def _reg_unfused(yp, Y, epoch_mask):
    K = yp.shape[0]
    total = yp.new_zeros(())
    if Y.dim() == 1:
        for i in range(K):
            total = total + F.mse_loss(yp[i], Y)
        return total
    for i in range(K):
        li = F.mse_loss(yp[i], Y[i])
        if epoch_mask is not None:
            li = li * epoch_mask[i]
        total = total + li
    return total


def _reg_fused(yp, Y, epoch_mask):
    shared = Y.dim() < yp.dim() - 1
    diff = yp - Y.unsqueeze(0) if shared else yp - Y
    loss_per_sub = (diff * diff).mean(dim=-1)
    if epoch_mask is not None:
        loss_per_sub = loss_per_sub * epoch_mask
    return loss_per_sub.sum()


def _reg_lockstep(yp, y):
    return ((yp - y.unsqueeze(0)) ** 2).mean(dim=-1).sum()


def _reg_evaluate(multi, loader, device) -> list[dict[str, float]]:
    """Streaming R² per sub-model: the total sum of squares needs the mean of
    every target, so the pass accumulates sums instead of scoring per batch."""
    n = multi._K
    ss_res = torch.zeros(n, device=device)
    y_sum = torch.zeros((), device=device)
    y_sq_sum = torch.zeros((), device=device)
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yp = multi(x)
            ss_res += ((yp - y.unsqueeze(0)) ** 2).sum(dim=-1)
            y_sum += y.sum()
            y_sq_sum += (y**2).sum()
            total += x.size(0)
    ss_res_cpu = ss_res.cpu()
    mean_y = (y_sum / total).item() if total > 0 else 0.0
    ss_tot = y_sq_sum.item() - total * (mean_y**2)
    return [
        {
            "loss": (ss_res_cpu[i].item() / total) if total > 0 else 0.0,
            "acc": (1.0 - ss_res_cpu[i].item() / ss_tot) if ss_tot > 0 else 0.0,
        }
        for i in range(n)
    ]


# ── Language modelling ───────────────────────────────────────────────────────


def _lm_unfused(yp, Y, epoch_mask):
    # yp[i]: (B, S, V). Y is (B, S) when the bucket shares a loader, (K, B, S)
    # otherwise.
    K = yp.shape[0]
    total = yp.new_zeros(())
    y_shared = Y.dim() == 2
    for i in range(K):
        yi = Y if y_shared else Y[i]
        li = F.cross_entropy(yp[i].reshape(-1, yp[i].shape[-1]), yi.reshape(-1))
        if epoch_mask is not None:
            li = li * epoch_mask[i]
        total = total + li
    return total


def _lm_fused(yp, Y, epoch_mask):
    shared = Y.dim() < yp.dim() - 1
    n, b, s, c = yp.shape
    y_flat = Y.reshape(b * s).repeat(n) if shared else Y.reshape(n * b * s)
    per_sample = F.cross_entropy(yp.reshape(n * b * s, c), y_flat, reduction="none")
    loss_per_sub = per_sample.reshape(n, b * s).mean(dim=-1)
    if epoch_mask is not None:
        loss_per_sub = loss_per_sub * epoch_mask
    return loss_per_sub.sum()


def _lm_lockstep(yp, y):
    n, b, s, c = yp.shape
    per_sample = F.cross_entropy(
        yp.reshape(n * b * s, c), y.reshape(b * s).repeat(n), reduction="none"
    )
    return per_sample.reshape(n, b * s).mean(dim=-1).sum()


def _lm_evaluate(multi, loader, device) -> list[dict[str, float]]:
    """Per-token loss and top-1 accuracy for each sub-model.

    Unreachable in the campaign — the one-pass path needs every sub-model to
    share a loader, and the language-modelling workloads are heterogeneous —
    but until this existed the classification kernel was what a shared-loader
    LM bucket would have hit, and its ``n, b, c = yp.shape`` would have raised
    on a 4-D tensor.
    """
    n = multi._K
    loss_sum = torch.zeros(n, device=device)
    correct = torch.zeros(n, dtype=torch.long, device=device)
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            yp = multi(x)
            n_, b, s, c = yp.shape
            y_flat = y.reshape(b * s).repeat(n_)
            per_sample = F.cross_entropy(
                yp.reshape(n_ * b * s, c), y_flat, reduction="none"
            ).reshape(n_, b * s)
            loss_sum += per_sample.sum(dim=-1)
            correct += (
                yp.reshape(n_, b * s, c).argmax(dim=-1) == y.reshape(b * s).unsqueeze(0)
            ).sum(dim=-1)
            total += b * s
    loss_cpu = loss_sum.cpu()
    correct_cpu = correct.cpu()
    return [
        {
            "loss": (loss_cpu[i].item() / total) if total > 0 else 0.0,
            "acc": (correct_cpu[i].item() / total) if total > 0 else 0.0,
        }
        for i in range(n)
    ]


CLASSIFICATION: Any = StackedTaskOps(
    unfused_loss=_clf_unfused,
    fused_loss=_clf_fused,
    lockstep_loss=_clf_lockstep,
    evaluate=_clf_evaluate,
)
REGRESSION: Any = StackedTaskOps(
    unfused_loss=_reg_unfused,
    fused_loss=_reg_fused,
    lockstep_loss=_reg_lockstep,
    evaluate=_reg_evaluate,
)
LANGUAGE_MODELING: Any = StackedTaskOps(
    unfused_loss=_lm_unfused,
    fused_loss=_lm_fused,
    lockstep_loss=_lm_lockstep,
    evaluate=_lm_evaluate,
)
