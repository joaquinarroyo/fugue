"""The three built-in tasks, and the torch that computing them takes.

Split from ``helpers/tasks.py``, which is the registry: a table of what exists
must be readable without importing what implements it. Asking for the list of
task slugs — which is all ``fugue run --help`` does, to print the choices of
``--task`` — used to import this file, and this file is torch. The registry
names these three by import path and resolves one when somebody asks for it,
the same way ``core/executors/registry.py`` has always named its executors.

Nothing here is imported by a path that only reads names. Everything here runs
inside a training loop, where torch is already resident and paid for.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fugue.helpers.tasks import StackedTaskOps, TaskSpec


def _identity(out: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return out, y


def _flatten_tokens(
    out: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(B, S, V)`` logits and ``(B, S)`` targets → flat ``(B·S, V)``/``(B·S,)``."""
    b, s, v = out.shape
    return out.reshape(b * s, v), y.reshape(b * s)


def _squeeze_last(
    out: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return out.squeeze(-1), y


def _evaluate_classification(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    crit = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            total_loss += crit(logits, y).item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)
    return {
        "loss": total_loss / total if total > 0 else 0.0,
        "acc": correct / total if total > 0 else 0.0,
    }


def _evaluate_regression(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    """Streaming R²: the total sum of squares needs the mean of every target,
    which is why it accumulates sums rather than calling a metric per batch."""
    ss_res = 0.0
    y_sum = 0.0
    y_sq_sum = 0.0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x).squeeze(-1)
            ss_res += ((pred - y) ** 2).sum().item()
            y_sum += y.sum().item()
            y_sq_sum += (y**2).sum().item()
            total += x.size(0)
    mean_y = y_sum / total if total > 0 else 0.0
    ss_tot = y_sq_sum - total * mean_y**2
    return {
        "loss": ss_res / total if total > 0 else 0.0,
        "acc": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
    }


def _evaluate_language_modeling(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    """Next-token prediction: loss is mean CE over tokens, "acc" is top-1 token
    accuracy — a monotone proxy for inverse perplexity, kept on the same scale
    as classification accuracy so the reporting code stays uniform."""
    crit = nn.CrossEntropyLoss()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            flat_logits, flat_y = _flatten_tokens(model(x), y)
            n_tokens = flat_y.numel()
            total_loss += crit(flat_logits, flat_y).item() * n_tokens
            correct += int((flat_logits.argmax(dim=1) == flat_y).sum().item())
            total += n_tokens
    return {
        "loss": total_loss / total if total > 0 else 0.0,
        "acc": correct / total if total > 0 else 0.0,
    }


# ── Batched kernels: the same tasks, K sub-models at a time ─────────────────


# ── Classification ───────────────────────────────────────────────────────────


def _clf_unfused(yp, Y, epoch_mask):
    # The shared-target case used to return before reaching the mask, so a
    # sub-model that had finished its epochs kept contributing to the loss on
    # exactly the path an ensemble takes. The fused kernel and the language one
    # always applied it; these two did not, which is two of six.
    K = yp.shape[0]
    total = yp.new_zeros(())
    shared = Y.dim() == 1  # ensemble path: one target for every sub-model
    for i in range(K):
        li = F.cross_entropy(yp[i], Y if shared else Y[i])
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
    # Same defect as ``_clf_unfused``: the shared-target branch skipped the
    # mask.
    K = yp.shape[0]
    total = yp.new_zeros(())
    shared = Y.dim() == 1
    for i in range(K):
        li = F.mse_loss(yp[i], Y if shared else Y[i])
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


_CLASSIFICATION_OPS = StackedTaskOps(
    unfused_loss=_clf_unfused,
    fused_loss=_clf_fused,
    lockstep_loss=_clf_lockstep,
    evaluate=_clf_evaluate,
)
_REGRESSION_OPS = StackedTaskOps(
    unfused_loss=_reg_unfused,
    fused_loss=_reg_fused,
    lockstep_loss=_reg_lockstep,
    evaluate=_reg_evaluate,
)
_LANGUAGE_MODELING_OPS = StackedTaskOps(
    unfused_loss=_lm_unfused,
    fused_loss=_lm_fused,
    lockstep_loss=_lm_lockstep,
    evaluate=_lm_evaluate,
)


# Module-level constants rather than `register_task(...)` calls: the registry
# names these by path (`helpers/tasks.py`, `_BUILTINS`) and resolves the one
# that is asked for. Registering on import would mean importing this file — and
# torch with it — to answer what the three tasks are called.
CLASSIFICATION = TaskSpec(
    slug="classification",
    criterion=nn.CrossEntropyLoss,
    prepare=_identity,
    evaluate=_evaluate_classification,
    stacked=_CLASSIFICATION_OPS,
)
REGRESSION = TaskSpec(
    slug="regression",
    criterion=nn.MSELoss,
    prepare=_squeeze_last,
    evaluate=_evaluate_regression,
    stacked=_REGRESSION_OPS,
)
LANGUAGE_MODELING = TaskSpec(
    slug="language_modeling",
    criterion=nn.CrossEntropyLoss,
    prepare=_flatten_tokens,
    evaluate=_evaluate_language_modeling,
    stacked=_LANGUAGE_MODELING_OPS,
)
