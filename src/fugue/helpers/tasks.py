"""What a task is: its loss, the shape its outputs take, and how it scores.

``classification``, ``regression`` and ``language_modeling`` used to be string
comparisons scattered across the training loop and the unified executor — seven
branch sites in two files. Adding a fourth meant finding all of them, and the
last branch of each chain was ``else: treat it as classification``, so a task
nobody implemented was not rejected: it was silently scored with argmax against
a cross-entropy loss.

Now a task declares itself once:

    register_task(TaskSpec(slug="mine", criterion=..., prepare=..., evaluate=...))

``stacked`` carries the K-sub-model kernels the unified model needs to batch the
task — loss, fused loss, lockstep loss, one-pass evaluation. Training K models
in one process gives every loss and every metric a second form: not "one output
against one target" but "(K, B, …) against (B,) or (K, B, …)", and those forms
differ per task in shape as much as in formula. Without them that executor
refuses the task by name instead of guessing; every other executor runs it fine.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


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


@dataclass(frozen=True)
class TaskSpec:
    """Everything the training loop needs to know about one kind of task."""

    slug: str
    #: The loss module, built fresh per job.
    criterion: Callable[[], nn.Module]
    #: ``(output, target) -> (output, target)`` reshaped for that loss.
    prepare: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
    #: ``(model, loader, device) -> {"loss": …, "acc": …}``. "acc" is whatever
    #: the task's headline number is: a hit rate, an R², a token accuracy.
    evaluate: Callable[[nn.Module, DataLoader, torch.device], dict[str, float]]
    #: The K-sub-model kernels the unified model needs to batch this task.
    #: None when it has none, which that executor reports by name.
    stacked: StackedTaskOps | None = None

    @property
    def vectorised(self) -> bool:
        """Whether the unified model can batch K sub-models of this task."""
        return self.stacked is not None

    def stacked_ops(self) -> StackedTaskOps:
        if self.stacked is None:
            raise ValueError(
                f"task {self.slug!r} has no vectorised kernels, so the unified "
                f"model cannot batch it. Run it under another executor, or "
                f"give the task a StackedTaskOps."
            )
        return self.stacked


_TASKS: dict[str, TaskSpec] = {}


def register_task(spec: TaskSpec) -> TaskSpec:
    if spec.slug in _TASKS:
        raise ValueError(f"task {spec.slug!r} is already registered")
    _TASKS[spec.slug] = spec
    return spec


def get_task(slug: str) -> TaskSpec:
    if slug not in _TASKS:
        known = ", ".join(task_slugs())
        raise ValueError(f"unknown task {slug!r}. Registered: {known}")
    return _TASKS[slug]


def task_slugs() -> list[str]:
    return list(_TASKS)


# ── Built-ins ────────────────────────────────────────────────────────────────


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


register_task(
    TaskSpec(
        slug="classification",
        criterion=nn.CrossEntropyLoss,
        prepare=_identity,
        evaluate=_evaluate_classification,
        stacked=_CLASSIFICATION_OPS,
    )
)
register_task(
    TaskSpec(
        slug="regression",
        criterion=nn.MSELoss,
        prepare=_squeeze_last,
        evaluate=_evaluate_regression,
        stacked=_REGRESSION_OPS,
    )
)
register_task(
    TaskSpec(
        slug="language_modeling",
        criterion=nn.CrossEntropyLoss,
        prepare=_flatten_tokens,
        evaluate=_evaluate_language_modeling,
        stacked=_LANGUAGE_MODELING_OPS,
    )
)
