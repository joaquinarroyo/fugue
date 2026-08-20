"""What a task is: its loss, the shape its outputs take, and how it scores.

``classification``, ``regression`` and ``language_modeling`` used to be string
comparisons scattered across the training loop and the unified executor — seven
branch sites in two files. Adding a fourth meant finding all of them, and the
last branch of each chain was ``else: treat it as classification``, so a task
nobody implemented was not rejected: it was silently scored with argmax against
a cross-entropy loss.

Now a task declares itself once:

    register_task(TaskSpec(slug="mine", criterion=..., prepare=..., evaluate=...))

``stacked_target`` points at the K-sub-model kernels the unified model needs to
batch this task — loss, fused loss, lockstep loss, one-pass evaluation. Without
them that executor refuses the task by name instead of guessing; every other
executor runs it fine.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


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
    #: ``"module:NAME"`` of the K-sub-model kernels the unified model needs
    #: (see ``core.executors.unified.kernels``), resolved on first use. Empty
    #: when this task has none, which that executor reports by name.
    stacked_target: str = ""

    @property
    def vectorised(self) -> bool:
        """Whether the unified model can batch K sub-models of this task."""
        return bool(self.stacked_target)

    def stacked_ops(self):
        if not self.stacked_target:
            raise ValueError(
                f"task {self.slug!r} has no vectorised kernels, so the unified "
                f"model cannot batch it. Run it under another executor, or "
                f"register them (see core/executors/unified/kernels.py)."
            )
        module_name, _, attribute = self.stacked_target.partition(":")
        return getattr(importlib.import_module(module_name), attribute)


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
            correct += (flat_logits.argmax(dim=1) == flat_y).sum().item()
            total += n_tokens
    return {
        "loss": total_loss / total if total > 0 else 0.0,
        "acc": correct / total if total > 0 else 0.0,
    }


register_task(
    TaskSpec(
        slug="classification",
        criterion=nn.CrossEntropyLoss,
        prepare=_identity,
        evaluate=_evaluate_classification,
        stacked_target="core.executors.unified.kernels:CLASSIFICATION",
    )
)
register_task(
    TaskSpec(
        slug="regression",
        criterion=nn.MSELoss,
        prepare=_squeeze_last,
        evaluate=_evaluate_regression,
        stacked_target="core.executors.unified.kernels:REGRESSION",
    )
)
register_task(
    TaskSpec(
        slug="language_modeling",
        criterion=nn.CrossEntropyLoss,
        prepare=_flatten_tokens,
        evaluate=_evaluate_language_modeling,
        stacked_target="core.executors.unified.kernels:LANGUAGE_MODELING",
    )
)
