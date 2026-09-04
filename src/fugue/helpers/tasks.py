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

The three built-ins live in ``helpers/task_kernels.py`` and are named here by
import path, resolved when somebody asks for one. Reading this table must not
cost a torch import: ``fugue run --help`` builds its ``--task`` choices out of
it, and it used to pay 1.5 s and 400 MB to print a list of three strings. Same
rule, and the same mechanism, as ``core/executors/registry.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fugue.helpers.targets import resolve

if TYPE_CHECKING:
    import torch
    from torch import nn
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

#: The built-ins, by import path. Resolved on first use, so listing the tasks
#: costs nothing and asking for one costs what it costs. A plugin registering
#: its own goes through :func:`register_task` and lands in ``_TASKS``; these
#: three are the only entries anybody has to be able to name without paying
#: for. See ``helpers/task_kernels.py``.
_BUILTINS: dict[str, str] = {
    "classification": "fugue.helpers.task_kernels:CLASSIFICATION",
    "regression": "fugue.helpers.task_kernels:REGRESSION",
    "language_modeling": "fugue.helpers.task_kernels:LANGUAGE_MODELING",
}


def register_task(spec: TaskSpec) -> TaskSpec:
    if spec.slug in _TASKS or spec.slug in _BUILTINS:
        raise ValueError(f"task {spec.slug!r} is already registered")
    _TASKS[spec.slug] = spec
    return spec


def get_task(slug: str) -> TaskSpec:
    """The task registered under *slug*, importing it if it is a built-in."""
    if slug in _TASKS:
        return _TASKS[slug]
    if slug in _BUILTINS:
        spec = resolve(_BUILTINS[slug])
        assert isinstance(spec, TaskSpec)
        # Memoised, so the second job of a run does not re-resolve the path.
        _TASKS[slug] = spec
        return spec
    known = ", ".join(task_slugs())
    raise ValueError(f"unknown task {slug!r}. Registered: {known}")


def task_slugs() -> list[str]:
    """Every task that can be asked for, built-in or registered by a plugin."""
    return list(dict.fromkeys([*_BUILTINS, *_TASKS]))
