"""What runs beside training without being part of it, every piece a
:class:`Callback`: fugue's own measurements and a strategy's own.

A callback is told four things, and nothing during the steps themselves (a
hook per step would run inside the clock): training begins, an epoch begins,
an epoch ends, training ends. It answers the ones it needs and says what it
adds to the job's row (:meth:`Callback.fields`). The row is the union, so a
new callback brings its columns without the trainer naming it.

fugue's measurements — the clock (:class:`ClockCallback`), the steady-state
memory window (:class:`VramWindowCallback`) and, for the baseline, the GPU
monitor (:class:`GPUMonitorCallback`) — belong to the trainer, which opens and
closes their window itself (:meth:`Trainer.notify`): once around every epoch
when nothing else is told about them, and paused around each epoch's events
when other callbacks are, so whatever those do falls outside the clock and
outside the memory window. A comparison between strategies then compares
strategies and not stopwatches.

The loop that sends the events is :meth:`Trainer.train_epochs` for a trainer
that trains one job at a time, and the unified model's bucket loop for one
that trains K.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any

import torch

from fugue.helpers.hardware import GPUMonitor, process_vram_mb

if TYPE_CHECKING:
    from fugue.training.trainer import Trainer, UnitState


# ── The measurement ──────────────────────────────────────────────────────────


def _nvml_index(device: torch.device) -> int:
    """NVML's index for ``device``, which CUDA_VISIBLE_DEVICES can renumber."""
    try:
        return int(torch.cuda._get_nvml_device_index(device))
    except Exception:
        return device.index or 0


def clock(device: torch.device) -> float:
    """The time once the device has finished what was queued on it.

    CUDA calls return before their kernels run, so a clock read straight
    after the last step misses whatever is still in the queue. Every
    strategy times training with this one, at both ends.
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def mark_warmup_done(device: torch.device) -> None:
    """Start the steady-state memory window: called after the first epoch.

    The first steps carry cuDNN's algorithm search (cudnn.benchmark), whose
    workspace PyTorch sizes from whatever device memory is free at that
    moment and releases afterwards (Conv_v8.cpp, get_available_workspace;
    conv_benchmark_empty_cache): it says how much memory happened to be
    free, not how much training needs, and it shrinks when memory is
    tight. Every strategy resets the peak here, so ``vram_steady_mb``
    measures the same thing for all of them. Only the search is left out:
    the CUDA context and the rest of what the process holds outside the
    allocator stay in (see :func:`steady_vram_mb`).
    """
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def steady_vram_mb(device: torch.device) -> float | None:
    """The process's device memory at its peak since :func:`mark_warmup_done`, in MiB.

    Two parts. What PyTorch's caching allocator reserved at its peak --
    reserved, not allocated, since its blocks are what the device must
    hold. And what the process holds outside the allocator: the CUDA
    context, the kernels loaded into it, cuBLAS's and cuDNN's handles. That
    second part is a cost of the process itself, paid once per process, so
    it is what separates a strategy with one process per job from one with
    a single process for the group. NVML reports the process's whole
    footprint; subtracting what the allocator holds right now leaves it. By
    the end of training every kernel the steps use is loaded, so it no
    longer grows. Read before evaluating; None when NVML does not list the
    process, rather than a figure without the context.
    """
    if device.type != "cuda":
        return None
    held = process_vram_mb(_nvml_index(device), os.getpid())
    if held is None:
        return None
    outside = max(0.0, held - torch.cuda.memory_reserved(device) / 2**20)
    return torch.cuda.max_memory_reserved(device) / 2**20 + outside


# ── Callbacks ────────────────────────────────────────────────────────────────


class Callback:
    """Something told about training, by event.

    * :meth:`on_train_begin` — once, the unit set up, before anything is timed.
    * :meth:`on_epoch_begin` — before each epoch.
    * :meth:`on_epoch_end` — after each epoch.
    * :meth:`on_train_end` — once, after the last epoch, before evaluating.

    A callback overrides the events it needs; the rest do nothing. What it
    measured goes into the job's row through :meth:`fields`; a strategy that
    adds columns declares them in ``records_job``.
    """

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        """Once, before training."""

    def on_epoch_begin(self, trainer: Trainer, state: UnitState, epoch: int) -> None:
        """Before ``epoch`` (0-based)."""

    def on_epoch_end(self, trainer: Trainer, state: UnitState, epoch: int) -> None:
        """After ``epoch`` (0-based)."""

    def on_train_end(self, trainer: Trainer, state: UnitState) -> None:
        """Once, after training and before evaluating."""

    def fields(self) -> dict[str, Any]:
        """What this callback adds to the job's row, by column."""
        return {}


class ClockCallback(Callback):
    """The training clock: the time inside the measurement window, the
    device's queue drained at both ends (see :func:`clock`). The trainer opens
    and closes the window (:meth:`Trainer.notify`)."""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self.t0 = 0.0
        self._device = torch.device("cpu")

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        self.elapsed = 0.0
        self._device = trainer.device

    def open(self) -> None:
        """The window opens: training starts, or resumes after other callbacks."""
        self.t0 = clock(self._device)

    def close(self) -> None:
        """The window closes: training stops, or pauses for other callbacks."""
        self.elapsed += clock(self._device) - self.t0

    def so_far(self) -> float:
        """Seconds of training so far, the open window included and the
        device's queue drained: when a member of a unit that finishes early
        is done."""
        return self.elapsed + clock(self._device) - self.t0

    def fields(self) -> dict[str, Any]:
        return {"total_time_s": self.elapsed}


class VramWindowCallback(Callback):
    """The steady-state memory: the peak once the first epoch is behind
    (:func:`mark_warmup_done`), read when the window closes
    (:func:`steady_vram_mb`); the largest read when the window closes more
    than once. One epoch has no steady state, so its figure is blank, as for
    every strategy. The trainer says when (:meth:`Trainer.notify`)."""

    def __init__(self) -> None:
        self.steady: float | None = None
        self._device = torch.device("cpu")

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        self.steady = None
        self._device = trainer.device

    def warm(self) -> None:
        """The steady state begins: reset the peak."""
        mark_warmup_done(self._device)

    def read(self, epoch: int) -> None:
        """Read the window as it closes after ``epoch`` (0-based)."""
        now = steady_vram_mb(self._device) if epoch > 0 else None
        if now is not None:
            self.steady = now if self.steady is None else max(self.steady, now)

    def fields(self) -> dict[str, Any]:
        return {"vram_steady_mb": self.steady}


#: The row columns the GPU monitor fills (its summary carries more).
_GPU_FIELDS = ("gpu_util_mean", "gpu_util_max", "vram_peak_mb", "energy_j")


class GPUMonitorCallback(Callback):
    """Samples the device over one job's training, for a strategy that runs
    one job at a time and so can attribute the device to it.

    It stops when training does, before the two evaluation passes: otherwise
    the energy, utilisation and peak VRAM it reports cover a strictly longer
    interval than the time beside them (one E02 job recorded 65.2 s and
    4514.7 J, i.e. 69.2 W, against 63.4 W for the same group measured over its
    own wall clock).
    """

    def __init__(self, gpu_index: int) -> None:
        self.monitor = GPUMonitor(gpu_index=gpu_index)

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        self.monitor.start()

    def on_train_end(self, trainer: Trainer, state: UnitState) -> None:
        self.monitor.stop()

    def fields(self) -> dict[str, Any]:
        summary = self.monitor.summary()
        return {
            **{k: summary.get(k) for k in _GPU_FIELDS},
            "gpu_samples": self.monitor.samples,
        }
