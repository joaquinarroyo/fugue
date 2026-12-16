"""What runs beside training without being part of it: the measurements and
the observers, every one of them a :class:`Callback`.

Two kinds, told apart by ``measures``.

* **Measurements** — the clock (:class:`ClockCallback`) and the steady-state
  memory window (:class:`VramWindowCallback`). Every strategy times training
  and reads its memory with these two, so a comparison between strategies
  compares strategies and not stopwatches. Where they start and stop *is* the
  measurement, so the epoch loop fires their hooks in a fixed bracket: the
  clock starts last and stops first, and every other callback runs outside it.
* **Observers** — the GPU monitor here, and a strategy's own (Ray Tune's
  per-epoch report lives with the Ray strategy). They are told when training
  begins, after each epoch and when the clock stops, and run outside the clock
  and outside the memory window: a pruning scheduler's validation is its
  input, not the workload.

Each callback says what it adds to the job's row (:meth:`Callback.fields`):
the clock its time, the window its steady memory, the monitor the device's
utilisation and energy. The row is the union, so a new callback brings its
columns without the trainer naming it.

The epoch loop that fires them is :meth:`Trainer.train_epochs` for a trainer
that trains one job at a time, and the unified model's bucket loop for one
that trains K; both fire the same hooks in the same order.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, ClassVar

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
    """Something told about training: a measurement or an observer.

    The hooks, in the order the epoch loop fires them:

    * :meth:`on_train_begin` — once the unit is set up, before anything is
      timed.
    * :meth:`on_clock_start` — the clock starts (and, when an observer runs
      every epoch, restarts after each epoch's hooks).
    * :meth:`on_warm` — the first epoch is behind: the steady-state window
      opens (again after every epoch when an observer runs every epoch).
    * :meth:`on_clock_stop` — the clock stops after ``epoch``: after every
      epoch when some callback is ``per_epoch``, after the last otherwise.
    * :meth:`on_epoch_end` — after ``epoch``, with the time and memory so far,
      only when some callback of the run is ``per_epoch``.
    * :meth:`on_train_end` — the instant the clock stops for the last time,
      before evaluating.

    The clock hooks belong to measurements (``measures``): the loop fires
    :meth:`on_clock_start` last-to-first and :meth:`on_clock_stop`
    first-to-last over the callbacks, and the measurements come first, so the
    clock brackets nothing but training.
    """

    #: Whether this callback needs :meth:`on_epoch_end` after every epoch.
    per_epoch: ClassVar[bool] = False
    #: Whether this callback is part of the measurement (see the class doc).
    measures: ClassVar[bool] = False

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        """Before the training clock starts, once the unit is set up."""

    def on_clock_start(self, trainer: Trainer, state: UnitState) -> None:
        """The clock (re)starts."""

    def on_warm(self, trainer: Trainer, state: UnitState) -> None:
        """The first epoch is done: the steady state begins."""

    def on_clock_stop(self, trainer: Trainer, state: UnitState, epoch: int) -> None:
        """The clock stops after ``epoch`` (0-based)."""

    def on_epoch_end(
        self,
        trainer: Trainer,
        state: UnitState,
        epoch: int,
        elapsed_s: float,
        steady_mb: float | None,
    ) -> None:
        """After ``epoch`` (0-based), with the time and memory so far. Called
        after every epoch when some callback of the run is ``per_epoch``, and
        not at all otherwise."""

    def on_train_end(self, trainer: Trainer, state: UnitState) -> None:
        """The instant the clock stops, before evaluating."""

    def fields(self) -> dict[str, Any]:
        """What this callback adds to the job's row, by column."""
        return {}


class ClockCallback(Callback):
    """The training clock: time spent training, the clock stopped while the
    other callbacks run (see :func:`clock`)."""

    measures = True

    def __init__(self) -> None:
        self.elapsed = 0.0
        self.t0 = 0.0
        self._device = torch.device("cpu")

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        self.elapsed = 0.0
        self._device = trainer.device

    def on_clock_start(self, trainer: Trainer, state: UnitState) -> None:
        self.t0 = clock(self._device)

    def on_clock_stop(self, trainer: Trainer, state: UnitState, epoch: int) -> None:
        self.elapsed += clock(self._device) - self.t0

    def since_start(self) -> float:
        """Seconds since the clock last started, the device's queue drained:
        when a member of a unit that finishes early is done."""
        return clock(self._device) - self.t0

    def fields(self) -> dict[str, Any]:
        return {"total_time_s": self.elapsed}


class VramWindowCallback(Callback):
    """The steady-state memory window: opened once the first epoch is behind
    (:func:`mark_warmup_done`), read when the clock stops
    (:func:`steady_vram_mb`). One epoch has no steady state, so a window read
    after epoch 0 is blank, as for every strategy."""

    measures = True

    def __init__(self) -> None:
        self.steady: float | None = None
        self._device = torch.device("cpu")

    def on_train_begin(self, trainer: Trainer, state: UnitState) -> None:
        self.steady = None
        self._device = trainer.device

    def on_warm(self, trainer: Trainer, state: UnitState) -> None:
        mark_warmup_done(self._device)

    def on_clock_stop(self, trainer: Trainer, state: UnitState, epoch: int) -> None:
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

    It stops the instant the clock does, before the two evaluation passes:
    otherwise the energy, utilisation and peak VRAM it reports cover a
    strictly longer interval than the time beside them (one E02 job recorded
    65.2 s and 4514.7 J, i.e. 69.2 W, against 63.4 W for the same group
    measured over its own wall clock).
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
