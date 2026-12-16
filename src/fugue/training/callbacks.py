"""What runs beside training without being part of it: the measurements and
the observers that read them.

Two kinds of thing live here.

* **The measurement itself** — the clock and the steady-state memory window.
  Every strategy times training and reads its memory with these functions, so
  a comparison between strategies compares strategies and not stopwatches.
  The epoch loop (:meth:`Trainer.train_epochs`, and the unified model's
  round-robin) drives them; they are functions, not observers, because where
  they start and stop *is* the measurement.
* **Observers** (:class:`Callback`) — the GPU monitor, Ray Tune's per-epoch
  report. They are told when training begins, after each epoch and when the
  clock stops, and run outside the clock and outside the memory window: a
  pruning scheduler's validation is its input, not the workload.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from fugue.helpers.hardware import GPUMonitor, process_vram_mb

if TYPE_CHECKING:
    from fugue.training.trainer import JobState, Trainer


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


# ── Observers ────────────────────────────────────────────────────────────────


class Callback:
    """Something told about training without taking part in it.

    Every hook runs with the clock stopped. ``per_epoch`` says whether
    :meth:`on_epoch_end` needs to run after *every* epoch: when any callback
    of a run asks for it, the clock and the memory window stop before each
    epoch's hooks and restart after them; otherwise the clock runs through and
    stops once, after the last epoch.
    """

    #: Whether this callback needs :meth:`on_epoch_end` after every epoch.
    per_epoch: ClassVar[bool] = False

    def on_train_begin(self, trainer: Trainer, state: JobState) -> None:
        """Before the training clock starts, once the job is set up."""

    def on_epoch_end(
        self,
        trainer: Trainer,
        state: JobState,
        epoch: int,
        elapsed_s: float,
        steady_mb: float | None,
    ) -> None:
        """After ``epoch`` (0-based), with the time and memory so far. Called
        after every epoch when some callback of the run is ``per_epoch``, and
        not at all otherwise."""

    def on_train_end(self, trainer: Trainer, state: JobState) -> None:
        """The instant the clock stops, before evaluating."""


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

    def on_train_begin(self, trainer: Trainer, state: JobState) -> None:
        self.monitor.start()

    def on_train_end(self, trainer: Trainer, state: JobState) -> None:
        self.monitor.stop()

    def summary(self) -> dict[str, Any]:
        return self.monitor.summary()

    @property
    def samples(self) -> list[dict[str, Any]]:
        return self.monitor.samples


class TuneReport(Callback):
    """Ray Tune's per-epoch report: validate, and hand the figures to the
    scheduler so it can stop the trials going worse.

    Only a scheduler that prunes reads it. FIFO lets every trial finish, so
    its trials evaluate once at the end, like seq, mp and the unified model.
    """

    per_epoch = True

    def on_epoch_end(
        self,
        trainer: Trainer,
        state: JobState,
        epoch: int,
        elapsed_s: float,
        steady_mb: float | None,
    ) -> None:
        val = trainer.evaluate(state, state.val_loader)
        report_to_tune(
            epoch,
            elapsed_s,
            steady_mb,
            total_samples=state.train_size * (epoch + 1),
            val_loss=val["loss"],
            val_acc=val["acc"],
        )


def report_to_tune(
    epoch: int,
    elapsed_s: float,
    steady_mb: float | None,
    *,
    total_samples: int,
    **metrics: float | None,
) -> None:
    """One report to Ray Tune, in the shape ``RayDispatcher`` reads back."""
    import ray.tune

    ray.tune.report(
        {
            **metrics,
            "epoch": epoch,
            "total_time_s": elapsed_s,
            "total_samples": total_samples,
            "vram_steady_mb": steady_mb,
            "pid": os.getpid(),
        }
    )
