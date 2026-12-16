"""The baseline: one job at a time, in the launching process.

Laid out like every strategy file: 1. the dispatcher, 2. the trainer, 3. the
transport to the process that trains (none here: it is this one), 4. the
strategy's own pieces (none).
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from fugue.helpers.hardware import GPUMonitor
from fugue.helpers.layout import Budget, Layout, workers_for_concurrency
from fugue.strategies.base import Dispatcher
from fugue.training.trainer import JobSpec, Trainer, Unit, UnitOptions
from fugue.training.worker import run_unit

if TYPE_CHECKING:
    from fugue.core.workloads import WorkloadStrategy

# ── 1. Dispatcher ────────────────────────────────────────────────────────────


class SequentialDispatcher(Dispatcher):
    """Execute jobs sequentially on a single GPU."""

    def plan(
        self, jobs: list[JobSpec], budget: Budget, *, verbose: bool = True
    ) -> Layout:
        """One job at a time, so there is nothing to lay out: ``--max-parallel``
        has no meaning here and only ``--num-workers`` changes anything. One
        unit with one loader, under the same CPU rule as every other strategy."""
        return Layout(
            1, self._workers(workers_for_concurrency(1, cpus=budget.hardware.cpus))
        )

    def dispatch(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
        *,
        workload: WorkloadStrategy | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Execute jobs sequentially on a single GPU.

        Args:
            jobs: List of JobSpec instances to execute
            gpu_index: CUDA device index to use
            seed: Base random seed for reproducibility

        Returns:
            Tuple of (results list, group_metrics dict)
        """
        effective_nw = self.plan(jobs, self.budget(gpu_index)).workers

        # The group is measured over the group, as it is for every other
        # executor. Its energy used to be the sum of the per-job windows, and
        # those windows do not tile the group: between one job and the next
        # this executor loads a dataset, builds a model and tears the previous
        # one down, and nothing sampled the device during it. Measured over the
        # recorded campaign that gap is 48 s of 493 s at the median — an
        # undercount of about 2.5 % of the group's energy once the idle draw of
        # the card is what fills it, and never more than 7.4 %.
        #
        # Small, but it is the denominator of every energy ratio in the
        # comparison: `mp`, `ray` and the unified model each report one
        # continuous window over their own `T_group`, so the baseline reporting
        # a sum of shorter ones made the concurrent strategies' saving read as
        # slightly smaller than it is. Same window for everybody now.
        group_mon = GPUMonitor(interval_s=0.5, gpu_index=gpu_index)
        group_mon.start()
        t0 = time.perf_counter()
        # Each job's own GPU window, too: they run one at a time, so the
        # device during one is that job's.
        opts = UnitOptions(
            gpu_index=gpu_index, num_workers=self._num_workers, monitor_gpu=True
        )
        try:
            results = [
                run_unit(self.slug, Unit(job, seed + i), opts)
                for i, job in enumerate(jobs)
            ]
        finally:
            T_group = time.perf_counter() - t0
            group_mon.stop()

        # The per-job GPU metrics stay per job, and the executor keeps
        # declaring so: its jobs run one at a time, so each one's utilisation
        # and peak VRAM are its own rather than a share of something
        # concurrent. What was wrong was only the group's energy.
        return results, self.finish(
            jobs,
            results,
            T_group=T_group,
            workers=effective_nw,
            gpu_group=group_mon.summary(),
        )


# ── 2. Trainer ───────────────────────────────────────────────────────────────


class SequentialTrainer(Trainer):
    """The common path, unchanged: the baseline every other strategy is
    measured against overrides no step."""
