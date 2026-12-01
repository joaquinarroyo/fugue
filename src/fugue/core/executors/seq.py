"""Sequential execution strategy."""

from __future__ import annotations

import time
from typing import Any

from fugue.core.executors.base import ExecutionStrategy
from fugue.helpers.hardware import GPUMonitor, workers_for_concurrency
from fugue.helpers.training import JobSpec, TrainingManager


class SequentialExecutor(ExecutionStrategy):
    """Execute jobs sequentially on a single GPU."""

    def execute(
        self,
        jobs: list[JobSpec],
        gpu_index: int,
        seed: int,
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
        # One job at a time, so there is nothing to lay out: --max-parallel has
        # no meaning here and only --num-workers changes anything.
        # One unit with one loader, under the same rule as every other executor.
        effective_nw = self._workers(workers_for_concurrency(1))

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
        try:
            results = [
                TrainingManager.train_one(
                    job,
                    gpu_index=gpu_index,
                    seed=seed + i,
                    num_workers=self._num_workers,
                )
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
