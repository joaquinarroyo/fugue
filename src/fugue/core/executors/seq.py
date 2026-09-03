"""Sequential execution strategy."""

from __future__ import annotations

import os
import time
from typing import Any

from fugue.core.executors.base import ExecutionStrategy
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
        effective_nw = self._workers(os.cpu_count() or 0)
        t0 = time.perf_counter()
        results = [
            TrainingManager.train_one(
                job, gpu_index=gpu_index, seed=seed + i, num_workers=self._num_workers
            )
            for i, job in enumerate(jobs)
        ]
        T_group = time.perf_counter() - t0

        # No group-level monitor here: this executor's GPU metrics are per job,
        # and the group's energy is their sum, which `finish` does.
        return results, self.finish(
            jobs, results, T_group=T_group, workers=effective_nw
        )
