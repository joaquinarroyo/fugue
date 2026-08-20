"""Sequential execution strategy."""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from core.executors.base import ExecutionStrategy
from helpers.training import JobSpec, TrainingManager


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
        group_id = f"seq_{uuid.uuid4().hex[:8]}"
        # One job at a time, so there is nothing to lay out: --max-parallel has
        # no meaning here and only --num-workers changes anything.
        effective_nw = (
            self._num_workers
            if self._num_workers is not None
            else (os.cpu_count() or 0)
        )
        t0 = time.perf_counter()
        results = [
            TrainingManager.train_one(
                job, gpu_index=gpu_index, seed=seed + i, num_workers=self._num_workers
            )
            for i, job in enumerate(jobs)
        ]
        T_group = time.perf_counter() - t0

        # Aggregate metrics
        total_samples = sum(r.get("total_samples", 0) for r in results)
        energy_group = sum(r.get("energy_j", 0) or 0 for r in results)
        throughput_group = total_samples / T_group if T_group > 0 else 0.0
        group_metrics = {
            "group_id": group_id,
            "T_group": T_group,
            "total_samples": total_samples,
            "throughput_group": throughput_group,
            "energy_group": energy_group,
            "K": len(jobs),
            "executor": "seq",
            "compile": jobs[0].compile if jobs else False,
            "num_workers": effective_nw,
        }
        return results, group_metrics
